"""Optional learned depth policy around an unmodified pretrained LightGlue."""

from contextlib import contextmanager
from time import perf_counter

import torch
from torch import nn

from .depth_controller import extract_features, should_continue
from .lightglue import filter_matches, normalize_keypoints


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


class StageTimer:
    """Separate, instrumented profiling pass; never enabled for normal latency."""

    def __init__(self, device, enabled):
        self.device, self.enabled, self.times = device, enabled, {}

    @contextmanager
    def stage(self, name):
        if not self.enabled:
            yield
            return
        synchronize(self.device)
        start = perf_counter()
        yield
        synchronize(self.device)
        self.times[name] = self.times.get(name, 0.0) + (perf_counter() - start) * 1000


def make_prediction(model, desc0, desc1, layer, indices, original_counts):
    """Apply this layer's pretrained head and map compact indices to originals."""
    device = desc0.device
    m, n = desc0.shape[1], desc1.shape[1]
    if m and n:
        assignment, _ = model.log_assignment[layer - 1](desc0, desc1)
        a0, a1, s0, s1 = filter_matches(assignment, model.conf.filter_threshold)
    else:
        assignment = desc0.new_zeros((1, m + 1, n + 1))
        a0 = torch.full((1, m), -1, dtype=torch.long, device=device)
        a1 = torch.full((1, n), -1, dtype=torch.long, device=device)
        s0, s1 = desc0.new_zeros((1, m)), desc1.new_zeros((1, n))
    result = {"stop": layer, "active_matches0": a0}
    for side, (active, scores) in enumerate(((a0, s0), (a1, s1))):
        full = torch.full(
            (1, original_counts[side]), -1, dtype=torch.long, device=device
        )
        full_scores = scores.new_zeros(full.shape)
        if active.numel() and indices[1 - side].numel():
            mapped = indices[1 - side][active.clamp_min(0)]
            full[:, indices[side]] = torch.where(active >= 0, mapped, -1)
        full_scores[:, indices[side]] = scores
        result[f"matches{side}"] = full
        result[f"matching_scores{side}"] = full_scores
    valid = result["matches0"][0] >= 0
    sources = torch.where(valid)[0]
    result["matches"] = [torch.stack((sources, result["matches0"][0, valid]), -1)]
    result["scores"] = [result["matching_scores0"][0, valid]]
    return result, assignment


class ForesightLightGlue(nn.Module):
    """Frozen backbone; independent pretrained layer/head at every depth.

    Batch size one is explicit: different pairs may stop at different depths.
    ``collect=True`` runs all layers and returns offline training observations.
    Without collection a trained controller is required; no geometry is used.
    Width pruning is opt-in and must match the controller's training settings.
    """

    def __init__(
        self,
        matcher,
        controller=None,
        probability_threshold=0.5,
        minimum_layers=1,
        width_confidence=-1,
    ):
        super().__init__()
        if not 0 <= probability_threshold <= 1:
            raise ValueError("probability_threshold must be in [0,1]")
        if not 1 <= minimum_layers <= matcher.conf.n_layers:
            raise ValueError("minimum_layers must be within the backbone depth")
        if width_confidence != -1 and not 0 < width_confidence < 1:
            raise ValueError("width_confidence must be -1 or between zero and one")
        if matcher.static_lengths:
            raise ValueError(
                "Compiled/padded LightGlue is not supported by this experiment"
            )
        self.matcher = matcher.eval().requires_grad_(False)
        self.controller = controller
        if controller is not None:
            controller.eval().requires_grad_(False)
        self.probability_threshold = probability_threshold
        self.minimum_layers = minimum_layers
        self.width_confidence = width_confidence
        self.eval()

    def train(self, mode=True):
        if mode:
            raise ValueError(
                "Train DepthController separately; this wrapper is inference-only"
            )
        return super().train(False)

    @torch.inference_mode()
    def forward(self, data, collect=False, profile=False):
        if self.controller is None and not collect:
            raise ValueError("Adaptive inference requires a trained controller")
        model = self.matcher
        device = data["image0"]["descriptors"].device
        timer = StageTimer(device, profile)
        mode = "correspondence" if collect else self.controller.feature_mode
        total = model.conf.n_layers
        with torch.autocast(device_type="cuda", enabled=model.conf.mp):
            with timer.stage("preparation_ms"):
                descriptors, encodings, indices = [], [], []
                for name in ("image0", "image1"):
                    image = data[name]
                    if image["keypoints"].shape[0] != 1:
                        raise ValueError("ForesightLightGlue supports batch size one")
                    # Explicit image_size avoids empty-keypoint normalization and
                    # ensures coverage uses exactly the extractor's coordinates.
                    kpts = normalize_keypoints(image["keypoints"], image["image_size"])
                    if model.conf.add_scale_ori:
                        kpts = torch.cat(
                            [kpts]
                            + [image[k].unsqueeze(-1) for k in ("scales", "oris")],
                            -1,
                        )
                    desc = image["descriptors"].detach().contiguous()
                    if desc.shape[-1] != model.conf.input_dim:
                        raise ValueError("Descriptor dimension differs from backbone")
                    if desc.shape[:2] != kpts.shape[:2]:
                        raise ValueError("Descriptor/keypoint shape mismatch")
                    if torch.is_autocast_enabled():
                        desc = desc.half()
                    descriptors.append(model.input_proj(desc))
                    encodings.append(model.posenc(kpts))
                    indices.append(torch.arange(desc.shape[1], device=device))
                counts = [len(x) for x in indices]
                desc0, desc1 = descriptors
            if not all(counts):
                result, _ = make_prediction(model, desc0, desc1, 1, indices, counts)
                return {
                    **result,
                    "stop": 0,
                    **({"trace": []} if collect else {}),
                    **({"profile": timer.times} if profile else {}),
                }
            previous_mean = previous_matches = None
            trace = []
            probability = None
            for i in range(total):
                layer = i + 1
                with timer.stage("transformer_ms"):
                    desc0, desc1 = model.transformers[i](desc0, desc1, *encodings)
                prediction = assignment = None
                stats = mean = None
                if i < total - 1:
                    with timer.stage("feature_ms"):
                        confidence = model.token_confidence[i](desc0, desc1)
                        matchability = None
                        if mode != "confidence" or self.width_confidence > 0:
                            matchability = tuple(
                                model.log_assignment[i].get_matchability(d)
                                for d in (desc0, desc1)
                            )
                        if mode == "correspondence":
                            prediction, assignment = make_prediction(
                                model, desc0, desc1, layer, indices, counts
                            )
                        stats, mean = extract_features(
                            layer,
                            total,
                            confidence,
                            (desc0.shape[1], desc1.shape[1]),
                            model.confidence_thresholds[i],
                            previous_mean,
                            matchability,
                            prediction,
                            assignment,
                            previous_matches,
                            data,
                            mode=mode,
                        )
                        previous_mean = mean
                        if prediction is not None:
                            previous_matches = prediction["matches0"]
                    if not collect and layer >= self.minimum_layers:
                        with timer.stage("mlp_ms"):
                            probability = self.controller(stats).sigmoid()
                        with timer.stage("decision_ms"):
                            keep_going = should_continue(
                                probability,
                                layer,
                                self.minimum_layers,
                                total,
                                self.probability_threshold,
                            )
                    else:
                        keep_going = True
                else:
                    keep_going = False
                if collect or not keep_going:
                    if prediction is None:
                        with timer.stage("assignment_ms"):
                            prediction, assignment = make_prediction(
                                model, desc0, desc1, layer, indices, counts
                            )
                    if collect:
                        trace.append({"features": stats, "prediction": prediction})
                    if not keep_going:
                        return {
                            **prediction,
                            **({"trace": trace} if collect else {}),
                            **({"profile": timer.times} if profile else {}),
                            "improvement_probability": (
                                probability.reshape(1)
                                if probability is not None
                                else None
                            ),
                        }
                if self.width_confidence > 0:
                    with timer.stage("pruning_ms"):
                        descs = [desc0, desc1]
                        for side in range(2):
                            if descs[side].shape[1] > model.pruning_min_kpts(device):
                                keep = (
                                    matchability[side][0] > 1 - self.width_confidence
                                ) | (
                                    confidence[side][0]
                                    <= model.confidence_thresholds[i]
                                )
                                # Retain one token if all would be removed, so the
                                # subsequent depth decision has a valid attention input.
                                if not bool(keep.any()):
                                    keep[matchability[side][0].argmax()] = True
                                ids = torch.where(keep)[0]
                                indices[side] = indices[side][ids]
                                descs[side] = descs[side].index_select(1, ids)
                                encodings[side] = encodings[side].index_select(-2, ids)
                        desc0, desc1 = descs
        raise RuntimeError("No transformer output")

    @torch.inference_mode()
    def collect_batch(self, pairs):
        """Batch equal-length pairs without padding or changing detections.

        Width-pruned/empty/singleton groups use the existing single-pair path.
        Assignment and statistics are computed per pair after each batched layer.
        """
        groups = {}
        outputs = [None] * len(pairs)
        for index, data in enumerate(pairs):
            counts = tuple(data[f"image{s}"]["descriptors"].shape[1] for s in (0, 1))
            if self.width_confidence > 0 or not all(counts):
                outputs[index] = self(data, collect=True)["trace"]
            else:
                groups.setdefault(counts, []).append(index)
        model = self.matcher
        for counts, indices_in_batch in groups.items():
            if len(indices_in_batch) == 1:
                index = indices_in_batch[0]
                outputs[index] = self(pairs[index], collect=True)["trace"]
                continue
            descs, encodings = [], []
            with torch.autocast(device_type="cuda", enabled=model.conf.mp):
                for side in (0, 1):
                    images = [pairs[j][f"image{side}"] for j in indices_in_batch]
                    points = torch.cat([
                        normalize_keypoints(im["keypoints"], im["image_size"])
                        for im in images
                    ])
                    if model.conf.add_scale_ori:
                        points = torch.cat([points] + [
                            torch.cat([im[k] for im in images]).unsqueeze(-1)
                            for k in ("scales", "oris")
                        ], -1)
                    desc = torch.cat([im["descriptors"].detach() for im in images])
                    if desc.shape[-1] != model.conf.input_dim:
                        raise ValueError("Descriptor dimension differs from backbone")
                    if torch.is_autocast_enabled():
                        desc = desc.half()
                    descs.append(model.input_proj(desc))
                    encodings.append(model.posenc(points))
                means = [None] * len(indices_in_batch)
                matches = [None] * len(indices_in_batch)
                traces = [[] for _ in indices_in_batch]
                ids = [torch.arange(n, device=descs[0].device) for n in counts]
                for i in range(model.conf.n_layers):
                    descs = model.transformers[i](*descs, *encodings)
                    for local, original in enumerate(indices_in_batch):
                        d0, d1 = [d[local:local + 1] for d in descs]
                        prediction, assignment = make_prediction(
                            model, d0, d1, i + 1, ids, counts
                        )
                        stats = None
                        if i < model.conf.n_layers - 1:
                            stats, means[local] = extract_features(
                                i + 1, model.conf.n_layers,
                                model.token_confidence[i](d0, d1), counts,
                                model.confidence_thresholds[i], means[local],
                                tuple(model.log_assignment[i].get_matchability(d)
                                      for d in (d0, d1)),
                                prediction, assignment, matches[local], pairs[original],
                                mode="correspondence",
                            )
                            matches[local] = prediction["matches0"]
                        traces[local].append({"features": stats, "prediction": prediction})
                for local, original in enumerate(indices_in_batch):
                    outputs[original] = traces[local]
        return outputs
