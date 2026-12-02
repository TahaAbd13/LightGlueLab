"""Inference-only statistics and the trainable future-improvement classifier."""

import torch
from torch import nn

FEATURE_NAMES = (
    "layer_fraction",
    "keypoints0",
    "keypoints1",
    "confidence_mean",
    "confidence_std",
    "confidence_high_fraction",
    "confidence_delta",
    "matchability_mean",
    "matchability_low_fraction",
    "match_count",
    "score_mean",
    "score_margin",
    "match_stability",
    "coverage0",
    "coverage1",
)
FEATURE_DIMS = {"confidence": 7, "cheap": 9, "correspondence": 15}
FEATURE_VERSION = 1


def feature_names(mode):
    return FEATURE_NAMES[: FEATURE_DIMS[mode]]


def _mean(x):
    return x.mean() if x.numel() else x.new_zeros(())


def coverage(points, size, grid=4):
    """Fraction of occupied cells in a fixed grid, in original image coordinates."""
    if not points.numel():
        return points.new_zeros(())
    cell = (points / size.to(points).clamp_min(1) * grid).long().clamp(0, grid - 1)
    occupied = points.new_zeros(grid * grid)
    occupied.scatter_(0, cell[:, 1] * grid + cell[:, 0], 1)
    return occupied.mean()


def extract_features(
    layer,
    total_layers,
    confidence,
    counts,
    threshold,
    previous_mean=None,
    matchability=None,
    prediction=None,
    assignment=None,
    previous_matches=None,
    data=None,
    mode="cheap",
    count_scale=2048.0,
):
    """Return one vector on the input device; no .cpu()/.item() in this path.

    Count features use a fixed divisor; training-set standardization follows in
    the controller. Confidence std is population std (finite for one point).
    Stability is Jaccard overlap of exact matched index pairs, with empty/empty=0.
    """
    if mode not in FEATURE_DIMS or count_scale <= 0:
        raise ValueError("Unknown feature mode or invalid count scale")
    c = torch.cat(confidence, dim=-1).float().reshape(-1)
    mean = _mean(c)
    stats = [
        c.new_tensor(layer / total_layers),
        c.new_tensor(counts[0] / count_scale),
        c.new_tensor(counts[1] / count_scale),
        mean,
        c.std(unbiased=False) if c.numel() else c.new_zeros(()),
        _mean((c >= threshold).float()),
        mean - previous_mean if previous_mean is not None else mean * 0,
    ]
    if mode != "confidence":
        a = torch.cat(matchability, dim=-1).float().reshape(-1)
        stats += [_mean(a), _mean((a < 0.1).float())]
    if mode == "correspondence":
        m = prediction["matches"][0]
        s = prediction["scores"][0].float()
        current = prediction["matches0"][0]
        if previous_matches is None:
            stability = mean * 0
        else:
            previous = previous_matches[0]
            intersection = ((current >= 0) & (current == previous)).sum()
            union = (current >= 0).sum() + (previous >= 0).sum() - intersection
            stability = intersection.float() / union.clamp_min(1)
        real = assignment[0, :-1, :-1].float().exp()
        # Mean top-one minus top-two score for rows with an accepted match.
        if real.shape[1] >= 2 and real.shape[0]:
            top = real.topk(2, dim=-1).values
            local_valid = prediction["active_matches0"][0] >= 0
            margin = _mean((top[:, 0] - top[:, 1])[local_valid])
        else:
            margin = mean * 0
        stats += [c.new_tensor(len(m) / count_scale), _mean(s), margin, stability]
        for side in range(2):
            image = data[f"image{side}"]
            stats.append(
                coverage(image["keypoints"][0, m[:, side]], image["image_size"][0])
            )
    return torch.stack(stats), mean


class DepthController(nn.Module):
    """Standardization -> Linear(D,64) -> ReLU -> Linear(64,32) -> ReLU -> logit."""

    def __init__(self, feature_mode="cheap"):
        super().__init__()
        self.feature_mode = feature_mode
        dim = FEATURE_DIMS[feature_mode]
        self.register_buffer("feature_mean", torch.zeros(dim))
        self.register_buffer("feature_std", torch.ones(dim))
        self.net = nn.Sequential(
            nn.Linear(dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    @torch.no_grad()
    def fit_normalization(self, training_features):
        if training_features.ndim != 2 or not len(training_features):
            raise ValueError("Normalization requires nonempty training features")
        self.feature_mean.copy_(training_features.mean(0))
        self.feature_std.copy_(training_features.std(0, unbiased=False).clamp_min(1e-6))

    def forward(self, features):
        normalized = (features.float() - self.feature_mean) / self.feature_std
        return self.net(normalized).squeeze(-1)

    @classmethod
    def from_checkpoint(cls, path, device="cpu"):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint.get("feature_version") != FEATURE_VERSION:
            raise ValueError("Unsupported controller feature version")
        model = cls(checkpoint["feature_mode"])
        if checkpoint["feature_names"] != list(feature_names(model.feature_mode)):
            raise ValueError("Controller feature schema mismatch")
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        model.to(device).eval().requires_grad_(False)
        return model, checkpoint


def improvement_targets(quality, threshold=0.01, cost_weight=0.0):
    """Strict future improvement; last layer has no decision and is excluded.

    Optional cost penalizes each extra layer in normalized quality units.
    Output shapes: [..., L-1]. Failures must already have quality zero.
    """
    q = torch.as_tensor(quality, dtype=torch.float32)
    if q.ndim < 1 or q.shape[-1] < 2:
        raise ValueError("Need at least two layer qualities")
    if not torch.isfinite(q).all() or ((q < 0) | (q > 1)).any():
        raise ValueError("Quality must be finite and normalized to [0,1]")
    if threshold < 0 or cost_weight < 0:
        raise ValueError("Improvement threshold and cost weight must be nonnegative")
    gains = []
    for i in range(q.shape[-1] - 1):
        steps = torch.arange(1, q.shape[-1] - i, device=q.device)
        future = q[..., i + 1 :] - q[..., i, None] - cost_weight * steps
        gains.append(future.max(dim=-1).values)
    gains = torch.stack(gains, -1)
    return (gains > threshold).float(), gains


def should_continue(probability, layer, minimum_layers, maximum_layers, threshold):
    if layer >= maximum_layers:
        return False
    if layer < minimum_layers:
        return True
    return bool(probability > threshold)
