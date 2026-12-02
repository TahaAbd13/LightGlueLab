"""Test-only comparisons on the generated pair split, using cached detections."""

import json
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from lightglue.depth_controller import DepthController
from lightglue.foresight import ForesightLightGlue, synchronize

from .foresight_data import (
    build_models, device_data, digest_file, model_digest, record_geometry, write_json,
)
from .foresight_splits import image_id, validate_trace_split

METHODS = ("original_adaptive", "fixed_3", "fixed_5", "fixed_7", "fixed_9", "mlp")


def select_test_entries(metadata, splits, checkpoint, scene="0022"):
    """Check provenance before loading images, traces, or pretrained models."""
    if metadata.get("status") != "complete":
        raise ValueError("Complete trace collection before testing")
    if metadata.get("split") != splits:
        raise ValueError("Test split differs from collection metadata")
    validate_trace_split(splits, metadata)
    if checkpoint.get("data_split") != splits:
        raise ValueError("Checkpoint was trained with a different split; use its original cache")
    used = set(checkpoint.get("train_scenes", [])) | set(checkpoint.get("val_scenes", []))
    if scene in used:
        raise ValueError("Test scene was used for training or checkpoint selection")
    if scene not in splits["scene_splits"]["test"] or scene not in checkpoint.get("test_scenes", []):
        raise ValueError("Requested scene is not reserved for testing")
    cfg = metadata["config"]
    if cfg != checkpoint.get("cache_config"):
        raise ValueError("Cache configuration differs from controller training")
    if cfg["n_layers"] != 9 or cfg["width_confidence"] != -1:
        raise ValueError("This comparison requires nine layers and width pruning disabled")
    ids = set(splits["test"])
    entries = [e for e in metadata["pairs"] if e["id"] in ids and e["scene"] == scene]
    if not entries:
        raise ValueError("No test pairs for the requested scene")
    return entries


@contextmanager
def original_configuration(matcher, depth=9, adaptive=False):
    old = (matcher.conf.n_layers, matcher.conf.depth_confidence, matcher.conf.width_confidence)
    matcher.conf.n_layers = depth
    matcher.conf.depth_confidence = 0.95 if adaptive else -1
    matcher.conf.width_confidence = -1
    try:
        yield
    finally:
        (matcher.conf.n_layers, matcher.conf.depth_confidence,
         matcher.conf.width_confidence) = old


@torch.inference_mode()
def original_forward(matcher, data, depth=9, adaptive=False):
    with original_configuration(matcher, depth, adaptive):
        result = matcher(data)
    if any(data[f"image{s}"]["keypoints"].shape[1] == 0 for s in (0, 1)):
        result["stop"] = 0  # No transformer was actually executed.
    return result


@torch.inference_mode()
def measure(function, device, repeats, warmup):
    for _ in range(warmup):
        function()
    synchronize(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    times, result = [], None
    for _ in range(repeats):
        synchronize(device)
        start = perf_counter()
        result = function()
        synchronize(device)
        times.append(1000 * (perf_counter() - start))
    peak = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None
    return result, float(np.mean(times)), float(np.std(times)), peak


def pose_auc(errors):
    """Failed poses count in the denominator; AUC values are normalized to [0,1]."""
    errors = np.sort(np.asarray(errors, dtype=float))
    if not len(errors) or np.isnan(errors).any() or (errors < 0).any():
        raise ValueError("Pose errors must be nonnegative; use infinity for failures")
    x = np.r_[0.0, errors]
    y = np.r_[0.0, np.arange(1, len(errors) + 1) / len(errors)]
    integrate = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    values = {}
    for threshold in (5, 10, 20):
        end = np.searchsorted(x, threshold, side="right")
        values[f"auc@{threshold}"] = float(integrate(
            np.r_[y[:end], y[end - 1]], np.r_[x[:end], threshold]
        ) / threshold)
    return values


def premature_stop(qualities, depth, current_quality, threshold):
    return bool(depth > 0 and depth < len(qualities)
                and max(qualities[depth:]) - current_quality > threshold)


def summarize(rows):
    results = {}
    for method in (*METHODS, "oracle_best"):
        group = [r for r in rows if r["method"] == method]
        if not group:
            continue
        summary = dict(pairs=len(group), **pose_auc([r["pose_error"] for r in group]))
        for key in ("precision", "num_matches", "num_correct", "depth", "matcher_ms",
                    "feature_ms", "mlp_ms", "premature_stop", "pose_success"):
            values = [r[key] for r in group if r[key] is not None]
            summary[key] = float(np.mean(values)) if values else None
        for key in ("rotation_error", "translation_error"):
            values = np.asarray([r[key] for r in group])
            summary[f"{key}_median_all"] = float(np.median(values))
            finite = values[np.isfinite(values)]
            summary[f"{key}_mean_successful"] = float(finite.mean()) if len(finite) else None
        peaks = [r["peak_gpu_mib"] for r in group if r["peak_gpu_mib"] is not None]
        summary["peak_gpu_mib"] = max(peaks) if peaks else None
        results[method] = summary
    return results


def write_report(report, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    methods = report["methods"]
    figure, axes = plt.subplots(1, 2, figsize=(13, 5))
    for name, metrics in methods.items():
        for ax, key, label in zip(axes, ("matcher_ms", "depth"),
                                  ("Matching latency (ms)", "Mean executed layers")):
            if metrics[key] is None:
                continue
            point = (metrics[key], metrics["auc@20"] * 100)
            ax.scatter(*point, marker="*" if name == "oracle_best" else "o")
            ax.annotate(name, point, xytext=(4, 5), textcoords="offset points", fontsize=8)
            ax.set_xlabel(label)
            ax.set_ylabel("Pose AUC@20° (%)")
            ax.grid(alpha=0.25)
            ax.margins(0.2)
    figure.suptitle(f"Test scene {report['scene']} — {report['pair_count']} pairs")
    figure.tight_layout()
    for extension in ("png", "pdf"):
        figure.savefig(output / f"tradeoffs.{extension}", dpi=180, bbox_inches="tight")
    plt.close(figure)
    lines = [f"# Test comparison: scene {report['scene']}", "",
             "AUC and precision are percentages. Latency measures cached-feature matching only.", "",
             "| Method | AUC@5 | AUC@10 | AUC@20 | Precision | Matches | Layers | Matching ms |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, m in methods.items():
        values = [100 * m[k] for k in ("auc@5", "auc@10", "auc@20", "precision")]
        values += [m[k] for k in ("num_matches", "depth", "matcher_ms")]
        lines.append("| " + name + " | " + " | ".join(
            "n/a" if v is None else f"{v:.3f}" for v in values
        ) + " |")
    learned, baseline = methods["mlp"], methods["original_adaptive"]
    lines += ["", f"MLP minus baseline AUC@20: {100 * (learned['auc@20'] - baseline['auc@20']):+.2f} percentage points.",
              f"MLP/baseline matching latency: {learned['matcher_ms'] / baseline['matcher_ms']:.3f}x.", ""]
    lines.extend(report["notes"])
    (output / "REPORT.md").write_text("\n".join(lines) + "\n")


def evaluate_test(cache, checkpoint_path, output, scene="0022", device="cpu",
                  repeats=3, warmup=1, minimum_layers=1, seed=0):
    if repeats < 1 or warmup < 0 or not 1 <= minimum_layers <= 9:
        raise ValueError("Use repeats >= 1, warmup >= 0, minimum_layers in [1,9]")
    cache, output, device = Path(cache), Path(output), torch.device(device)
    metadata = json.loads((cache / "metadata.json").read_text())
    splits = json.loads((cache / "splits.json").read_text())
    controller, checkpoint = DepthController.from_checkpoint(checkpoint_path, "cpu")
    entries = select_test_entries(metadata, splits, checkpoint, scene)
    if checkpoint.get("cache_metadata_sha256") != digest_file(cache / "metadata.json"):
        raise ValueError("Cache changed since training; use the cache that produced this checkpoint")
    cfg = metadata["config"]
    extractor, matcher = build_models(cfg["feature_type"], device, cfg["max_keypoints"], cfg["flash"])
    if (model_digest(matcher) != cfg["backbone_sha256"]
            or model_digest(extractor) != cfg["extractor_sha256"]):
        raise ValueError("Pretrained weights differ from trace collection")
    del extractor  # Feature extraction is not part of this cached-feature benchmark.
    controller.to(device)
    policy = ForesightLightGlue(matcher, controller, checkpoint["probability_threshold"], minimum_layers)
    full_trace = ForesightLightGlue(matcher)
    geometry = {k: cfg[k] for k in ("tau", "ransac_pixels", "epipolar_threshold", "seed")}
    threshold = checkpoint["improvement_threshold"]
    output.mkdir(parents=True, exist_ok=True)
    report = dict(status="running", scene=scene, pair_count=len(entries), device=str(device),
                  checkpoint_sha256=digest_file(checkpoint_path),
                  cache_metadata_sha256=digest_file(cache / "metadata.json"),
                  repeats=repeats, warmup=warmup, minimum_layers=minimum_layers,
                  probability_threshold=checkpoint["probability_threshold"],
                  improvement_threshold=threshold, order_seed=seed, cache_config=cfg,
                  notes=[
                      "Timing excludes image loading, extraction, feature transfer and RANSAC; it is not end-to-end latency.",
                      "Feature/MLP overhead is a separate synchronized profiling pass, not added to ordinary timing.",
                      "Width pruning is disabled for every method; original adaptive depth uses threshold 0.95.",
                      "Oracle uses live all-layer ground-truth quality, has no deployable latency, and is omitted from the latency plot.",
                      "All-layer quality is recomputed per pair to avoid mixing batched collection numerics with live single-pair inference.",
                      "Matching precision uses ground-truth symmetric epipolar error, not exact 3D correspondence labels.",
                      "Failed poses remain in AUC denominators; nonfinite error summaries are null in JSON.",
                      "GPU memory is peak PyTorch allocated memory including resident matcher/controller; it is null on CPU.",
                      "Scene 0022 was used for validation in earlier experiments in this project; this is not a previously untouched test set.",
                  ])
    write_json(output / "summary.json", report)
    rows = []
    write_json(output / "pairs.json", rows)
    rng = np.random.default_rng(seed)
    with torch.inference_mode():
        for index, entry in enumerate(entries):
            item = torch.load(cache / entry["file"], map_location="cpu", weights_only=True)
            pair = item["pair"]
            if (pair["id"] != entry["id"] or pair["scene"] != scene or item.get("partition") != "test"
                    or any(image_id(pair[f"image{s}"]) != image_id(entry[f"image{s}"]) for s in (0, 1))):
                raise ValueError("Trace identity differs from its test metadata")
            data = device_data(item["data"], device)
            trace = full_trace(data, collect=True)["trace"]
            empty = not trace
            if empty:
                prediction = policy(data)
                layer_metrics = [record_geometry(prediction, data, pair, **geometry)] * 9
            else:
                layer_metrics = [record_geometry(t["prediction"], data, pair, **geometry) for t in trace]
            del trace
            qualities = [m["quality"] for m in layer_metrics]
            oracle_depth = 0 if empty else int(np.argmax(qualities)) + 1
            order = list(METHODS)
            rng.shuffle(order)
            for method in order:
                if method == "mlp":
                    run = lambda: policy(data)
                else:
                    depth = 9 if method == "original_adaptive" else int(method.split("_")[1])
                    run = lambda depth=depth, adaptive=(method == "original_adaptive"): original_forward(matcher, data, depth, adaptive)
                prediction, elapsed, std, peak = measure(run, device, repeats, warmup)
                metrics = record_geometry(prediction, data, pair, **geometry)
                stages = policy(data, profile=True)["profile"] if method == "mlp" else {}
                depth = int(prediction["stop"])
                rows.append(dict(id=pair["id"], scene=scene, method=method, **metrics,
                                 depth=depth, matcher_ms=elapsed, matcher_std_ms=std,
                                 feature_ms=stages.get("feature_ms") if method == "mlp" else None,
                                 mlp_ms=stages.get("mlp_ms") if method == "mlp" else None,
                                 peak_gpu_mib=peak,
                                 premature_stop=premature_stop(qualities, depth, metrics["quality"], threshold)))
            rows.append(dict(id=pair["id"], scene=scene, method="oracle_best",
                             **layer_metrics[max(0, oracle_depth - 1)], depth=oracle_depth,
                             matcher_ms=None, matcher_std_ms=None, feature_ms=None, mlp_ms=None,
                             peak_gpu_mib=None, premature_stop=False))
            write_json(output / "pairs.json", rows)
            print(f"Tested {index + 1}/{len(entries)}: {scene}/{pair['id']}", flush=True)
    report["methods"] = summarize(rows)
    write_report(report, output)
    report["status"] = "complete"
    write_json(output / "summary.json", report)
    return report
