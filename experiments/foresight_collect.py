"""Collect partitioned traces with batched matching and bounded CPU workers."""

import hashlib
import json
import multiprocessing
from collections import OrderedDict, deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import torch

from lightglue.depth_controller import FEATURE_NAMES, FEATURE_VERSION, improvement_targets
from lightglue.foresight import ForesightLightGlue
from lightglue.utils import load_image

from .foresight_data import (
    build_models, cpu_data, device_data, digest_file, model_digest,
    read_manifest, validate_splits, write_json,
)
from .foresight_splits import split_collection


def _load_image(path):
    return load_image(path), digest_file(path)


def _worker_init():
    import cv2

    torch.set_num_threads(1)
    cv2.setNumThreads(1)


def _finish_trace(item, matched_points, options, destination):
    """CPU-only worker: independent RANSAC seeds, labels, and trace serialization."""
    from .foresight_geometry import evaluate_geometry

    row = item["pair"]
    metrics = [evaluate_geometry(
        p0, p1, row["K0"], row["K1"], row["T_0to1"], **options
    ) for p0, p1 in matched_points]
    qualities = torch.tensor([m["quality"] for m in metrics])
    labels, gains = improvement_targets(qualities)
    item.update(qualities=qualities, labels_at_001=labels, gains=gains, metrics=metrics)
    torch.save(item, destination)


def _trace_payload(row, partition, data, trace, hashes):
    empty = not trace
    if empty:
        points = [(torch.empty(0, 2).numpy(), torch.empty(0, 2).numpy())] * 9
        features = torch.zeros(8, len(FEATURE_NAMES))
        confidence_quality = torch.zeros(9)
    else:
        points = []
        for observation in trace:
            matches = observation["prediction"]["matches"][0]
            points.append(tuple(
                data[f"image{s}"]["keypoints"][0, matches[:, s]].cpu().numpy()
                for s in (0, 1)
            ))
        features = torch.stack([t["features"] for t in trace[:-1]]).cpu()
        scores = [t["prediction"]["scores"][0] for t in trace]
        confidence_quality = torch.stack([
            s.mean() if s.numel() else s.new_zeros(()) for s in scores
        ]).cpu()
    return dict(
        pair=row, partition=partition, data=cpu_data(data), features=features,
        confidence_qualities=confidence_quality, empty=empty, image_sha256=hashes,
    ), points


def collect(
    manifest, output, device="cpu", feature_type="superpoint", max_keypoints=512,
    resize=640, tau=10.0, ransac_pixels=1.0, epipolar_threshold=1e-4,
    limit_per_scene=None, seed=0, flash=False, width_confidence=-1,
    splits=None, validation_fraction=0.2, split_seed=0, batch_size=4,
    io_workers=2, geometry_workers=2, feature_cache_size=128,
):
    if batch_size < 1 or io_workers < 0 or geometry_workers < 0 or feature_cache_size < 0:
        raise ValueError("Batch size must be positive; worker/cache sizes nonnegative")
    if tau <= 0 or ransac_pixels <= 0 or epipolar_threshold <= 0:
        raise ValueError("Geometry scales must be positive")
    rows = read_manifest(manifest, limit_per_scene)
    scene_splits = (
        json.loads(Path(splits).read_text()) if splits is not None
        else {"train": ["0015"], "test": ["0022"]}
    )
    validate_splits(scene_splits, {r["scene"] for r in rows})
    partitions, spec = split_collection(rows, scene_splits, validation_fraction, split_seed)
    partition_by_id = {r["id"]: p for p, group in partitions.items() for r in group}
    rows = [r for r in rows if r["id"] in partition_by_id]
    output = Path(output)
    for partition in partitions:
        (output / partition).mkdir(parents=True, exist_ok=True)
    meta = dict(
        status="collecting", pairs=[], format_version=2, split=spec,
        manifest_sha256=digest_file(manifest), device=str(device),
        limit_per_scene=limit_per_scene,
        collection=dict(batch_size=batch_size, io_workers=io_workers,
                        geometry_workers=geometry_workers, feature_cache_size=feature_cache_size),
    )
    # Invalidate an older cache index before replacing any trace files.
    write_json(output / "metadata.json", meta)
    write_json(output / "splits.json", spec)
    print("Partitioned pairs: " + ", ".join(f"{p}={len(g)}" for p, g in partitions.items())
          + f"; dropped cross-split pairs={len(spec['dropped_pair_ids'])}", flush=True)
    torch.manual_seed(seed)
    extractor, matcher = build_models(feature_type, device, max_keypoints, flash)
    runner = ForesightLightGlue(matcher, width_confidence=width_confidence)
    meta["config"] = dict(
        feature_version=FEATURE_VERSION, feature_names=list(FEATURE_NAMES),
        feature_type=feature_type, max_keypoints=max_keypoints, resize=resize,
        tau=tau, ransac_pixels=ransac_pixels, epipolar_threshold=epipolar_threshold,
        seed=seed, flash=flash, width_confidence=width_confidence,
        filter_threshold=matcher.conf.filter_threshold, n_layers=matcher.conf.n_layers,
        backbone_sha256=model_digest(matcher), extractor_sha256=model_digest(extractor),
        origin=extractor.conf.origin, torch=str(torch.__version__),
    )
    write_json(output / "metadata.json", meta)
    geometry_options = dict(tau=tau, ransac_pixels=ransac_pixels,
                            epipolar_threshold=epipolar_threshold, seed=seed)
    cache, pending = OrderedDict(), deque()

    def finish_one():
        future, entry = pending.popleft()
        if future is not None:
            future.result()  # Propagate worker errors; never mark a partial cache complete.
        meta["pairs"].append(entry)
        print(f"Collected {len(meta['pairs'])}/{len(rows)}: "
              f"{entry['partition']}/{entry['scene']}/{entry['id']}", flush=True)

    with ExitStack() as stack:
        io_pool = stack.enter_context(ThreadPoolExecutor(io_workers)) if io_workers else None
        geometry_pool = stack.enter_context(ProcessPoolExecutor(
            geometry_workers, mp_context=multiprocessing.get_context("spawn"),
            initializer=_worker_init,
        )) if geometry_workers else None
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            paths = list(dict.fromkeys(r[f"image{s}"] for r in batch for s in (0, 1)))
            current = {path: cache[path] for path in paths if path in cache}
            for path in current:
                cache.move_to_end(path)
            missing = [path for path in paths if path not in current]
            loaded = io_pool.map(_load_image, missing) if io_pool else map(_load_image, missing)
            with torch.inference_mode():
                for path, (image, sha) in zip(missing, loaded):
                    # Keep the extractor's original resize/coordinate behavior.
                    feats = extractor.extract(image.to(device), resize=resize)
                    feats = {k: v.detach().cpu() for k, v in feats.items()
                             if isinstance(v, torch.Tensor)}
                    current[path] = (feats, sha)
                    if feature_cache_size:
                        cache[path] = (feats, sha)
                        while len(cache) > feature_cache_size:
                            cache.popitem(last=False)
                inputs, hashes = [], []
                for row in batch:
                    pair, pair_hashes = {}, []
                    for side in (0, 1):
                        feats, sha = current[row[f"image{side}"]]
                        if f"size{side}" in row:
                            actual = tuple(int(v) for v in feats["image_size"][0])
                            if actual != tuple(int(v) for v in row[f"size{side}"]):
                                raise ValueError("Image dimensions differ from camera calibration")
                        pair[f"image{side}"] = feats
                        pair_hashes.append(sha)
                    inputs.append(device_data(pair, device))
                    hashes.append(pair_hashes)
                traces = runner.collect_batch(inputs)
                for row, data, trace, pair_hashes in zip(batch, inputs, traces, hashes):
                    partition = partition_by_id[row["id"]]
                    name = hashlib.sha256(row["id"].encode()).hexdigest()[:24] + ".pt"
                    relative = str(Path(partition) / name)
                    item, points = _trace_payload(row, partition, data, trace, pair_hashes)
                    entry = dict(id=row["id"], scene=row["scene"], partition=partition,
                                 file=relative, image0=row["image0"], image1=row["image1"])
                    if geometry_pool:
                        future = geometry_pool.submit(
                            _finish_trace, item, points, geometry_options, output / relative
                        )
                    else:
                        _finish_trace(item, points, geometry_options, output / relative)
                        future = None
                    pending.append((future, entry))
                    if len(pending) >= 2 * batch_size:
                        finish_one()
            # Do not hold GPU descriptors/assignment outputs while awaiting CPU jobs.
            del inputs, traces, data, trace
            while pending and (pending[0][0] is None or pending[0][0].done()):
                finish_one()
            write_json(output / "metadata.json", meta)
        while pending:
            finish_one()
    meta["status"] = "complete"
    write_json(output / "metadata.json", meta)
    return meta
