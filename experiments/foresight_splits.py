"""Reproducible within-scene, image-disjoint training/validation partitions."""

from pathlib import Path

import numpy as np


def image_id(path):
    return str(Path(path).resolve())


def split_collection(rows, scene_splits, validation_fraction=0.2, seed=0):
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be strictly between zero and one")
    training = set(scene_splits["train"])
    testing = set(scene_splits["test"])
    if training & testing:
        raise ValueError("Training and testing scenes overlap")
    rng = np.random.default_rng(seed)
    assignment = {}
    for scene in sorted(training):
        images = sorted({image_id(r[f"image{s}"]) for r in rows
                         if r["scene"] == scene for s in (0, 1)})
        if len(images) < 4:
            raise ValueError(f"Scene {scene} needs at least four distinct images")
        count = min(len(images) - 2, max(2, round(len(images) * validation_fraction)))
        val_images = set(rng.permutation(images)[:count])
        for path in images:
            assignment[path] = "val" if path in val_images else "train"
    partitions, dropped = {name: [] for name in ("train", "val", "test")}, []
    for row in rows:
        if row["scene"] in testing:
            partition = "test"
        elif row["scene"] in training:
            sides = [assignment[image_id(row[f"image{s}"])] for s in (0, 1)]
            if sides[0] != sides[1]:
                dropped.append(row["id"])
                continue
            partition = sides[0]
        else:
            raise ValueError(f"Scene {row['scene']} is missing from the scene split")
        partitions[partition].append(row)
    if not partitions["train"] or not partitions["val"]:
        raise ValueError(
            "Image split produced no usable training or validation pairs. "
            "Collect more pairs (remove --limit-per-scene), increase "
            "--validation-fraction, or choose another --split-seed."
        )
    image_sets = {p: {image_id(r[f"image{s}"]) for r in group for s in (0, 1)}
                  for p, group in partitions.items()}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if image_sets[a] & image_sets[b]:
            raise ValueError(f"Images overlap {a} and {b}")
    spec = dict(
        format="pair_ids_v1", unit="image", seed=seed,
        validation_fraction=validation_fraction, scene_splits=scene_splits,
        dropped_pair_ids=dropped,
        **{p: [r["id"] for r in group] for p, group in partitions.items()},
    )
    return partitions, spec


def validate_trace_split(spec, metadata):
    """Validate exact pair membership, scene provenance and image separation."""
    if spec.get("format") != "pair_ids_v1":
        raise ValueError("Expected generated pair_ids_v1 split")
    entries = {e["id"]: e for e in metadata["pairs"]}
    if len(entries) != len(metadata["pairs"]):
        raise ValueError("Duplicate pair IDs in metadata")
    seen, images = set(), {}
    scenes = spec["scene_splits"]
    if set(scenes["train"]) & set(scenes["test"]):
        raise ValueError("Training/test scenes overlap")
    for partition in ("train", "val", "test"):
        ids = spec[partition]
        if partition != "test" and not ids:
            raise ValueError(f"Empty {partition} split")
        if len(ids) != len(set(ids)) or seen & set(ids):
            raise ValueError("Duplicate or overlapping pair IDs")
        if set(ids) - entries.keys():
            raise ValueError("Split references pairs missing from this cache")
        allowed = scenes["test" if partition == "test" else "train"]
        for pair_id in ids:
            entry = entries[pair_id]
            if entry["scene"] not in allowed or entry["partition"] != partition:
                raise ValueError("Trace scene or partition differs from split")
        images[partition] = {image_id(entries[i][f"image{s}"])
                             for i in ids for s in (0, 1)}
        seen.update(ids)
    if seen != entries.keys():
        raise ValueError("Split must account for every collected pair")
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if images[a] & images[b]:
            raise ValueError(f"Image leakage between {a} and {b}")
