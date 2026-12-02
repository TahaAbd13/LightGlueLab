"""Dataset manifests, scene partitions, and frozen model construction."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from lightglue import ALIKED, LightGlue, SuperPoint
from lightglue.utils import load_image


def digest_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def model_digest(model):
    h = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def write_json(path, data):
    def clean(value):
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [clean(v) for v in value]
        if isinstance(value, (float, np.floating)) and not np.isfinite(value):
            return None
        return value

    Path(path).write_text(json.dumps(clean(data), indent=2, allow_nan=False) + "\n")


def prepare_megadepth(root, destination):
    """Convert the local MegaDepth-1500 pairs.txt/views.txt PINHOLE export.

    views.txt rows: path, world-to-camera R (9), t (3), PINHOLE, w,h,fx,fy,cx,cy.
    For other MegaDepth formats supply the documented JSONL manifest directly.
    """
    root = Path(root).resolve()
    views = {}
    for line in (root / "views.txt").read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        fields = line.split()
        if len(fields) != 20 or fields[13] != "PINHOLE":
            raise ValueError("Expected PINHOLE views.txt export with 20 fields")
        extrinsic = np.eye(4)
        extrinsic[:3, :3] = np.array(fields[1:10], float).reshape(3, 3)
        extrinsic[:3, 3] = np.array(fields[10:13], float)
        width, height, fx, fy, cx, cy = map(float, fields[14:])
        k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
        views[fields[0]] = (k, extrinsic, [width, height])
    rows = []
    for index, line in enumerate((root / "pairs.txt").read_text().splitlines()):
        if not line.strip() or line.startswith("#"):
            continue
        a, b = line.split()[:2]
        if Path(a).parts[0] != Path(b).parts[0]:
            raise ValueError("Pair crosses scenes")
        k0, t0, size0 = views[a]
        k1, t1, size1 = views[b]
        rows.append(
            dict(
                id=f"md_{index:06d}",
                scene=Path(a).parts[0],
                image0=str(root / "images" / a),
                image1=str(root / "images" / b),
                K0=k0.tolist(),
                K1=k1.tolist(),
                T_0to1=(t1 @ np.linalg.inv(t0)).tolist(),
                size0=size0,
                size1=size1,
            )
        )
    Path(destination).parent.mkdir(parents=True, exist_ok=True)
    with open(destination, "w") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
    return rows


def read_manifest(path, limit_per_scene=None):
    path = Path(path).resolve()
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    ids, counts, selected = set(), {}, []
    for row in rows:
        if row["id"] in ids:
            raise ValueError("Pair IDs must be unique")
        ids.add(row["id"])
        if not isinstance(row["scene"], str) or not row["scene"]:
            raise ValueError("Scene IDs must be nonempty strings")
        for side in range(2):
            p = Path(row[f"image{side}"])
            row[f"image{side}"] = str(p if p.is_absolute() else path.parent / p)
            k = np.asarray(row[f"K{side}"], float)
            if k.shape != (3, 3) or not np.isfinite(k).all() or np.linalg.det(k) <= 0:
                raise ValueError("Invalid camera intrinsics")
        t = np.asarray(row["T_0to1"], float)
        if t.shape != (4, 4) or not np.isfinite(t).all():
            raise ValueError("Invalid relative camera pose")
        if not np.allclose(t[3], [0, 0, 0, 1]):
            raise ValueError("Relative camera pose must be homogeneous")
        if not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-3):
            raise ValueError("Relative rotation must be orthonormal")
        if np.linalg.det(t[:3, :3]) < 0 or np.linalg.norm(t[:3, 3]) < 1e-12:
            raise ValueError(
                "Relative pose must have a proper rotation and nonzero translation"
            )
        count = counts.get(row["scene"], 0)
        if limit_per_scene is None or count < limit_per_scene:
            selected.append(row)
            counts[row["scene"]] = count + 1
    if not selected:
        raise ValueError("Manifest contains no selected pairs")
    return selected


def validate_splits(splits, available_scenes):
    """Require disjoint training/test scenes; validation is no longer supported."""
    if splits.get("val"):
        raise ValueError("Remove validation scenes; use train and test splits only")
    if set(splits) - {"train", "test", "val"}:
        raise ValueError("Unknown split names")
    for name in ("train", "test"):
        scenes = splits.get(name)
        if not isinstance(scenes, list) or not scenes:
            raise ValueError(f"A nonempty {name} scene list is required")
        if not all(isinstance(scene, str) for scene in scenes):
            raise ValueError("Scene IDs must be strings")
        if len(scenes) != len(set(scenes)):
            raise ValueError(f"Duplicate scenes in {name}")
    if set(splits["train"]) & set(splits["test"]):
        raise ValueError("Training and test scenes must be disjoint")
    if set(splits["train"]) - set(available_scenes):
        raise ValueError("Training scenes are missing from the trace cache")
    # Reserved test scenes need not be collected to train the controller.


def build_models(feature_type, device, max_keypoints, flash=False):
    extractor_cls = {"superpoint": SuperPoint, "aliked": ALIKED}[feature_type]
    extractor = (
        extractor_cls(max_num_keypoints=max_keypoints)
        .to(device)
        .eval()
        .requires_grad_(False)
    )
    matcher = (
        LightGlue(
            features=feature_type,
            flash=flash,
            mp=False,
            depth_confidence=-1,
            width_confidence=-1,
        )
        .to(device)
        .eval()
        .requires_grad_(False)
    )
    return extractor, matcher


@torch.inference_mode()
def extract_pair(row, extractor, device, resize):
    data = {}
    for side in range(2):
        image = load_image(row[f"image{side}"]).to(device)
        if f"size{side}" in row:
            expected = tuple(int(x) for x in row[f"size{side}"])
            if tuple(image.shape[-2:][::-1]) != expected:
                raise ValueError("Image dimensions differ from camera calibration")
        # extract() maps keypoints back to original image pixel coordinates.
        data[f"image{side}"] = extractor.extract(image, resize=resize)
    return data


def cpu_data(data):
    return {
        name: {
            k: v.detach().cpu() for k, v in image.items() if isinstance(v, torch.Tensor)
        }
        for name, image in data.items()
    }


def device_data(data, device):
    return {
        name: {k: v.to(device) for k, v in image.items()}
        for name, image in data.items()
    }


def record_geometry(prediction, data, row, **kwargs):
    from .foresight_geometry import evaluate_geometry

    indices = prediction["matches"][0]
    points = [
        data[f"image{s}"]["keypoints"][0, indices[:, s]].cpu().numpy() for s in range(2)
    ]
    return evaluate_geometry(*points, row["K0"], row["K1"], row["T_0to1"], **kwargs)
