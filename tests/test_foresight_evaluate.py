"""Regression tests for test-only selection and benchmark reporting (not auto-run)."""

import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.foresight_data import digest_file, model_digest
from experiments.foresight_evaluate import (
    METHODS, evaluate_test, original_configuration, pose_auc, select_test_entries,
)
from lightglue.depth_controller import FEATURE_VERSION, DepthController, feature_names
from lightglue.lightglue import LightGlue


def protocol():
    entries = [dict(id=p, partition=p, scene="0022" if p == "test" else "0015",
                    file=f"{p}.pt", image0=f"/images/{p}0.jpg", image1=f"/images/{p}1.jpg")
               for p in ("train", "val", "test")]
    split = dict(format="pair_ids_v1", train=["train"], val=["val"], test=["test"],
                 scene_splits={"train": ["0015"], "test": ["0022"]})
    cfg = {"n_layers": 9, "width_confidence": -1}
    meta = dict(status="complete", split=split, pairs=entries, config=cfg)
    checkpoint = dict(data_split=split, train_scenes=["0015"], val_scenes=["0015"],
                      test_scenes=["0022"], cache_config=cfg)
    return meta, split, checkpoint


def test_selection_rejects_leakage_changed_split_and_pruning():
    meta, split, checkpoint = protocol()
    assert [e["id"] for e in select_test_entries(meta, split, checkpoint)] == ["test"]
    changed = copy.deepcopy(checkpoint)
    changed["val_scenes"].append("0022")
    with pytest.raises(ValueError, match="used for training"):
        select_test_entries(meta, split, changed)
    changed = copy.deepcopy(checkpoint)
    changed["data_split"]["seed"] = 99
    with pytest.raises(ValueError, match="different split"):
        select_test_entries(meta, split, changed)
    changed = copy.deepcopy(meta)
    changed["pairs"][-1]["image0"] = changed["pairs"][0]["image0"]
    with pytest.raises(ValueError, match="leakage"):
        select_test_entries(changed, split, checkpoint)
    meta["config"]["width_confidence"] = 0.99
    with pytest.raises(ValueError, match="width pruning disabled"):
        select_test_entries(meta, split, checkpoint)


def test_auc_counts_failures_and_configuration_restores_after_error():
    assert pose_auc([0.0, float("inf")])["auc@5"] == 0.5
    assert pose_auc([float("inf")])["auc@20"] == 0.0
    assert pose_auc([0.0, 0.0])["auc@10"] == 1.0
    matcher = SimpleNamespace(conf=SimpleNamespace(n_layers=9, depth_confidence=-1, width_confidence=-1))
    with pytest.raises(RuntimeError):
        with original_configuration(matcher, 3, True):
            assert matcher.conf.n_layers == 3
            assert matcher.conf.depth_confidence == 0.95
            raise RuntimeError("simulated failure")
    assert (matcher.conf.n_layers, matcher.conf.depth_confidence, matcher.conf.width_confidence) == (9, -1, -1)


def test_synthetic_test_run_only_opens_test_trace_and_writes_reports(tmp_path, monkeypatch):
    import experiments.foresight_evaluate as evaluation

    torch.manual_seed(0)
    torch.set_num_threads(1)
    matcher = LightGlue(features=None, input_dim=16, descriptor_dim=16, num_heads=2,
                        flash=False, n_layers=9, depth_confidence=-1, width_confidence=-1).eval()
    extractor = torch.nn.Linear(1, 1)
    meta, split, checkpoint = protocol()
    cfg = meta["config"]
    cfg.update(feature_type="superpoint", max_keypoints=8, flash=False, tau=10.0,
               ransac_pixels=1.0, epipolar_threshold=1e-4, seed=0,
               backbone_sha256=model_digest(matcher), extractor_sha256=model_digest(extractor))
    controller = DepthController("cheap")
    with torch.no_grad():
        for parameter in controller.parameters():
            parameter.zero_()
        controller.net[-1].bias.fill_(10.0)
    checkpoint.update(state_dict=controller.state_dict(), feature_version=FEATURE_VERSION,
                      feature_mode="cheap", feature_names=list(feature_names("cheap")),
                      probability_threshold=0.5, improvement_threshold=0.01)
    (tmp_path / "metadata.json").write_text(json.dumps(meta))
    (tmp_path / "splits.json").write_text(json.dumps(split))
    checkpoint["cache_metadata_sha256"] = digest_file(tmp_path / "metadata.json")
    checkpoint_path = tmp_path / "controller.pt"
    torch.save(checkpoint, checkpoint_path)
    entry = meta["pairs"][-1]
    pair = {**entry, "K0": np.eye(3).tolist(), "K1": np.eye(3).tolist(), "T_0to1": np.eye(4).tolist()}
    pair["T_0to1"][0][3] = 1.0
    data = {f"image{s}": dict(keypoints=torch.rand(1, n, 2) * 100,
                              descriptors=torch.randn(1, n, 16), image_size=torch.tensor([[100., 100.]]))
            for s, n in enumerate((8, 7))}
    # Train/val trace files intentionally do not exist.
    torch.save(dict(pair=pair, partition="test", data=data), tmp_path / "test.pt")
    monkeypatch.setattr(evaluation, "build_models", lambda *args: (extractor, matcher))

    def fake_geometry(prediction, *args, **kwargs):
        depth = prediction["stop"]
        error = 10.0 / max(depth, 1)
        return dict(rotation_error=error, translation_error=error, pose_error=error,
                    quality=float(np.exp(-error / 10)), pose_success=True,
                    num_matches=0, num_correct=0, precision=0.0)

    monkeypatch.setattr(evaluation, "record_geometry", fake_geometry)
    output = tmp_path / "reports"
    report = evaluate_test(tmp_path, checkpoint_path, output, repeats=1, warmup=0)
    assert report["status"] == "complete"
    assert set(report["methods"]) == {*METHODS, "oracle_best"}
    assert report["methods"]["mlp"]["depth"] == 9
    assert report["methods"]["fixed_3"]["depth"] == 3
    assert report["methods"]["oracle_best"]["matcher_ms"] is None
    assert all(r["scene"] == "0022" for r in json.loads((output / "pairs.json").read_text()))
    for name in ("summary.json", "pairs.json", "REPORT.md", "tradeoffs.png", "tradeoffs.pdf"):
        assert (output / name).is_file()
    assert matcher.conf.n_layers == 9
