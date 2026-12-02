import copy

import numpy as np
import pytest
import torch

from experiments.foresight_data import validate_splits
from experiments.foresight_geometry import evaluate_geometry, pose_errors
from experiments.foresight_train import classification_metrics
from lightglue.depth_controller import (
    DepthController,
    coverage,
    extract_features,
    improvement_targets,
    should_continue,
)
from lightglue.foresight import ForesightLightGlue
from lightglue.lightglue import LightGlue


@pytest.fixture
def model():
    torch.manual_seed(4)
    torch.set_num_threads(1)
    return LightGlue(
        features=None,
        input_dim=16,
        descriptor_dim=16,
        num_heads=2,
        flash=False,
        n_layers=9,
        depth_confidence=-1,
        width_confidence=-1,
    ).eval()


@pytest.fixture
def data():
    torch.manual_seed(2)
    return {
        f"image{s}": {
            "keypoints": torch.rand(1, n, 2) * 100,
            "descriptors": torch.randn(1, n, 16),
            "image_size": torch.tensor([[100.0, 100.0]]),
        }
        for s, n in enumerate((8, 7))
    }


def test_feature_statistics_and_normalization():
    c = (torch.tensor([[0.2, 0.8]]), torch.tensor([[0.6]]))
    x, mean = extract_features(3, 9, c, (2, 1), 0.5, mode="confidence")
    assert x.shape == (7,)
    assert mean.item() == pytest.approx(1.6 / 3)
    assert x[5].item() == pytest.approx(2 / 3)
    assert x[6] == 0
    single, _ = extract_features(
        1, 9, (torch.ones(1, 1), torch.empty(1, 0)), (1, 0), 0.5, mode="confidence"
    )
    assert torch.isfinite(single).all() and single[4] == 0
    controller = DepthController("confidence")
    controller.fit_normalization(torch.stack([x, x]))
    assert torch.isfinite(controller(x)).all()
    assert (
        coverage(
            torch.tensor([[1.0, 1.0], [2.0, 2.0], [99.0, 99.0]]),
            torch.tensor([100.0, 100.0]),
        ).item()
        == 2 / 16
    )


def test_future_targets_include_late_recovery_not_just_next_layer():
    y, gains = improvement_targets([0.8, 0.2, 0.9, 0.89], 0.05)
    assert y.tolist() == [1, 1, 0]
    assert gains[0] == pytest.approx(0.1)
    assert improvement_targets([0, 0, 0])[0].tolist() == [0, 0]
    assert improvement_targets([0, 0.5], threshold=0.5)[0].item() == 0
    assert improvement_targets([0, 0.1], cost_weight=0.2)[0].item() == 0
    with pytest.raises(ValueError):
        improvement_targets([0, float("nan")])


def test_stopping_constraints():
    assert should_continue(0.0, 1, 3, 9, 0.5)
    assert not should_continue(1.0, 9, 3, 9, 0.5)
    assert not should_continue(0.5, 3, 3, 9, 0.5)
    assert should_continue(0.51, 3, 3, 9, 0.5)


def test_original_equivalence_and_frozen_weights(model, data):
    before = copy.deepcopy(model.state_dict())
    untouched = copy.deepcopy(data)
    runner = ForesightLightGlue(model)
    trace = runner(data, collect=True)["trace"]
    assert len(trace) == 9
    assert all(x["features"].shape == (15,) for x in trace[:-1])
    for depth in (1, 3, 5, 7, 9):
        model.conf.n_layers = depth
        with torch.no_grad():
            original = model(data)
        observed = trace[depth - 1]["prediction"]
        assert torch.equal(original["matches0"], observed["matches0"])
        torch.testing.assert_close(
            original["matching_scores0"], observed["matching_scores0"]
        )
    model.conf.n_layers = 9
    assert all(not p.requires_grad for p in model.parameters())
    for k, value in before.items():
        assert torch.equal(value, model.state_dict()[k])
    for name in data:
        for k in data[name]:
            assert torch.equal(data[name][k], untouched[name][k])


def test_learned_stops_and_no_correspondence_head_overhead_in_cheap_mode(model, data):
    controller = DepthController("confidence")
    for parameter in controller.parameters():
        parameter.data.zero_()
    controller.net[-1].bias.data.fill_(-100)
    called = []
    hooks = [
        head.register_forward_hook(lambda *args: called.append(1))
        for head in model.log_assignment
    ]
    runner = ForesightLightGlue(model, controller, minimum_layers=3)
    assert runner(data)["stop"] == 3
    assert len(called) == 1  # Only the final assignment, not one at every layer.
    for hook in hooks:
        hook.remove()
    controller.net[-1].bias.data.fill_(100)
    assert runner(data)["stop"] == 9
    with pytest.raises(ValueError):
        runner.train()
    empty = copy.deepcopy(data)
    empty["image0"]["keypoints"] = empty["image0"]["keypoints"][:, :0]
    empty["image0"]["descriptors"] = empty["image0"]["descriptors"][:, :0]
    assert runner(empty)["stop"] == 0


def test_pruned_indices_are_original_and_no_input_changes(model, data):
    # Force pruning, rather than merely enabling it with uncertain random tokens.
    with torch.no_grad():
        for head in model.token_confidence:
            head.token[0].weight.zero_()
            head.token[0].bias.fill_(100)
        for head in model.log_assignment:
            head.matchability.weight.zero_()
            head.matchability.bias.fill_(-100)
    runner = ForesightLightGlue(model, width_confidence=0.01)
    trace = runner(data, collect=True)["trace"]
    assert trace[1]["features"][1].item() == pytest.approx(1 / 2048)
    for obs in trace:
        m = obs["prediction"]["matches"][0]
        assert obs["prediction"]["matches0"].shape == (1, 8)
        if len(m):
            assert m[:, 0].max() < 8 and m[:, 1].max() < 7
        if obs["features"] is not None:
            assert torch.isfinite(obs["features"]).all()


def test_splits_reject_leakage():
    validate_splits({"train": ["a"], "test": ["b"]}, ["a"])
    with pytest.raises(ValueError):
        validate_splits({"train": ["a"], "test": ["a"]}, ["a"])
    with pytest.raises(ValueError):
        validate_splits({"train": ["a"], "val": ["b"], "test": ["c"]}, ["a"])
    with pytest.raises(ValueError):
        validate_splits({"train": ["missing"], "test": ["b"]}, ["a"])


def test_geometry_failures_and_perfect_projected_points():
    transform = np.eye(4)
    transform[0, 3] = 1
    k = np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]])
    failure = evaluate_geometry(np.empty((0, 2)), np.empty((0, 2)), k, k, transform)
    assert failure["quality"] == 0 and np.isinf(failure["pose_error"])
    points = np.random.default_rng(0).uniform([-2, -1, 4], [2, 1, 10], (100, 3))

    def project(p):
        pix = p @ k.T
        return pix[:, :2] / pix[:, 2:]

    result = evaluate_geometry(
        project(points), project(points + [1, 0, 0]), k, k, transform
    )
    assert result["pose_success"] and result["quality"] > 0.99
    assert result["precision"] == 1.0
    assert pose_errors(np.eye(3), np.array([-1, 0, 0]), transform) == (0.0, 0.0)


def test_classification_metrics_ties_and_one_class():
    result = classification_metrics([0, 1, 1, 0], [0.1, 0.2, 0.8, 0.9])
    assert result["roc_auc"] == 0.5 and result["fn"] == 1
    assert classification_metrics([0, 1], [0.5, 0.5])["roc_auc"] == 0.5
    assert classification_metrics([0, 0], [0.1, 0.2])["roc_auc"] is None


def test_training_uses_only_training_scene_normalization(tmp_path):
    import json

    from experiments.foresight_train import train_controller
    from lightglue.depth_controller import FEATURE_NAMES, FEATURE_VERSION

    cache = tmp_path / "cache"
    cache.mkdir()
    entries = []
    for scene, shift in (("train_scene", 0.0), ("test_scene", 100.0)):
        features = torch.arange(8 * 15).reshape(8, 15).float() / 100 + shift
        item = {
            "features": features,
            "qualities": torch.tensor([0.1, 0.6, 0.2, 0.8, 0.3, 0.9, 0.9, 0.9, 0.9]),
            "confidence_qualities": torch.linspace(0, 1, 9),
            "empty": False,
        }
        torch.save(item, cache / f"{scene}.pt")
        entries.append({"scene": scene, "file": f"{scene}.pt", "id": scene})
    (cache / "metadata.json").write_text(
        json.dumps({"config": {}, "pairs": entries, "status": "complete"})
    )
    splits = tmp_path / "splits.json"
    splits.write_text(json.dumps({"train": ["train_scene"], "test": ["test_scene"]}))
    # Training must succeed without opening any test-scene trace.
    (cache / "test_scene.pt").unlink()
    result = train_controller(
        cache,
        splits,
        tmp_path / "trained",
        epochs=3,
        feature_mode="confidence",
    )
    controller, checkpoint = DepthController.from_checkpoint(
        tmp_path / "trained" / "controller.pt"
    )
    expected = torch.arange(8 * 15).reshape(8, 15).float()[:, :7].mean(0) / 100
    torch.testing.assert_close(controller.feature_mean, expected)
    assert checkpoint["feature_version"] == FEATURE_VERSION
    assert checkpoint["feature_names"] == list(FEATURE_NAMES[:7])
    assert result["train_rows"] == 8
    assert result["validation_metrics"] is None
    assert result["saved_epoch"] == checkpoint["saved_epoch"] == 3
    assert checkpoint["test_scenes"] == ["test_scene"]
    assert torch.isfinite(controller(torch.ones(7))).all()


def test_correspondence_stability_uses_original_indices():
    from lightglue.depth_controller import extract_features

    c = (torch.ones(1, 3), torch.ones(1, 3))
    prediction = {
        "matches": [torch.tensor([[0, 0], [2, 2]])],
        "scores": [torch.tensor([0.9, 0.8])],
        "matches0": torch.tensor([[0, -1, 2]]),
        "active_matches0": torch.tensor([[0, -1, 2]]),
    }
    data = {
        f"image{s}": {
            "keypoints": torch.tensor([[[1.0, 1.0], [50.0, 50.0], [99.0, 99.0]]]),
            "image_size": torch.tensor([[100.0, 100.0]]),
        }
        for s in range(2)
    }
    assignment = torch.log(
        torch.tensor(
            [
                [
                    [0.9, 0.1, 0.01, 0.01],
                    [0.1, 0.1, 0.1, 0.1],
                    [0.01, 0.1, 0.8, 0.01],
                    [0.1, 0.1, 0.1, 0.1],
                ]
            ]
        )
    )
    x, _ = extract_features(
        2,
        9,
        c,
        (3, 3),
        0.8,
        matchability=c,
        prediction=prediction,
        assignment=assignment,
        previous_matches=torch.tensor([[0, 1, -1]]),
        data=data,
        mode="correspondence",
    )
    assert x[12].item() == pytest.approx(1 / 3)
    assert x[11].item() == pytest.approx(0.75)


def test_all_feature_modes_stop_without_nonfinite_outputs(model, data):
    for mode in ("confidence", "cheap", "correspondence"):
        controller = DepthController(mode)
        for parameter in controller.parameters():
            parameter.data.zero_()
        controller.net[-1].bias.data.fill_(-100)
        output = ForesightLightGlue(model, controller, minimum_layers=2)(
            data, profile=True
        )
        assert output["stop"] == 2
        assert set(output["profile"]) >= {"feature_ms", "mlp_ms", "transformer_ms"}
        assert torch.isfinite(output["matching_scores0"]).all()


def test_normal_inference_works_with_original_batch_removal(model, data):
    from lightglue.utils import rbd

    controller = DepthController("cheap")
    result = ForesightLightGlue(model, controller)(data)
    assert "trace" not in result and "profile" not in result
    result = rbd(result)
    assert result["matches0"].shape == (8,)
    assert result["matches"].shape[-1] == 2


def test_scale_orientation_encoding_and_input_projection():
    torch.manual_seed(3)
    model = LightGlue(
        features=None,
        input_dim=8,
        descriptor_dim=16,
        num_heads=2,
        add_scale_ori=True,
        flash=False,
        n_layers=9,
        depth_confidence=-1,
        width_confidence=-1,
    ).eval()
    data = {
        f"image{s}": {
            "keypoints": torch.rand(1, 6, 2) * 100,
            "descriptors": torch.randn(1, 6, 8),
            "image_size": torch.tensor([[100.0, 100.0]]),
            "scales": torch.ones(1, 6),
            "oris": torch.zeros(1, 6),
        }
        for s in range(2)
    }
    observed = ForesightLightGlue(model)(data, collect=True)
    with torch.no_grad():
        expected = model(data)
    torch.testing.assert_close(
        observed["matching_scores0"], expected["matching_scores0"]
    )



def test_image_split_is_reproducible_disjoint_and_keeps_test_scene():
    from experiments.foresight_splits import split_collection, validate_trace_split

    rows = [dict(id=f"p{i}_{j}", scene="0015", image0=f"/images/a{i}.jpg",
                 image1=f"/images/a{j}.jpg") for i in range(10) for j in range(i + 1, 10)]
    rows.append(dict(id="test_pair", scene="0022", image0="/images/test0.jpg",
                     image1="/images/test1.jpg"))
    scenes = {"train": ["0015"], "test": ["0022"]}
    groups, spec = split_collection(rows, scenes, 0.2, 0)
    _, reordered = split_collection(list(reversed(rows)), scenes, 0.2, 0)
    assert {p: set(spec[p]) for p in groups} == {p: set(reordered[p]) for p in groups}
    assert len(groups["train"]) == 28
    assert len(groups["val"]) == 1
    assert len(spec["dropped_pair_ids"]) == 16
    assert spec["test"] == ["test_pair"]
    metadata = {"pairs": [{**r, "partition": p} for p, group in groups.items() for r in group]}
    validate_trace_split(spec, metadata)
    leaked = copy.deepcopy(metadata)
    train_image = next(e["image0"] for e in leaked["pairs"] if e["partition"] == "train")
    next(e for e in leaked["pairs"] if e["partition"] == "val")["image0"] = train_image
    with pytest.raises(ValueError, match="leakage"):
        validate_trace_split(spec, leaked)
    with pytest.raises(ValueError):
        split_collection(rows, scenes, 0.0)


def test_batched_collection_matches_single_pair(model, data):
    runner = ForesightLightGlue(model)
    different = copy.deepcopy(data)
    different["image0"]["descriptors"] = different["image0"]["descriptors"] + 0.1
    shorter = copy.deepcopy(data)
    for name, value in list(shorter["image0"].items()):
        if name != "image_size":
            shorter["image0"][name] = value[:, :3]
    empty = copy.deepcopy(data)
    for name, value in list(empty["image0"].items()):
        if name != "image_size":
            empty["image0"][name] = value[:, :0]
    pairs = [data, different, shorter, empty]
    expected = [runner(pair, collect=True)["trace"] for pair in pairs]
    actual = runner.collect_batch(pairs)
    for single, batched in zip(expected, actual):
        assert len(single) == len(batched)
        for a, b in zip(single, batched):
            if a["features"] is not None:
                torch.testing.assert_close(a["features"], b["features"], rtol=1e-4, atol=1e-5)
            torch.testing.assert_close(a["prediction"]["matches0"], b["prediction"]["matches0"])
            torch.testing.assert_close(a["prediction"]["matching_scores0"],
                                       b["prediction"]["matching_scores0"], rtol=1e-4, atol=1e-5)


def test_partitioned_training_never_reads_test_and_excludes_epoch_one(tmp_path):
    import json

    from experiments.foresight_train import train_controller

    entries = []
    for partition, shift in (("train", 0.0), ("val", 20.0), ("test", 100.0)):
        entry = dict(id=partition, scene="0022" if partition == "test" else "0015",
                     partition=partition, file=f"{partition}.pt",
                     image0=f"/{partition}0.jpg", image1=f"/{partition}1.jpg")
        entries.append(entry)
        if partition != "test":
            torch.save(dict(
                features=torch.arange(120).reshape(8, 15).float() / 100 + shift,
                qualities=torch.linspace(0, 1, 9), empty=False,
            ), tmp_path / entry["file"])
    spec = dict(format="pair_ids_v1", scene_splits={"train": ["0015"], "test": ["0022"]},
                train=["train"], val=["val"], test=["test"])
    (tmp_path / "metadata.json").write_text(json.dumps(
        dict(status="complete", config={}, pairs=entries, split=spec)
    ))
    (tmp_path / "splits.json").write_text(json.dumps(spec))
    report = train_controller(tmp_path, None, tmp_path / "controller", epochs=3)
    controller, checkpoint = DepthController.from_checkpoint(tmp_path / "controller/controller.pt")
    assert report["saved_epoch"] in (2, 3)
    assert report["validation_rows"] == 8
    assert report["validation_metrics"] is not None
    assert checkpoint["checkpoint_selection"] == "validation_bce_after_epoch_1"
    expected = (torch.arange(120).reshape(8, 15).float() / 100)[:, :9].mean(0)
    torch.testing.assert_close(controller.feature_mean, expected)
