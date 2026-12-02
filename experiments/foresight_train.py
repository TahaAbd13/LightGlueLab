"""Train only the small controller from cached layer trajectories."""

import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from lightglue.depth_controller import (
    FEATURE_DIMS,
    FEATURE_VERSION,
    DepthController,
    feature_names,
    improvement_targets,
)

from .foresight_data import digest_file, validate_splits, write_json
from .foresight_splits import validate_trace_split


def classification_metrics(labels, probabilities, threshold=0.5):
    y = np.asarray(labels, dtype=bool).reshape(-1)
    p = np.asarray(probabilities, dtype=float).reshape(-1)
    if not len(y) or y.shape != p.shape or not np.isfinite(p).all():
        raise ValueError("Invalid classification arrays")
    prediction = p > threshold
    tp = int((prediction & y).sum())
    fp = int((prediction & ~y).sum())
    fn = int((~prediction & y).sum())
    tn = int((~prediction & ~y).sum())
    precision, recall = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    # Mann-Whitney AUC, with average ranks for ties and no sklearn dependency.
    auc = None
    positives, negatives = int(y.sum()), int((~y).sum())
    if positives and negatives:
        order = np.argsort(p, kind="stable")
        ranks = np.empty(len(p), float)
        begin = 0
        while begin < len(p):
            end = begin + 1
            while end < len(p) and p[order[end]] == p[order[begin]]:
                end += 1
            ranks[order[begin:end]] = (begin + 1 + end) / 2
            begin = end
        auc = float(
            (ranks[y].sum() - positives * (positives + 1) / 2) / (positives * negatives)
        )
    return dict(
        accuracy=(tp + tn) / len(y),
        precision=precision,
        recall=recall,
        f1=2 * precision * recall / max(precision + recall, 1e-12),
        roc_auc=auc,
        false_negative_rate=fn / max(positives, 1),
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        positive_count=positives,
        negative_count=negatives,
    )


def load_rows(cache, scenes, feature_mode, target, improvement_threshold, cost_weight,
              pair_ids=None):
    cache = Path(cache)
    meta = json.loads((cache / "metadata.json").read_text())
    xs, ys = [], []
    for entry in meta["pairs"]:
        if entry["scene"] not in scenes or (pair_ids is not None and entry["id"] not in pair_ids):
            continue
        item = torch.load(cache / entry["file"], weights_only=True, map_location="cpu")
        if item["empty"]:
            continue  # Inference returns immediately without a controller decision.
        q = item["qualities"] if target == "geometry" else item["confidence_qualities"]
        labels, _ = improvement_targets(q, improvement_threshold, cost_weight)
        xs.append(item["features"][:, : FEATURE_DIMS[feature_mode]])
        ys.append(labels)
    if not xs:
        raise ValueError("No usable cached pairs in requested scenes")
    x, y = torch.cat(xs).float(), torch.cat(ys).float()
    if not torch.isfinite(x).all():
        raise ValueError("Nonfinite controller features")
    return x, y


@torch.inference_mode()
def classification_pass(controller, x, y, batch_size, device, threshold):
    controller.eval()
    probabilities, total_loss = [], 0.0
    for start in range(0, len(y), batch_size):
        labels = y[start:start + batch_size].to(device)
        logits = controller(x[start:start + batch_size].to(device))
        total_loss += float(nn.functional.binary_cross_entropy_with_logits(
            logits, labels, reduction="sum"
        ))
        probabilities.append(logits.sigmoid().cpu())
    metrics = classification_metrics(y.numpy(), torch.cat(probabilities).numpy(), threshold)
    return total_loss / len(y), metrics


def train_controller(
    cache,
    split_path,
    output,
    feature_mode="cheap",
    target="geometry",
    improvement_threshold=0.01,
    probability_threshold=0.5,
    cost_weight=0.0,
    epochs=100,
    batch_size=256,
    learning_rate=1e-3,
    weight_decay=1e-4,
    positive_weight=1.0,
    seed=0,
    device="cpu",
    verbose=False,
    patience=10,
):
    if epochs < 2:
        raise ValueError("Use at least 2 epochs; epoch 1 cannot be the saved checkpoint")
    if batch_size < 1 or learning_rate <= 0 or positive_weight <= 0 or patience < 0:
        raise ValueError("Invalid training hyperparameters")
    if not 0 <= probability_threshold <= 1:
        raise ValueError("Probability threshold must be in [0,1]")
    cache, output = Path(cache), Path(output)
    meta = json.loads((cache / "metadata.json").read_text())
    if meta.get("status") != "complete":
        raise ValueError("Complete trace collection before training")
    if target not in ("geometry", "confidence"):
        raise ValueError("Unknown supervision target")
    split_file = Path(split_path) if split_path is not None else cache / "splits.json"
    splits = json.loads(split_file.read_text())
    generated = meta.get("split")
    if generated is not None:
        if splits.get("format") == "pair_ids_v1":
            if splits != generated:
                raise ValueError("Pair split differs from the collection metadata")
        else:
            validate_splits(splits, {p["scene"] for p in meta["pairs"]})
            for name in ("train", "test"):
                if set(splits[name]) != set(generated["scene_splits"][name]):
                    raise ValueError("Scene split differs from the collected partitions")
        splits = generated
        validate_trace_split(splits, meta)
        scene_splits = splits["scene_splits"]
        train_ids, val_ids = set(splits["train"]), set(splits["val"])
    else:
        if splits.get("format") == "pair_ids_v1":
            raise ValueError("Recollect this cache to generate partition metadata")
        validate_splits(splits, {p["scene"] for p in meta["pairs"]})
        scene_splits, train_ids, val_ids = splits, None, None
    torch.manual_seed(seed)
    np.random.seed(seed)
    train_x, train_y = load_rows(
        cache, scene_splits["train"], feature_mode, target,
        improvement_threshold, cost_weight, train_ids,
    )
    val_x = val_y = None
    if val_ids is not None:
        val_x, val_y = load_rows(
            cache, scene_splits["train"], feature_mode, target,
            improvement_threshold, cost_weight, val_ids,
        )
    controller = DepthController(feature_mode).to(device)
    controller.fit_normalization(train_x.to(device))
    # The training optimizer never receives a LightGlue parameter.
    optimizer = torch.optim.AdamW(
        controller.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(positive_weight, device=device)
    )
    loader = DataLoader(
        TensorDataset(train_x, train_y),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    history = []
    best_loss, best_state, best_epoch, stale = float("inf"), None, None, 0
    if verbose:
        print(
            f"Training on {device}: {len(train_y)} training decisions; "
            f"features={feature_mode}, target={target}; "
            f"validation decisions={len(val_y) if val_y is not None else 0}; "
            f"test scenes {scene_splits['test']} are not used",
            flush=True,
        )
    for epoch in range(epochs):
        controller.train()
        summed = 0.0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(controller(x), y)
            loss.backward()
            optimizer.step()
            summed += float(loss.detach()) * len(y)
        _, metrics = classification_pass(
            controller, train_x, train_y, batch_size, device, probability_threshold
        )
        epoch_record = dict(epoch=epoch + 1, train_loss=summed / len(train_y), **metrics)
        if val_y is not None:
            val_loss, val_metrics = classification_pass(
                controller, val_x, val_y, batch_size, device, probability_threshold
            )
            epoch_record.update(validation_loss=val_loss, validation_metrics=val_metrics)
            # Epoch 1 is reported, but never selected or counted against patience.
            if epoch > 0:
                if val_loss < best_loss - 1e-6:
                    best_loss, best_state, best_epoch, stale = (
                        val_loss, copy.deepcopy(controller.state_dict()), epoch + 1, 0
                    )
                else:
                    stale += 1
        history.append(epoch_record)
        if verbose:
            auc = metrics["roc_auc"]
            auc_text = "n/a" if auc is None else f"{auc:.4f}"
            print(
                f"Epoch {epoch + 1}/{epochs} | "
                f"train_loss={summed / len(train_y):.6f} | "
                f"train_accuracy={metrics['accuracy']:.4f} | "
                f"train_precision={metrics['precision']:.4f} | "
                f"train_recall={metrics['recall']:.4f} | "
                f"train_F1={metrics['f1']:.4f} | train_AUC={auc_text} | "
                f"train_FNR={metrics['false_negative_rate']:.4f}",
                flush=True,
            )
            if val_y is not None:
                print(
                    f"  val_loss={val_loss:.6f} | val_accuracy={val_metrics['accuracy']:.4f} | "
                    f"val_F1={val_metrics['f1']:.4f} | "
                    f"val_FNR={val_metrics['false_negative_rate']:.4f} | "
                    f"best_epoch={best_epoch} | patience={stale}/{patience}", flush=True,
                )
        if val_y is not None and patience and stale >= patience:
            if verbose:
                print(f"Early stopping at epoch {epoch + 1}", flush=True)
            break
    saved_epoch = epoch + 1
    selection = "final_epoch"
    validation_metrics = None
    if val_y is not None:
        if best_state is None:
            raise ValueError("No finite eligible validation checkpoint was produced")
        controller.load_state_dict(best_state)
        saved_epoch, selection = best_epoch, "validation_bce_after_epoch_1"
        _, validation_metrics = classification_pass(
            controller, val_x, val_y, batch_size, device, probability_threshold
        )
    _, metrics = classification_pass(
        controller, train_x, train_y, batch_size, device, probability_threshold
    )
    checkpoint = dict(
        state_dict={k: v.cpu() for k, v in controller.state_dict().items()},
        feature_version=FEATURE_VERSION,
        feature_mode=feature_mode,
        feature_names=list(feature_names(feature_mode)),
        target=target,
        improvement_threshold=improvement_threshold,
        probability_threshold=probability_threshold,
        cost_weight=cost_weight,
        train_scenes=scene_splits["train"],
        test_scenes=scene_splits["test"],
        val_scenes=scene_splits["train"] if val_y is not None else [],
        data_split=splits,
        cache_config=meta["config"],
        cache_metadata_sha256=digest_file(cache / "metadata.json"),
        seed=seed,
        saved_epoch=saved_epoch,
        checkpoint_selection=selection,
    )
    # Reuse the directory and replace only this run's checkpoint and report.
    output.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, output / "controller.pt")
    report = dict(
        feature_mode=feature_mode,
        target=target,
        improvement_threshold=improvement_threshold,
        cost_weight=cost_weight,
        probability_threshold=probability_threshold,
        train_scenes=scene_splits["train"],
        test_scenes=scene_splits["test"],
        val_scenes=scene_splits["train"] if val_y is not None else [],
        data_split=splits,
        train_rows=len(train_y),
        train_positive_fraction=float(train_y.mean()),
        training_metrics=metrics,
        validation_metrics=validation_metrics,
        validation_rows=len(val_y) if val_y is not None else 0,
        patience=patience,
        saved_epoch=saved_epoch,
        checkpoint_selection=selection,
        history=history,
        optimizer=dict(
            name="AdamW",
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            positive_weight=positive_weight,
        ),
        warning=(
            "Training/validation metrics are not test results; test traces were not read."
        ),
    )
    if len(torch.unique(train_y)) < 2:
        report[
            "class_warning"
        ] = "Training has only one label class; classification evidence is limited."
    write_json(output / "training.json", report)
    if verbose:
        print(
            f"Saved {selection} checkpoint (epoch {saved_epoch}) to {output / 'controller.pt'}",
            flush=True,
        )
    return report
