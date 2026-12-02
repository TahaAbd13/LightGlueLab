"""CLI: python -m experiments.foresight {prepare,collect,train,test}."""

import argparse
import json

import numpy as np
import torch

from .foresight_collect import collect
from .foresight_data import prepare_megadepth
from .foresight_evaluate import evaluate_test
from .foresight_train import train_controller


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser(
        "prepare", help="Convert MegaDepth-1500 pairs/views to JSONL"
    )
    prepare.add_argument("--root", required=True)
    prepare.add_argument(
        "--output", required=True, help="Manifest path, e.g. results/foresight/pairs.jsonl"
    )
    collector = commands.add_parser(
        "collect", help="Cache all nine pretrained layer outcomes"
    )
    collector.add_argument(
        "--manifest", required=True, help="Pair manifest, e.g. results/foresight/pairs.jsonl"
    )
    collector.add_argument(
        "--output", required=True, help="Trace directory, e.g. results/foresight/traces"
    )
    collector.add_argument(
        "--feature-type", choices=["superpoint", "aliked"], default="superpoint"
    )
    collector.add_argument("--max-keypoints", type=int, default=512)
    collector.add_argument("--resize", type=int, default=640)
    collector.add_argument("--tau", type=float, default=10.0)
    collector.add_argument("--ransac-pixels", type=float, default=1.0)
    collector.add_argument("--epipolar-threshold", type=float, default=1e-4)
    collector.add_argument("--limit-per-scene", type=int)
    collector.add_argument("--flash", action="store_true")
    collector.add_argument("--width-confidence", type=float, default=-1)
    collector.add_argument("--splits", help="Scene split JSON; default: train 0015, test 0022")
    collector.add_argument("--validation-fraction", type=float, default=0.2)
    collector.add_argument("--split-seed", type=int, default=0)
    collector.add_argument("--batch-size", type=int, default=4)
    collector.add_argument("--io-workers", type=int, default=2)
    collector.add_argument("--geometry-workers", type=int, default=2)
    collector.add_argument("--feature-cache-size", type=int, default=128)

    trainer = commands.add_parser(
        "train", help="Fit only the MLP using training scenes; reserve test scenes"
    )
    trainer.add_argument(
        "--feature-mode",
        choices=["confidence", "cheap", "correspondence"],
        default="cheap",
    )
    trainer.add_argument(
        "--target", choices=["geometry", "confidence"], default="geometry"
    )
    trainer.add_argument("--improvement-threshold", type=float, default=0.01)
    trainer.add_argument("--cost-weight", type=float, default=0.0)
    trainer.add_argument("--batch-size", type=int, default=256)
    trainer.add_argument("--learning-rate", type=float, default=1e-3)
    trainer.add_argument("--weight-decay", type=float, default=1e-4)
    trainer.add_argument("--positive-weight", type=float, default=1.0)
    trainer.add_argument(
        "--verbose", action="store_true", help="Print per-epoch training progress"
    )
    trainer.add_argument(
        "--cache", required=True, help="Trace directory, e.g. results/foresight/traces"
    )
    trainer.add_argument(
        "--splits", help="Optional split override; defaults to CACHE/splits.json"
    )
    trainer.add_argument(
        "--output", required=True, help="Checkpoint directory, e.g. results/foresight/controller"
    )
    trainer.add_argument("--probability-threshold", type=float, default=0.5)
    trainer.add_argument("--epochs", type=int, default=100)
    trainer.add_argument("--patience", type=int, default=10,
                         help="Validation patience; 0 disables early stopping")
    tester = commands.add_parser(
        "test", help="Compare the trained controller and baselines on reserved test pairs"
    )
    tester.add_argument("--cache", required=True, help="Partitioned trace cache root")
    tester.add_argument("--checkpoint", required=True, help="Trained controller.pt")
    tester.add_argument("--output", required=True, help="Report directory, e.g. results/foresight/test")
    tester.add_argument("--scene", default="0022")
    tester.add_argument("--repeats", type=int, default=3)
    tester.add_argument("--warmup", type=int, default=1)
    tester.add_argument("--minimum-layers", type=int, default=1)
    for p in (collector, trainer, tester):
        p.add_argument(
            "--device", choices=["auto", "cpu", "cuda", "mps"], default="auto"
        )
        p.add_argument("--threads", type=int, default=4)
        p.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.command == "prepare":
        rows = prepare_megadepth(args.root, args.output)
        print(
            f"Wrote {len(rows)} pairs from scenes {sorted({x['scene'] for x in rows})}"
        )
        return
    if args.threads < 1:
        parser.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    options = vars(args).copy()
    for key in ("command", "threads"):
        options.pop(key)
    if args.command == "collect":
        if (
            args.max_keypoints < 1
            or args.resize < 32
            or (args.limit_per_scene is not None and args.limit_per_scene < 1)
        ):
            parser.error("Use positive keypoint/pair counts and resize >= 32")
        collect(**options)
    elif args.command == "train":
        options["split_path"] = options.pop("splits")
        report = train_controller(**options)
        print(json.dumps({
            "training_metrics": report["training_metrics"],
            "validation_metrics": report["validation_metrics"],
        }, indent=2))
    elif args.command == "test":
        options["checkpoint_path"] = options.pop("checkpoint")
        report = evaluate_test(**options)
        print(json.dumps(report["methods"], indent=2, default=str))


if __name__ == "__main__":
    main()
