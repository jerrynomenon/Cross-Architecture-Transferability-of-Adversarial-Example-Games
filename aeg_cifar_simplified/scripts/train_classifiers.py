from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from _paths import CORE_SCRIPTS, ROOT


def main():
    parser = argparse.ArgumentParser(description="Notebook-equivalent clean classifier training wrapper.")
    parser.add_argument("--config", default=str(ROOT / "configs" / "cifar10.json"))
    parser.add_argument("--kind", choices=["surrogate", "target"], required=True)
    parser.add_argument("--family", choices=["resnet", "vit", "mixer", "effnet"], default=None)
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--time-limit-hours", type=float, default=24.0)
    parser.add_argument("--wandb", action="store_true")
    args, rest = parser.parse_known_args()

    cmd = [
        sys.executable,
        str(CORE_SCRIPTS / "train_classifiers.py"),
        "--config", args.config,
        "--kind", args.kind,
        "--time-limit-hours", str(args.time_limit_hours),
        "--set", "num_workers=8",
    ]
    if args.family:
        cmd += ["--family", args.family]
    if args.models:
        cmd += ["--models", *args.models]
    if args.wandb:
        cmd += ["--set", "use_wandb=true"]
    cmd += rest
    raise SystemExit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
