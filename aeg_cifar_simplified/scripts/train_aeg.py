from __future__ import annotations

import argparse
import subprocess
import sys

from _paths import CORE_SCRIPTS, ROOT


NOTEBOOK_HYPOTHESES = ["H_resnet", "H_vit", "H_mixer", "H_mixed_full"]


def main():
    parser = argparse.ArgumentParser(description="Notebook-equivalent AEG training wrapper.")
    parser.add_argument("--config", default=str(ROOT / "configs" / "cifar10.json"))
    parser.add_argument("--hypothesis", choices=NOTEBOOK_HYPOTHESES, required=True)
    parser.add_argument("--time-limit-hours", type=float, default=24.0)
    parser.add_argument("--wandb", action="store_true")
    args, rest = parser.parse_known_args()

    cmd = [
        sys.executable,
        str(CORE_SCRIPTS / "train_aeg.py"),
        "--config", args.config,
        "--hypothesis", args.hypothesis,
        "--time-limit-hours", str(args.time_limit_hours),
        "--set", "representation_lambda=0.0",
        "--set", "num_workers=8",
    ]
    if args.wandb:
        cmd += ["--set", "use_wandb=true"]
    cmd += rest
    raise SystemExit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
