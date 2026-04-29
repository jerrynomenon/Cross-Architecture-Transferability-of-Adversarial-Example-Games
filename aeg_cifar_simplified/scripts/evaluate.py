from __future__ import annotations

import argparse
import subprocess
import sys

from _paths import CORE_SCRIPTS, ROOT


CORE = ["H_resnet", "H_vit", "H_mixer", "H_mixed_full"]


def main():
    parser = argparse.ArgumentParser(description="Notebook-equivalent evaluation wrapper.")
    parser.add_argument("--config", default=str(ROOT / "configs" / "cifar10.json"))
    parser.add_argument("--targets-kind", choices=["target", "robust_target"], default="target")
    parser.add_argument("--allow-missing", action="store_true")
    parser.add_argument("--wandb", action="store_true")
    args, rest = parser.parse_known_args()

    cmd = [
        sys.executable,
        str(CORE_SCRIPTS / "evaluate_matrix.py"),
        "--config", args.config,
        "--targets-kind", args.targets_kind,
        "--generators", *CORE,
    ]
    if args.allow_missing:
        cmd.append("--allow-missing")
    if args.wandb:
        cmd += ["--set", "use_wandb=true"]
    cmd += rest
    raise SystemExit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
