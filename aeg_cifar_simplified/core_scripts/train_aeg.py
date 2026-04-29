from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aegexp.checkpoint import (
    load_classifier,
    load_generator_final,
    maybe_remove_aeg_latest,
    save_generator_final,
)
from aegexp.config import add_common_args, config_from_args
from aegexp.data import make_loaders
from aegexp.generator import Generator
from aegexp.models import ARCH_REGISTRY, HYPOTHESES
from aegexp.runtime import Deadline, device_from_arg, init_wandb, prepare_output_dir, set_seed, wandb_summary
from aegexp.train_eval import copy_surrogates, train_aeg


def parse_args():
    parser = argparse.ArgumentParser(description="Train one AEG generator for one hypothesis class.")
    add_common_args(parser)
    parser.add_argument("--hypothesis", choices=list(HYPOTHESES.keys()), required=True)
    parser.add_argument("--device", default=None)
    parser.add_argument("--time-limit-hours", type=float, default=12.0)
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = config_from_args(args)
    out = prepare_output_dir(cfg)
    set_seed(cfg.seed + abs(hash(args.hypothesis)) % 10000)
    device = device_from_arg(args.device)
    print(f"output={out} device={device} dataset={cfg.dataset} hypothesis={args.hypothesis}")
    run = init_wandb(cfg, job_type="aeg_train", name=f"{cfg.dataset}-{args.hypothesis}")

    train_loader, test_loader = make_loaders(cfg, batch_size=cfg.aeg_batch_size)
    gen = Generator(cfg.img_size, cfg.in_channels, cfg.num_classes, cfg.z_dim, cfg.epsilon)
    if load_generator_final(cfg, gen, args.hypothesis, device):
        print(f"[{args.hypothesis}] final generator already exists; use --set force_retrain=true to overwrite")
        if run is not None:
            run.finish()
        return

    names = HYPOTHESES[args.hypothesis]
    surrogates = {}
    for name in names:
        model = ARCH_REGISTRY[name].ctor(cfg)
        if not load_classifier(cfg, model, "surrogate", name, device):
            raise FileNotFoundError(f"Missing surrogate checkpoint for {name}. Run train_classifiers.py --kind surrogate first.")
        surrogates[name] = model
    hypothesis = copy_surrogates(names, surrogates)
    deadline = Deadline(args.time_limit_hours, cfg.stop_before_minutes)
    result = train_aeg(gen, hypothesis, train_loader, test_loader, cfg, device, args.hypothesis, deadline, run)
    if result["completed"]:
        path = save_generator_final(cfg, gen.cpu(), args.hypothesis)
        maybe_remove_aeg_latest(cfg, args.hypothesis)
        print(f"[{args.hypothesis}] completed; saved final generator {path}")
        wandb_summary(run, {f"{args.hypothesis}/completed": True})
    else:
        print(f"[{args.hypothesis}] stopped before walltime; resubmit the same command to resume from latest checkpoint")
        wandb_summary(run, {f"{args.hypothesis}/completed": False})
    if run is not None:
        run.finish()


if __name__ == "__main__":
    main()
