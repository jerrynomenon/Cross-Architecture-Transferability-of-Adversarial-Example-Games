from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aegexp.checkpoint import load_classifier, save_classifier
from aegexp.config import add_common_args, config_from_args
from aegexp.data import make_loaders
from aegexp.models import ARCH_REGISTRY, members_of
from aegexp.runtime import Deadline, device_from_arg, init_wandb, prepare_output_dir, set_seed, wandb_summary
from aegexp.train_eval import evaluate_clean, train_classifier


def parse_args():
    parser = argparse.ArgumentParser(description="Train clean surrogate/target classifiers.")
    add_common_args(parser)
    parser.add_argument("--kind", choices=["surrogate", "target"], required=True)
    parser.add_argument(
        "--models",
        nargs="*",
        default=None,
        help="Model names to train. Defaults: surrogates=resnet/vit/mixer, targets=all including effnet.",
    )
    parser.add_argument("--family", choices=["resnet", "vit", "mixer", "effnet"], default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--time-limit-hours", type=float, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = config_from_args(args)
    out = prepare_output_dir(cfg)
    set_seed(cfg.seed + (0 if args.kind == "surrogate" else 10000))
    device = device_from_arg(args.device)
    print(f"output={out} device={device} dataset={cfg.dataset}")
    run = init_wandb(cfg, job_type=f"{args.kind}_classifiers", name=f"{cfg.dataset}-{args.kind}-classifiers")

    train_loader, test_loader = make_loaders(cfg, batch_size=cfg.classifier_batch_size)
    if args.models:
        names = args.models
    elif args.family:
        names = members_of(args.family)
    elif args.kind == "surrogate":
        names = members_of("resnet") + members_of("vit") + members_of("mixer")
    else:
        names = list(ARCH_REGISTRY.keys())

    deadline = Deadline(args.time_limit_hours, cfg.stop_before_minutes)
    for name in names:
        entry = ARCH_REGISTRY[name]
        model = entry.ctor(cfg)
        if load_classifier(cfg, model, args.kind, name, device):
            acc = evaluate_clean(model, test_loader, cfg, device)
            print(f"[{args.kind}/{name}] loaded clean_acc={acc:.4f}")
            wandb_summary(run, {f"clean_acc/{args.kind}/{name}": acc})
            continue
        epochs = int(getattr(cfg, entry.epoch_field))
        print(f"[{args.kind}/{name}] training family={entry.family} epochs={epochs}")
        model, completed = train_classifier(
            model, train_loader, test_loader, cfg, device, f"{args.kind}/{name}", epochs, deadline, run
        )
        if not completed:
            print(f"[{args.kind}/{name}] stopped before completion; not saving final checkpoint")
            break
        acc = evaluate_clean(model, test_loader, cfg, device)
        path = save_classifier(cfg, model.cpu(), args.kind, name)
        print(f"[{args.kind}/{name}] saved {path} clean_acc={acc:.4f}")
        wandb_summary(run, {f"clean_acc/{args.kind}/{name}": acc})
        if deadline.should_stop():
            print("time limit approaching; stop after current model")
            break
    if run is not None:
        run.finish()


if __name__ == "__main__":
    main()
