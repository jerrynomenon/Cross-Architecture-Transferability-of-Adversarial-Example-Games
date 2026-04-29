from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aegexp.attacks import pgd_attack
from aegexp.checkpoint import load_classifier, save_classifier
from aegexp.config import add_common_args, config_from_args
from aegexp.data import make_loaders
from aegexp.models import ARCH_REGISTRY, members_of
from aegexp.runtime import (
    Deadline,
    autocast,
    device_from_arg,
    grad_scaler,
    init_wandb,
    prepare_output_dir,
    set_seed,
    wandb_log,
    wandb_summary,
)
from aegexp.train_eval import evaluate_clean


def parse_args():
    parser = argparse.ArgumentParser(description="Train PGD/Free adversarially-trained robust targets.")
    add_common_args(parser)
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--family", choices=["resnet", "vit", "mixer", "effnet"], default=None)
    parser.add_argument(
        "--method",
        choices=["pgd", "free"],
        default=None,
        help="Override cfg.robust_method. 'pgd' = Madry et al., 'free' = Shafahi et al. 2019.",
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--time-limit-hours", type=float, default=12.0)
    return parser.parse_args()


def train_robust_pgd(model, train_loader, test_loader, cfg, device, name, deadline, run=None):
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.classifier_lr, weight_decay=cfg.classifier_weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg.robust_epochs * len(train_loader)))
    scaler = grad_scaler(cfg, device)
    for epoch in range(cfg.robust_epochs):
        model.train()
        running = seen = 0
        pbar = tqdm(train_loader, desc=f"[{name}] pgd-AT {epoch+1}/{cfg.robust_epochs}", leave=False)
        for x, y in pbar:
            if deadline.should_stop():
                print(f"[{name}] time limit approaching; stopping")
                return model, False
            x, y = x.to(device), y.to(device)
            model.eval()
            x_adv = pgd_attack(model, x, y, cfg.epsilon, cfg.pgd_alpha, cfg.robust_pgd_steps)
            model.train()
            opt.zero_grad(set_to_none=True)
            with autocast(cfg, device):
                loss = F.cross_entropy(model(x_adv), y)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()
            sched.step()
            running += loss.item() * y.size(0)
            seen += y.size(0)
            pbar.set_postfix(loss=f"{running/max(seen,1):.4f}")
        acc = evaluate_clean(model, test_loader, cfg, device)
        print(f"[{name}] epoch {epoch+1}: robust_loss={running/max(seen,1):.4f} clean_acc={acc:.4f}")
        wandb_log(run, {f"{name}/epoch": epoch + 1, f"{name}/loss": running / max(seen, 1), f"{name}/clean_acc": acc})
        wandb_summary(run, {f"{name}/final_clean_acc": acc})
    return model, True


def train_robust_free(model, train_loader, test_loader, cfg, device, name, deadline, run=None):
    """Free Adversarial Training (Shafahi et al. 2019): for each minibatch, do
    `m` "replays" using the same gradient for both the perturbation update and
    the parameter update. Effective inner-PGD-step count is `m` at ~1x clean
    cost. We replay `cfg.robust_free_replays` times per minibatch and reduce
    cfg.robust_epochs accordingly so total replayed updates stay close to the
    requested robust-training budget."""
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.classifier_lr, weight_decay=cfg.classifier_weight_decay)
    m = max(1, int(cfg.robust_free_replays))
    # Effective epochs: free-AT replays each batch m times, so divide the outer
    # epoch count instead of silently doing robust_epochs * m epoch-equivalents.
    free_epochs = max(1, math.ceil(cfg.robust_epochs / m))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, free_epochs * len(train_loader) * m)
    )
    scaler = grad_scaler(cfg, device)

    # Persistent perturbation per batch slot, reset across batches.
    eps = cfg.epsilon
    for epoch in range(free_epochs):
        model.train()
        running = seen = 0
        pbar = tqdm(train_loader, desc=f"[{name}] free-AT {epoch+1}/{free_epochs}", leave=False)
        for x, y in pbar:
            if deadline.should_stop():
                print(f"[{name}] time limit approaching; stopping")
                return model, False
            x, y = x.to(device), y.to(device)
            delta = torch.zeros_like(x).uniform_(-eps, eps)
            for _ in range(m):
                delta = delta.detach().requires_grad_(True)
                x_adv = torch.clamp(x + delta, 0.0, 1.0)
                opt.zero_grad(set_to_none=True)
                with autocast(cfg, device):
                    loss = F.cross_entropy(model(x_adv), y)
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                else:
                    loss.backward()
                    opt.step()
                sched.step()
                # Same gradient feeds the perturbation step.
                grad_sign = delta.grad.detach().sign()
                delta = (delta.detach() + eps * grad_sign).clamp_(-eps, eps)
                running += loss.item() * y.size(0)
                seen += y.size(0)
            pbar.set_postfix(loss=f"{running/max(seen,1):.4f}")
        acc = evaluate_clean(model, test_loader, cfg, device)
        print(f"[{name}] epoch {epoch+1}: robust_loss={running/max(seen,1):.4f} clean_acc={acc:.4f}")
        wandb_log(run, {f"{name}/epoch": epoch + 1, f"{name}/loss": running / max(seen, 1), f"{name}/clean_acc": acc})
        wandb_summary(run, {f"{name}/final_clean_acc": acc})
    return model, True


def main():
    args = parse_args()
    cfg = config_from_args(args)
    prepare_output_dir(cfg)
    set_seed(cfg.seed + 20000)
    device = device_from_arg(args.device)
    train_loader, test_loader = make_loaders(cfg, batch_size=cfg.classifier_batch_size)
    run = init_wandb(cfg, job_type="robust_targets", name=f"{cfg.dataset}-robust-{args.method or cfg.robust_method}")
    if args.models:
        names = args.models
    elif args.family:
        names = members_of(args.family)
    else:
        names = list(ARCH_REGISTRY.keys())
    method = args.method or cfg.robust_method
    print(f"robust method = {method}")
    deadline = Deadline(args.time_limit_hours, cfg.stop_before_minutes)
    for name in names:
        model = ARCH_REGISTRY[name].ctor(cfg)
        if load_classifier(cfg, model, "robust_target", name, device):
            print(f"[robust/{name}] already exists")
            acc = evaluate_clean(model, test_loader, cfg, device)
            wandb_summary(run, {f"clean_acc/robust/{name}": acc})
            continue
        train_fn = train_robust_pgd if method == "pgd" else train_robust_free
        model, completed = train_fn(model, train_loader, test_loader, cfg, device, f"robust/{name}", deadline, run)
        if not completed:
            print(f"[robust/{name}] stopped before completion; not saving final checkpoint")
            break
        acc = evaluate_clean(model, test_loader, cfg, device)
        path = save_classifier(cfg, model.cpu(), "robust_target", name)
        print(f"[robust/{name}] saved {path} clean_acc={acc:.4f}")
        wandb_summary(run, {f"clean_acc/robust/{name}": acc})
        if deadline.should_stop():
            break
    if run is not None:
        run.finish()


if __name__ == "__main__":
    main()
