from __future__ import annotations

import copy
import csv
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from .checkpoint import load_aeg_latest, save_aeg_latest
from .config import Config
from .generator import Generator
from .models import ARCH_REGISTRY
from .runtime import Deadline, autocast, grad_scaler, wandb_log, wandb_summary


def freeze(model: torch.nn.Module, frozen: bool) -> None:
    for p in model.parameters():
        p.requires_grad_(not frozen)


def _uses_head_only_training(model: torch.nn.Module, cfg: Config) -> bool:
    return cfg.train_external_heads_only and hasattr(model, "classifier_parameters")


def _set_trainable(model: torch.nn.Module, trainable: bool, cfg: Config) -> None:
    if trainable and _uses_head_only_training(model, cfg):
        freeze(model, True)
        for p in model.classifier_parameters():
            p.requires_grad_(True)
        return
    freeze(model, not trainable)


def _optimizer_parameters(model: torch.nn.Module, cfg: Config):
    if _uses_head_only_training(model, cfg):
        return list(model.classifier_parameters())
    return model.parameters()


def _mixup_or_cutmix_batch(x: torch.Tensor, y: torch.Tensor, cfg: Config):
    if not (cfg.use_mixup or cfg.use_cutmix):
        return x, y, y, 1.0

    use_cutmix = cfg.use_cutmix and (not cfg.use_mixup or random.random() < cfg.cutmix_prob)
    if use_cutmix:
        lam = float(np.random.beta(cfg.cutmix_alpha, cfg.cutmix_alpha))
        idx = torch.randperm(x.size(0), device=x.device)
        h, w = x.shape[-2], x.shape[-1]
        cut_rat = (1.0 - lam) ** 0.5
        cut_w, cut_h = int(w * cut_rat), int(h * cut_rat)
        cx, cy = np.random.randint(w), np.random.randint(h)
        x1, x2 = max(cx - cut_w // 2, 0), min(cx + cut_w // 2, w)
        y1, y2 = max(cy - cut_h // 2, 0), min(cy + cut_h // 2, h)
        x_mixed = x.clone()
        x_mixed[:, :, y1:y2, x1:x2] = x[idx, :, y1:y2, x1:x2]
        lam = 1.0 - ((x2 - x1) * (y2 - y1)) / (w * h)
        return x_mixed, y, y[idx], lam

    lam = float(np.random.beta(cfg.mixup_alpha, cfg.mixup_alpha))
    idx = torch.randperm(x.size(0), device=x.device)
    x_mixed = lam * x + (1.0 - lam) * x[idx]
    return x_mixed, y, y[idx], lam


def _find_head(model: torch.nn.Module) -> torch.nn.Linear | None:
    """Return the final Linear head of a classifier. Matches the architectures
    in aegexp/models.py: ResNet/EffNet have a Linear .fc, our custom ViT and
    MLPMixer expose a Linear .head, EfficientNet keeps a Sequential .classifier
    whose last entry is Linear."""
    for attr in ("head", "fc"):
        m = getattr(model, attr, None)
        if isinstance(m, torch.nn.Linear):
            return m
    cls = getattr(model, "classifier", None)
    if isinstance(cls, torch.nn.Sequential):
        for layer in reversed(list(cls)):
            if isinstance(layer, torch.nn.Linear):
                return layer
    return None


def _features_and_logits(model: torch.nn.Module, x: torch.Tensor):
    """Single forward; returns (penultimate_features, logits). Falls back to
    (logits, logits) if the head can't be located."""
    head = _find_head(model)
    if head is None:
        logits = model(x)
        return logits, logits
    captured: dict[str, torch.Tensor] = {}

    def hook(_module, inp, _out):
        captured["feat"] = inp[0]

    handle = head.register_forward_hook(hook)
    try:
        logits = model(x)
    finally:
        handle.remove()
    return captured["feat"], logits


@torch.no_grad()
def evaluate_clean(model, loader, cfg: Config, device: torch.device) -> float:
    model.eval()
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        with autocast(cfg, device):
            pred = model(x).argmax(dim=1)
        correct += (pred == y).sum().item()
        total += y.numel()
    return correct / max(total, 1)


def train_classifier(
    model,
    train_loader,
    test_loader,
    cfg: Config,
    device: torch.device,
    name: str,
    epochs: int,
    deadline: Deadline | None = None,
    run=None,
):
    model.to(device)
    _set_trainable(model, True, cfg)
    opt = torch.optim.AdamW(_optimizer_parameters(model, cfg), lr=cfg.classifier_lr, weight_decay=cfg.classifier_weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * len(train_loader)))
    scaler = grad_scaler(cfg, device)
    use_aug_loss = cfg.use_mixup or cfg.use_cutmix
    for epoch in range(epochs):
        model.train()
        running = seen = 0
        pbar = tqdm(train_loader, desc=f"[{name}] clean {epoch+1}/{epochs}", leave=False)
        for x, y in pbar:
            if deadline and deadline.should_stop():
                print(f"[{name}] time limit approaching; stopping after epoch {epoch}")
                return model, False
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            with autocast(cfg, device):
                if use_aug_loss:
                    x_mix, y_a, y_b, lam = _mixup_or_cutmix_batch(x, y, cfg)
                    logits = model(x_mix)
                    loss = lam * F.cross_entropy(logits, y_a, label_smoothing=cfg.label_smoothing)
                    loss += (1.0 - lam) * F.cross_entropy(logits, y_b, label_smoothing=cfg.label_smoothing)
                else:
                    loss = F.cross_entropy(model(x), y, label_smoothing=cfg.label_smoothing)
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
        print(f"[{name}] epoch {epoch+1}/{epochs}: loss={running/max(seen,1):.4f} clean_acc={acc:.4f}")
        wandb_log(run, {
            f"{name}/epoch": epoch + 1,
            f"{name}/loss": running / max(seen, 1),
            f"{name}/clean_acc": acc,
        })
        wandb_summary(run, {f"{name}/final_clean_acc": acc})
    return model, True


@torch.no_grad()
def generator_fooling_rate(
    generator: Generator,
    classifier,
    loader,
    cfg: Config,
    device: torch.device,
    only_originally_correct: bool = True,
) -> float:
    generator.eval()
    classifier.eval()
    fooled = considered = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        with autocast(cfg, device):
            clean_pred = classifier(x).argmax(dim=1)
            mask = clean_pred == y if only_originally_correct else torch.ones_like(y, dtype=torch.bool)
            if mask.sum().item() == 0:
                continue
            x_adv, delta = generator.perturb(x, y)
            # Catch accidental budget regressions early.
            if delta.abs().max().item() > cfg.epsilon + 1e-4:
                raise RuntimeError(f"Generator exceeded epsilon: {delta.abs().max().item()} > {cfg.epsilon}")
            adv_pred = classifier(x_adv).argmax(dim=1)
        fooled += ((adv_pred != y) & mask).sum().item()
        considered += mask.sum().item()
    return fooled / max(considered, 1)


def copy_surrogates(names: list[str], surrogates: dict[str, torch.nn.Module]) -> dict[str, torch.nn.Module]:
    return {name: copy.deepcopy(surrogates[name]) for name in names}


def train_aeg(
    generator: Generator,
    hypothesis: dict[str, torch.nn.Module],
    train_loader,
    test_loader,
    cfg: Config,
    device: torch.device,
    h_name: str,
    deadline: Deadline | None = None,
    run=None,
):
    generator.to(device)
    for m in hypothesis.values():
        m.to(device)

    g_opt = torch.optim.Adam(generator.parameters(), lr=cfg.generator_lr, betas=(0.5, 0.999))
    f_opts = {n: torch.optim.Adam(m.parameters(), lr=cfg.classifier_game_lr, betas=(0.5, 0.999)) for n, m in hypothesis.items()}
    f_scalers = {n: grad_scaler(cfg, device) for n in hypothesis}

    start_epoch = 0
    start_step = 0
    history = {"g_ce": [], "f_ce": [], "batch_fool": []}
    resume_state = load_aeg_latest(cfg, h_name, generator, g_opt, hypothesis, f_opts, device)
    if resume_state is not None:
        start_epoch, start_step, history = resume_state
        print(f"[{h_name}] resumed at epoch={start_epoch} step={start_step}")

    by_family: dict[str, list[str]] = {}
    for name in hypothesis:
        by_family.setdefault(ARCH_REGISTRY[name].family, []).append(name)
    families = list(by_family)

    def sample_name() -> str:
        if cfg.family_uniform_sampling:
            fam = random.choice(families)
            return random.choice(by_family[fam])
        return random.choice(list(hypothesis))

    last_ckpt = time.monotonic()
    stopped_for_time = False
    for epoch in range(start_epoch, cfg.aeg_epochs):
        pbar = tqdm(train_loader, desc=f"[{h_name}] AEG {epoch+1}/{cfg.aeg_epochs}", leave=False)
        for step, (x, y) in enumerate(pbar):
            if epoch == start_epoch and step < start_step:
                continue
            if deadline and deadline.should_stop():
                stopped_for_time = True
                print(f"[{h_name}] time limit approaching; checkpointing and exiting cleanly")
                save_aeg_latest(cfg, h_name, epoch, step, generator, g_opt, hypothesis, f_opts, history)
                return {"completed": False, "history": history, "optimizers": (g_opt, f_opts)}

            x, y = x.to(device), y.to(device)
            f_name = sample_name()
            f_c = hypothesis[f_name]
            f_opt = f_opts[f_name]

            for _ in range(cfg.generator_steps):
                generator.train()
                f_c.eval()
                _set_trainable(generator, True, cfg)
                _set_trainable(f_c, False, cfg)
                g_opt.zero_grad(set_to_none=True)
                with autocast(cfg, device):
                    x_adv, delta = generator.perturb(x, y)
                    if delta.abs().max().item() > cfg.epsilon + 1e-4:
                        raise RuntimeError("Generator delta exceeded epsilon")
                    # Single hooked forward: get both features and logits in
                    # one pass through f_c instead of two.
                    feat_adv, logits_adv = _features_and_logits(f_c, x_adv)
                    g_attack = -F.cross_entropy(logits_adv, y)
                    # AEG representation term (Bose et al. 2020): the perturbed
                    # input should still look like a clean input in feature
                    # space. Encourages architecture-agnostic perturbations
                    # rather than brittle ones that just saturate logits.
                    if cfg.representation_lambda > 0.0:
                        with torch.no_grad():
                            feat_clean, _ = _features_and_logits(f_c, x)
                            feat_clean = feat_clean.detach()
                        rep_sim = F.cosine_similarity(
                            feat_adv.flatten(1), feat_clean.flatten(1), dim=1
                        ).mean()
                        g_loss = g_attack - cfg.representation_lambda * rep_sim
                    else:
                        g_loss = g_attack
                g_loss.backward()
                g_opt.step()

            for _ in range(cfg.classifier_steps):
                generator.eval()
                f_c.train()
                _set_trainable(generator, False, cfg)
                _set_trainable(f_c, True, cfg)
                f_opt.zero_grad(set_to_none=True)
                with torch.no_grad(), autocast(cfg, device):
                    x_adv, _ = generator.perturb(x, y)
                with autocast(cfg, device):
                    f_loss = F.cross_entropy(f_c(x_adv), y)
                scaler = f_scalers[f_name]
                if scaler is not None:
                    scaler.scale(f_loss).backward()
                    scaler.step(f_opt)
                    scaler.update()
                else:
                    f_loss.backward()
                    f_opt.step()

            with torch.no_grad(), autocast(cfg, device):
                generator.eval()
                f_c.eval()
                x_adv, _ = generator.perturb(x, y)
                batch_fool = (f_c(x_adv).argmax(dim=1) != y).float().mean().item()

            # Log the bare attack CE (not the combined g_loss with rep term),
            # so this metric stays comparable across representation_lambda values.
            history["g_ce"].append(float(-g_attack.item()))
            history["f_ce"].append(float(f_loss.item()))
            history["batch_fool"].append(float(batch_fool))
            pbar.set_postfix(f=f_name, g_ce=f"{-g_attack.item():.3f}", f_ce=f"{f_loss.item():.3f}", fool=f"{batch_fool:.3f}")
            global_step = len(history["g_ce"])
            if global_step % 25 == 0:
                wandb_log(run, {
                    f"{h_name}/g_ce": float(-g_attack.item()),
                    f"{h_name}/f_ce": float(f_loss.item()),
                    f"{h_name}/batch_fool": float(batch_fool),
                    f"{h_name}/sampled_classifier": f_name,
                    f"{h_name}/epoch": epoch + 1,
                }, step=global_step)

            if (time.monotonic() - last_ckpt) >= cfg.checkpoint_every_minutes * 60:
                p = save_aeg_latest(cfg, h_name, epoch, step + 1, generator, g_opt, hypothesis, f_opts, history)
                last_ckpt = time.monotonic()
                print(f"[{h_name}] checkpointed {p}")
        start_step = 0
        for name, model in hypothesis.items():
            fr = generator_fooling_rate(generator, model, test_loader, cfg, device)
            print(f"[{h_name}] epoch {epoch+1} fool_vs_{name}={fr:.4f}")
            wandb_log(run, {f"{h_name}/test_fool/{name}": fr, f"{h_name}/epoch": epoch + 1})
            wandb_summary(run, {f"{h_name}/final_test_fool/{name}": fr})
        save_aeg_latest(cfg, h_name, epoch + 1, 0, generator, g_opt, hypothesis, f_opts, history)

    return {"completed": not stopped_for_time, "history": history, "optimizers": (g_opt, f_opts)}


def write_matrix_csv(path: Path, rows: list[str], cols: list[str], matrix: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["row", *cols])
        for name, values in zip(rows, matrix):
            writer.writerow([name, *[float(v) for v in values]])
