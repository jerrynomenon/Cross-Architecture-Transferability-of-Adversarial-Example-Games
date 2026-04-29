from __future__ import annotations

import os
from pathlib import Path

import torch
import torch.nn as nn

from .config import Config


def ckpt_root(cfg: Config) -> Path:
    root = Path(cfg.output_dir) / "checkpoints"
    root.mkdir(parents=True, exist_ok=True)
    return root


def atomic_torch_save(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def classifier_path(cfg: Config, kind: str, name: str) -> Path:
    return ckpt_root(cfg) / "classifiers" / kind / f"{name}.pt"


def save_classifier(cfg: Config, model: nn.Module, kind: str, name: str) -> Path:
    path = classifier_path(cfg, kind, name)
    atomic_torch_save(
        {
            "state_dict": model.state_dict(),
            "kind": kind,
            "name": name,
            "use_hf_vit": cfg.use_hf_vit,
            "hf_vit_s_model": cfg.hf_vit_s_model,
            "hf_vit_b_model": cfg.hf_vit_b_model,
            "use_timm_mixer": cfg.use_timm_mixer,
            "timm_mixer_s_model": cfg.timm_mixer_s_model,
            "timm_mixer_b_model": cfg.timm_mixer_b_model,
        },
        path,
    )
    return path


def load_classifier(cfg: Config, model: nn.Module, kind: str, name: str, device: torch.device) -> bool:
    path = classifier_path(cfg, kind, name)
    if cfg.force_retrain or not path.exists():
        return False
    blob = torch.load(path, map_location=device, weights_only=True)
    try:
        model.load_state_dict(blob["state_dict"])
    except RuntimeError as exc:
        print(f"[{kind}/{name}] checkpoint incompatible with current model; retraining ({exc})")
        return False
    model.to(device)
    return True


def generator_final_path(cfg: Config, h_name: str) -> Path:
    return ckpt_root(cfg) / "generators" / f"{h_name}.pt"


def save_generator_final(cfg: Config, generator: nn.Module, h_name: str) -> Path:
    path = generator_final_path(cfg, h_name)
    atomic_torch_save({"state_dict": generator.state_dict(), "h_name": h_name}, path)
    return path


def load_generator_final(cfg: Config, generator: nn.Module, h_name: str, device: torch.device) -> bool:
    path = generator_final_path(cfg, h_name)
    if cfg.force_retrain or not path.exists():
        return False
    blob = torch.load(path, map_location=device, weights_only=True)
    generator.load_state_dict(blob["state_dict"])
    generator.to(device)
    return True


def aeg_latest_path(cfg: Config, h_name: str) -> Path:
    return ckpt_root(cfg) / "aeg_latest" / f"{h_name}.pt"


def save_aeg_latest(
    cfg: Config,
    h_name: str,
    epoch: int,
    step_in_epoch: int,
    generator: nn.Module,
    g_opt,
    classifiers: dict[str, nn.Module],
    f_opts: dict,
    history: dict,
) -> Path:
    path = aeg_latest_path(cfg, h_name)
    obj = {
        "h_name": h_name,
        "epoch": epoch,
        "step_in_epoch": step_in_epoch,
        "generator_state": generator.state_dict(),
        "classifier_states": {n: m.state_dict() for n, m in classifiers.items()},
        "history": history,
    }
    if cfg.keep_optimizer_in_aeg_latest:
        obj["g_opt_state"] = g_opt.state_dict()
        obj["f_opt_states"] = {n: opt.state_dict() for n, opt in f_opts.items()}
    atomic_torch_save(obj, path)
    return path


def load_aeg_latest(
    cfg: Config,
    h_name: str,
    generator: nn.Module,
    g_opt,
    classifiers: dict[str, nn.Module],
    f_opts: dict,
    device: torch.device,
) -> tuple[int, int, dict] | None:
    path = aeg_latest_path(cfg, h_name)
    if cfg.force_retrain or not path.exists():
        return None
    blob = torch.load(path, map_location=device, weights_only=False)
    generator.load_state_dict(blob["generator_state"])
    for name, sd in blob["classifier_states"].items():
        if name in classifiers:
            classifiers[name].load_state_dict(sd)
    if "g_opt_state" in blob:
        g_opt.load_state_dict(blob["g_opt_state"])
    for name, sd in blob.get("f_opt_states", {}).items():
        if name in f_opts:
            f_opts[name].load_state_dict(sd)
    return int(blob["epoch"]), int(blob.get("step_in_epoch", 0)), blob.get("history", {})


def maybe_remove_aeg_latest(cfg: Config, h_name: str) -> None:
    if cfg.keep_aeg_latest_after_done:
        return
    path = aeg_latest_path(cfg, h_name)
    if path.exists():
        path.unlink()
