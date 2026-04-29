from __future__ import annotations

import contextlib
import random
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .config import Config


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def device_from_arg(device_arg: str | None = None) -> torch.device:
    if device_arg:
        return torch.device(device_arg)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def amp_dtype(cfg: Config):
    if not cfg.amp or cfg.amp_dtype == "off":
        return None
    if cfg.amp_dtype == "bf16":
        return torch.bfloat16
    if cfg.amp_dtype == "fp16":
        return torch.float16
    raise ValueError(f"Unknown amp_dtype: {cfg.amp_dtype}")


def autocast(cfg: Config, device: torch.device):
    dtype = amp_dtype(cfg)
    if dtype is None or device.type != "cuda":
        return contextlib.nullcontext()
    return torch.amp.autocast(device_type="cuda", dtype=dtype)


def grad_scaler(cfg: Config, device: torch.device):
    if cfg.amp and cfg.amp_dtype == "fp16" and device.type == "cuda":
        return torch.amp.GradScaler("cuda")
    return None


class Deadline:
    def __init__(self, hours: float | None, stop_before_minutes: float):
        self.enabled = hours is not None and hours > 0
        self.start = time.monotonic()
        self.limit = hours * 3600 if self.enabled else None
        self.margin = stop_before_minutes * 60

    def should_stop(self) -> bool:
        if not self.enabled or self.limit is None:
            return False
        return (time.monotonic() - self.start) >= max(0.0, self.limit - self.margin)


def prepare_output_dir(cfg: Config) -> Path:
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results").mkdir(parents=True, exist_ok=True)
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    (out / "config_resolved.json").write_text(
        __import__("json").dumps(asdict(cfg), indent=2), encoding="utf-8"
    )
    return out


def init_wandb(cfg: Config, job_type: str, name: str | None = None):
    if not cfg.use_wandb:
        return None
    try:
        import wandb
    except ImportError as exc:
        raise ImportError("W&B requested with use_wandb=true, but wandb is not installed") from exc
    run_name = name or cfg.wandb_run_name or f"{cfg.dataset}-{job_type}"
    run = wandb.init(
        project=cfg.wandb_project,
        entity=cfg.wandb_entity,
        mode=cfg.wandb_mode,
        name=run_name,
        group=cfg.wandb_group or cfg.dataset,
        job_type=job_type,
        config=asdict(cfg),
    )
    return run


def wandb_log(run, data: dict, step: int | None = None) -> None:
    if run is not None:
        run.log(data, step=step)


def wandb_summary(run, data: dict) -> None:
    if run is not None:
        for key, value in data.items():
            run.summary[key] = value


def wandb_table_from_rows(run, columns: list[str], rows: list[list]):
    if run is None:
        return None
    import wandb
    table = wandb.Table(columns=columns)
    for row in rows:
        table.add_data(*row)
    return table
