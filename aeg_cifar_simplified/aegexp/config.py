from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class Config:
    dataset: str = "mnist"
    data_root: str = "./data"
    output_dir: str = "./runs/mnist"
    seed: int = 42

    batch_size: int = 128
    classifier_batch_size: int | None = None
    aeg_batch_size: int | None = None
    eval_batch_size: int = 256
    num_workers: int = 4
    img_size: int = 32
    in_channels: int = 1
    num_classes: int = 10
    epsilon: float = 0.3

    use_pretrained: bool = False
    use_hf_vit: bool = False
    hf_vit_s_model: str = "MF21377197/vit-small-patch16-224-finetuned-Cifar10"
    hf_vit_b_model: str = "aaraki/vit-base-patch16-224-in21k-finetuned-cifar10"
    hf_vit_input_size: int = 224
    use_timm_mixer: bool = False
    timm_mixer_s_model: str = "gmixer_24_224.ra3_in1k"
    timm_mixer_b_model: str = "mixer_b16_224.goog_in21k_ft_in1k"
    timm_mixer_input_size: int = 224
    train_external_heads_only: bool = True
    strong_aug: bool = False
    randaug_n: int = 2
    randaug_m: int = 9
    use_mixup: bool = False
    mixup_alpha: float = 0.2
    use_cutmix: bool = False
    cutmix_alpha: float = 1.0
    cutmix_prob: float = 0.5
    label_smoothing: float = 0.0

    classifier_lr: float = 1e-3
    classifier_weight_decay: float = 5e-4
    classifier_epochs_resnet: int = 5
    classifier_epochs_vit: int = 10
    classifier_epochs_mixer: int = 10
    classifier_epochs_effnet: int = 5

    aeg_epochs: int = 5
    generator_lr: float = 1e-4
    classifier_game_lr: float = 1e-4
    generator_steps: int = 1
    classifier_steps: int = 1
    z_dim: int = 16
    family_uniform_sampling: bool = True
    # Coefficient for the AEG representation/realism term in g_loss.
    # 0.0 reproduces the bare CE objective; ~0.5 follows Bose et al. 2020 closely.
    representation_lambda: float = 0.5

    pgd_steps: int = 40
    pgd_alpha: float = 0.01
    mi_decay: float = 1.0
    robust_epochs: int = 3
    robust_pgd_steps: int = 7
    # "pgd" matches Madry et al.; "free" uses Shafahi et al. 2019 Free-AT, ~1x clean cost.
    robust_method: str = "pgd"
    robust_free_replays: int = 8

    amp: bool = True
    amp_dtype: str = "bf16"

    checkpoint_every_minutes: float = 30.0
    stop_before_minutes: float = 20.0
    keep_aeg_latest_after_done: bool = False
    keep_optimizer_in_aeg_latest: bool = True
    force_retrain: bool = False

    use_wandb: bool = False
    wandb_project: str = "aeg-cross-arch"
    wandb_entity: str | None = None
    wandb_mode: str = "online"
    wandb_run_name: str | None = None
    wandb_group: str | None = None

    def finalize(self) -> "Config":
        self.img_size = 32
        self.num_classes = 10
        if self.dataset == "mnist":
            self.in_channels = 1
            self.epsilon = 0.3
            self.pgd_alpha = 0.01
            self.strong_aug = False
            self.use_mixup = False
            self.use_cutmix = False
            self.label_smoothing = 0.0
        elif self.dataset == "cifar10":
            self.in_channels = 3
            self.epsilon = 8 / 255
            self.pgd_alpha = 2 / 255
        else:
            raise ValueError(f"Unknown dataset: {self.dataset}")
        if self.classifier_batch_size is None:
            self.classifier_batch_size = self.batch_size
        if self.aeg_batch_size is None:
            self.aeg_batch_size = self.batch_size
        return self


def load_config(path: str | Path | None) -> Config:
    if path is None:
        return Config().finalize()
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    cfg = Config(**data).finalize()
    return cfg


def apply_overrides(cfg: Config, overrides: list[str]) -> Config:
    data: dict[str, Any] = asdict(cfg)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Override must be key=value, got: {item}")
        key, raw = item.split("=", 1)
        if key not in data:
            raise ValueError(f"Unknown config key: {key}")
        current = data[key]
        if isinstance(current, bool):
            value = raw.lower() in {"1", "true", "yes", "y", "on"}
        elif isinstance(current, int) and not isinstance(current, bool):
            value = int(raw)
        elif isinstance(current, float):
            value = float(raw)
        else:
            value = raw
        setattr(cfg, key, value)
    return cfg.finalize()


def add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=str, default=None, help="Path to JSON config.")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        help="Override config values as key=value. Can be repeated.",
    )
    parser.add_argument("--output-dir", type=str, default=None, help="Override output_dir.")


def config_from_args(args: argparse.Namespace) -> Config:
    cfg = load_config(args.config)
    if args.output_dir:
        cfg.output_dir = args.output_dir
    return apply_overrides(cfg, args.overrides)
