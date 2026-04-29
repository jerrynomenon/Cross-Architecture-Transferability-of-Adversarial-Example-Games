from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import (
    EfficientNet_B0_Weights,
    EfficientNet_B2_Weights,
    ResNet18_Weights,
    ResNet50_Weights,
    efficientnet_b0,
    efficientnet_b2,
    resnet18,
    resnet50,
)

from .config import Config


def _adapt_resnet_stem(model: nn.Module, in_channels: int):
    model.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()


def make_resnet18(cfg: Config) -> nn.Module:
    weights = ResNet18_Weights.IMAGENET1K_V1 if cfg.use_pretrained and cfg.in_channels == 3 else None
    model = resnet18(weights=weights)
    _adapt_resnet_stem(model, cfg.in_channels)
    model.fc = nn.Linear(model.fc.in_features, cfg.num_classes)
    return model


def make_resnet50(cfg: Config) -> nn.Module:
    weights = ResNet50_Weights.IMAGENET1K_V2 if cfg.use_pretrained and cfg.in_channels == 3 else None
    model = resnet50(weights=weights)
    _adapt_resnet_stem(model, cfg.in_channels)
    model.fc = nn.Linear(model.fc.in_features, cfg.num_classes)
    return model


class HFViTClassifier(nn.Module):
    def __init__(self, model_id: str, input_size: int = 224):
        super().__init__()
        try:
            from transformers import AutoImageProcessor, AutoModelForImageClassification
        except ImportError as exc:
            raise ImportError(
                "Config has use_hf_vit=true, but transformers is not installed. "
                "Install transformers, safetensors, and huggingface_hub in the job environment."
            ) from exc

        processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModelForImageClassification.from_pretrained(model_id)
        self.input_size = input_size

        mean = getattr(processor, "image_mean", [0.5, 0.5, 0.5])
        std = getattr(processor, "image_std", [0.5, 0.5, 0.5])
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1), persistent=False)

    def forward(self, x):
        if x.shape[-2:] != (self.input_size, self.input_size):
            x = F.interpolate(x, size=(self.input_size, self.input_size), mode="bicubic", align_corners=False)
        x = (x - self.mean) / self.std
        return self.model(pixel_values=x).logits

    def classifier_parameters(self):
        return self.model.classifier.parameters()


class TimmImageClassifier(nn.Module):
    def __init__(self, model_name: str, num_classes: int, input_size: int = 224):
        super().__init__()
        try:
            import timm
            from timm.data import resolve_model_data_config
        except ImportError as exc:
            raise ImportError(
                "Config has use_timm_mixer=true, but timm is not installed. "
                "Install timm in the job environment."
            ) from exc

        self.model = timm.create_model(model_name, pretrained=True, num_classes=num_classes)
        data_config = resolve_model_data_config(self.model)
        self.input_size = int(data_config.get("input_size", (3, input_size, input_size))[-1])

        mean = data_config.get("mean", (0.485, 0.456, 0.406))
        std = data_config.get("std", (0.229, 0.224, 0.225))
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1), persistent=False)

    def forward(self, x):
        if x.shape[-2:] != (self.input_size, self.input_size):
            x = F.interpolate(x, size=(self.input_size, self.input_size), mode="bicubic", align_corners=False)
        x = (x - self.mean) / self.std
        return self.model(x)

    def classifier_parameters(self):
        head = self.model.get_classifier()
        if isinstance(head, nn.Module):
            return head.parameters()
        fallback = getattr(self.model, "head", None)
        if isinstance(fallback, nn.Module):
            return fallback.parameters()
        return self.model.parameters()


class PatchEmbed(nn.Module):
    def __init__(self, img_size: int, patch_size: int, in_channels: int, embed_dim: int):
        super().__init__()
        self.num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep)
        return x * mask / keep


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: float = 4.0, drop_path: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.drop1 = DropPath(drop_path)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
        self.drop2 = DropPath(drop_path)

    def forward(self, x):
        h = self.norm1(x)
        a, _ = self.attn(h, h, h, need_weights=False)
        x = x + self.drop1(a)
        x = x + self.drop2(self.mlp(self.norm2(x)))
        return x


class ViT(nn.Module):
    def __init__(self, cfg: Config, embed_dim: int, depth: int, heads: int, drop_path: float = 0.0):
        super().__init__()
        self.patch = PatchEmbed(cfg.img_size, 4, cfg.in_channels, embed_dim)
        n = self.patch.num_patches
        self.cls = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos = nn.Parameter(torch.zeros(1, n + 1, embed_dim))
        rates = torch.linspace(0, drop_path, depth).tolist()
        self.blocks = nn.ModuleList([TransformerBlock(embed_dim, heads, drop_path=r) for r in rates])
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, cfg.num_classes)
        nn.init.trunc_normal_(self.cls, std=0.02)
        nn.init.trunc_normal_(self.pos, std=0.02)

    def forward(self, x):
        b = x.shape[0]
        tokens = self.patch(x)
        cls = self.cls.expand(b, -1, -1)
        x = torch.cat([cls, tokens], dim=1) + self.pos
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x)[:, 0])


def make_vit_s(cfg: Config) -> nn.Module:
    if cfg.dataset == "cifar10" and cfg.use_hf_vit:
        return HFViTClassifier(cfg.hf_vit_s_model, cfg.hf_vit_input_size)
    return ViT(cfg, embed_dim=384, depth=6, heads=6, drop_path=0.1 if cfg.dataset == "cifar10" else 0.0)


def make_vit_b(cfg: Config) -> nn.Module:
    if cfg.dataset == "cifar10" and cfg.use_hf_vit:
        return HFViTClassifier(cfg.hf_vit_b_model, cfg.hf_vit_input_size)
    return ViT(cfg, embed_dim=768, depth=8, heads=12, drop_path=0.1 if cfg.dataset == "cifar10" else 0.0)


class MlpBlock(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, x):
        return self.net(x)


class MixerBlock(nn.Module):
    def __init__(self, tokens: int, dim: int, token_hidden: int, channel_hidden: int, drop_path: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.token_mlp = MlpBlock(tokens, token_hidden)
        self.drop1 = DropPath(drop_path)
        self.norm2 = nn.LayerNorm(dim)
        self.channel_mlp = MlpBlock(dim, channel_hidden)
        self.drop2 = DropPath(drop_path)

    def forward(self, x):
        h = self.token_mlp(self.norm1(x).transpose(1, 2)).transpose(1, 2)
        x = x + self.drop1(h)
        x = x + self.drop2(self.channel_mlp(self.norm2(x)))
        return x


class MLPMixer(nn.Module):
    def __init__(
        self,
        cfg: Config,
        embed_dim: int,
        depth: int,
        token_hidden: int,
        channel_hidden: int,
        drop_path: float = 0.0,
    ):
        super().__init__()
        self.patch = PatchEmbed(cfg.img_size, 4, cfg.in_channels, embed_dim)
        rates = torch.linspace(0, drop_path, depth).tolist()
        self.blocks = nn.ModuleList(
            [MixerBlock(self.patch.num_patches, embed_dim, token_hidden, channel_hidden, r) for r in rates]
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, cfg.num_classes)

    def forward(self, x):
        x = self.patch(x)
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x).mean(dim=1))


def make_mixer_s(cfg: Config) -> nn.Module:
    if cfg.dataset == "cifar10" and cfg.use_timm_mixer:
        return TimmImageClassifier(cfg.timm_mixer_s_model, cfg.num_classes, cfg.timm_mixer_input_size)
    return MLPMixer(cfg, 384, 6, 192, 1536, drop_path=0.1 if cfg.dataset == "cifar10" else 0.0)


def make_mixer_b(cfg: Config) -> nn.Module:
    if cfg.dataset == "cifar10" and cfg.use_timm_mixer:
        return TimmImageClassifier(cfg.timm_mixer_b_model, cfg.num_classes, cfg.timm_mixer_input_size)
    return MLPMixer(cfg, 768, 8, 384, 3072, drop_path=0.1 if cfg.dataset == "cifar10" else 0.0)


def _adapt_effnet_stem(model: nn.Module, in_channels: int):
    block = model.features[0]
    out_ch = block[0].out_channels
    block[0] = nn.Conv2d(in_channels, out_ch, kernel_size=3, stride=1, padding=1, bias=False)


def make_effnet_b0(cfg: Config) -> nn.Module:
    weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if cfg.use_pretrained and cfg.in_channels == 3 else None
    model = efficientnet_b0(weights=weights)
    _adapt_effnet_stem(model, cfg.in_channels)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, cfg.num_classes)
    return model


def make_effnet_b2(cfg: Config) -> nn.Module:
    weights = EfficientNet_B2_Weights.IMAGENET1K_V1 if cfg.use_pretrained and cfg.in_channels == 3 else None
    model = efficientnet_b2(weights=weights)
    _adapt_effnet_stem(model, cfg.in_channels)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, cfg.num_classes)
    return model


@dataclass(frozen=True)
class ArchEntry:
    ctor: Callable[[Config], nn.Module]
    family: str
    epoch_field: str


ARCH_REGISTRY: dict[str, ArchEntry] = {
    "resnet18": ArchEntry(make_resnet18, "resnet", "classifier_epochs_resnet"),
    "resnet50": ArchEntry(make_resnet50, "resnet", "classifier_epochs_resnet"),
    "vit_s": ArchEntry(make_vit_s, "vit", "classifier_epochs_vit"),
    "vit_b": ArchEntry(make_vit_b, "vit", "classifier_epochs_vit"),
    "mixer_s": ArchEntry(make_mixer_s, "mixer", "classifier_epochs_mixer"),
    "mixer_b": ArchEntry(make_mixer_b, "mixer", "classifier_epochs_mixer"),
    "effnet_b0": ArchEntry(make_effnet_b0, "effnet", "classifier_epochs_effnet"),
    "effnet_b2": ArchEntry(make_effnet_b2, "effnet", "classifier_epochs_effnet"),
}


def members_of(family: str) -> list[str]:
    return [name for name, entry in ARCH_REGISTRY.items() if entry.family == family]


HYPOTHESES: dict[str, list[str]] = {
    # Single-family rows match the abstract: both S and B variants per family.
    "H_resnet": members_of("resnet"),
    "H_vit": members_of("vit"),
    "H_mixer": members_of("mixer"),
    # Disk-friendly representative mixed ensemble. Use this for the 10 GB quota
    # schedule and label it as representative/small in results.
    "H_mixed_small": ["resnet18", "vit_s", "mixer_s"],
    # Exact union from the extended abstract. More expensive in memory, time,
    # and resumable checkpoint size.
    "H_mixed_full": members_of("resnet") + members_of("vit") + members_of("mixer"),
    "H_RV": ["resnet18", "vit_s"],
    "H_RM": ["resnet18", "mixer_s"],
    "H_VM": ["vit_s", "mixer_s"],
}
