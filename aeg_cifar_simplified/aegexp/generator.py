from __future__ import annotations

import torch
import torch.nn as nn


def _gn_groups(out_ch: int) -> int:
    # Pick a groups count that divides out_ch; fall back to 1 (LayerNorm-like) if needed.
    for g in (8, 4, 2, 1):
        if out_ch % g == 0:
            return g
    return 1


class ConvBlock(nn.Module):
    """Two 3x3 convs with GroupNorm. GN avoids the BN train/eval drift seen in
    AEG-style minimax training where the generator alternates between train()
    and eval() while the classifier pool mutates."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(out_ch), out_ch),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(out_ch), out_ch),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Generator(nn.Module):
    """Conditional perturbation generator g(x, y, z) -> delta."""

    def __init__(
        self,
        img_size: int = 32,
        in_channels: int = 1,
        num_classes: int = 10,
        z_dim: int = 16,
        epsilon: float = 0.3,
        base_ch: int = 32,
    ):
        super().__init__()
        if img_size % 4 != 0:
            raise ValueError("img_size must be divisible by 4")
        self.epsilon = epsilon
        self.z_dim = z_dim
        self.label_emb = nn.Embedding(num_classes, 16)

        in_total = in_channels + 16 + z_dim
        self.enc1 = ConvBlock(in_total, base_ch)
        self.enc2 = ConvBlock(base_ch, base_ch * 2)
        self.enc3 = ConvBlock(base_ch * 2, base_ch * 4)
        self.pool = nn.MaxPool2d(2)
        self.up2 = nn.ConvTranspose2d(base_ch * 4, base_ch * 2, 2, stride=2)
        self.dec2 = ConvBlock(base_ch * 4, base_ch * 2)
        self.up1 = nn.ConvTranspose2d(base_ch * 2, base_ch, 2, stride=2)
        self.dec1 = ConvBlock(base_ch * 2, base_ch)
        self.out = nn.Conv2d(base_ch, in_channels, 1)

    def forward(self, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor | None = None) -> torch.Tensor:
        b, _, h, w = x.shape
        if z is None:
            z = torch.randn(b, self.z_dim, device=x.device)
        y_map = self.label_emb(y)[:, :, None, None].expand(-1, -1, h, w)
        z_map = z[:, :, None, None].expand(-1, -1, h, w)
        h0 = torch.cat([x, y_map, z_map], dim=1)

        e1 = self.enc1(h0)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        d2 = self.dec2(torch.cat([self.up2(e3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.epsilon * torch.tanh(self.out(d1))

    def perturb(self, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor | None = None):
        delta = self.forward(x, y, z)
        x_adv = torch.clamp(x + delta, 0.0, 1.0)
        return x_adv, delta

