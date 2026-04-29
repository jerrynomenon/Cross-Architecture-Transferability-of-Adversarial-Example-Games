from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch


@torch.no_grad()
def collect_perturbations(generator, loader, device, max_batches: int = 20):
    generator.eval()
    deltas = []
    for i, (x, y) in enumerate(loader):
        if i >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        _, delta = generator.perturb(x, y)
        deltas.append(delta.cpu().float())
    return torch.cat(deltas, dim=0)


def radial_power_spectrum(deltas: torch.Tensor):
    """Average radial power spectrum of the (channel-mean) perturbation map."""
    delta_gray = deltas.mean(dim=1)
    fft = torch.fft.fftshift(torch.fft.fft2(delta_gray), dim=(-2, -1))
    power = fft.abs().pow(2).mean(dim=0).numpy()
    h, w = power.shape
    yy, xx = np.indices((h, w))
    rr = np.round(np.sqrt((yy - h // 2) ** 2 + (xx - w // 2) ** 2)).astype(int)
    freqs = np.arange(rr.max() + 1)
    binned = np.array([power[rr == f].mean() if (rr == f).any() else 0.0 for f in freqs])
    return freqs, binned


def perturbation_pca(deltas: torch.Tensor, n_components: int = 32):
    """Returns (explained_variance_ratio, principal_components) for the
    perturbation distribution. Components are returned as a (k, D) matrix.
    """
    flat = deltas.view(deltas.shape[0], -1).numpy()
    flat = flat - flat.mean(axis=0, keepdims=True)
    # Use full SVD for the right singular vectors (the principal components).
    u, s, vt = np.linalg.svd(flat, full_matrices=False)
    total = (s**2).sum()
    ev = (s**2) / max(total, 1e-12)
    k = min(n_components, vt.shape[0])
    return ev[:k], vt[:k]


def subspace_similarity(components_a: np.ndarray, components_b: np.ndarray, k: int | None = None) -> float:
    """Average squared cosine between two subspaces, the standard
    Grassmann-style similarity in [0,1]. 1.0 = identical subspace."""
    if k is None:
        k = min(components_a.shape[0], components_b.shape[0])
    a = components_a[:k]
    b = components_b[:k]
    # Cross-product of unit vectors gives cosines.
    cross = a @ b.T
    return float(np.mean(cross**2) * k)


def write_analysis_summary(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["generator", "abs_max", "abs_mean", "peak_freq", "pc1_var", "pc5_cum_var"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def write_spectrum_csv(path: Path, generator: str, freqs: np.ndarray, power: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["generator", "freq_bin", "power"])
        for fr, p in zip(freqs.tolist(), power.tolist()):
            writer.writerow([generator, int(fr), float(p)])


def write_pca_csv(path: Path, generator: str, ev: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["generator", "component", "explained_variance_ratio"])
        for i, v in enumerate(ev.tolist()):
            writer.writerow([generator, i, float(v)])


def write_subspace_matrix_csv(path: Path, names: list[str], sims: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["row", *names])
        for name, row in zip(names, sims):
            writer.writerow([name, *[float(v) for v in row]])
