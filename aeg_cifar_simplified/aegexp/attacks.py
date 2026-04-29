from __future__ import annotations

import torch
import torch.nn.functional as F


def pgd_attack(model, x, y, epsilon: float, alpha: float, steps: int, random_start: bool = True):
    model.eval()
    x_adv = x.detach().clone()
    if random_start:
        x_adv = torch.clamp(x_adv + torch.empty_like(x_adv).uniform_(-epsilon, epsilon), 0.0, 1.0)
    for _ in range(steps):
        x_adv = x_adv.detach().requires_grad_(True)
        loss = F.cross_entropy(model(x_adv), y)
        grad = torch.autograd.grad(loss, x_adv)[0]
        x_adv = x_adv.detach() + alpha * grad.sign()
        x_adv = torch.max(torch.min(x_adv, x + epsilon), x - epsilon)
        x_adv = torch.clamp(x_adv, 0.0, 1.0)
    return x_adv.detach()


def mi_fgsm_attack(model, x, y, epsilon: float, alpha: float, steps: int, decay: float = 1.0):
    model.eval()
    x_adv = x.detach().clone()
    momentum = torch.zeros_like(x)
    for _ in range(steps):
        x_adv = x_adv.detach().requires_grad_(True)
        loss = F.cross_entropy(model(x_adv), y)
        grad = torch.autograd.grad(loss, x_adv)[0]
        grad = grad / (grad.abs().mean(dim=(1, 2, 3), keepdim=True) + 1e-8)
        momentum = decay * momentum + grad
        x_adv = x_adv.detach() + alpha * momentum.sign()
        x_adv = torch.max(torch.min(x_adv, x + epsilon), x - epsilon)
        x_adv = torch.clamp(x_adv, 0.0, 1.0)
    return x_adv.detach()


def ensemble_pgd_attack(models, x, y, epsilon: float, alpha: float, steps: int):
    for model in models:
        model.eval()
    x_adv = torch.clamp(x.detach().clone() + torch.empty_like(x).uniform_(-epsilon, epsilon), 0.0, 1.0)
    for _ in range(steps):
        x_adv = x_adv.detach().requires_grad_(True)
        loss = sum(F.cross_entropy(model(x_adv), y) for model in models) / len(models)
        grad = torch.autograd.grad(loss, x_adv)[0]
        x_adv = x_adv.detach() + alpha * grad.sign()
        x_adv = torch.max(torch.min(x_adv, x + epsilon), x - epsilon)
        x_adv = torch.clamp(x_adv, 0.0, 1.0)
    return x_adv.detach()


@torch.no_grad()
def _clean_mask(model, x, y):
    return model(x).argmax(dim=1) == y


def attack_fooling_rate(attack_fn, target, loader, device) -> float:
    target.eval()
    fooled = considered = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        with torch.no_grad():
            mask = _clean_mask(target, x, y)
        if mask.sum().item() == 0:
            continue
        x_adv = attack_fn(x, y)
        with torch.no_grad():
            pred = target(x_adv).argmax(dim=1)
        fooled += ((pred != y) & mask).sum().item()
        considered += mask.sum().item()
    return fooled / max(considered, 1)

