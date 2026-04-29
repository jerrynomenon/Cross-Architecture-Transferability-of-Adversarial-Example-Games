from __future__ import annotations

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from .config import Config


def make_loaders(cfg: Config, train: bool = True, batch_size: int | None = None):
    if cfg.dataset == "mnist":
        transform_train = transforms.Compose([transforms.Pad(2, fill=0), transforms.ToTensor()])
        transform_test = transforms.Compose([transforms.Pad(2, fill=0), transforms.ToTensor()])
        ds_train = datasets.MNIST(cfg.data_root, train=True, download=True, transform=transform_train)
        ds_test = datasets.MNIST(cfg.data_root, train=False, download=True, transform=transform_test)
    elif cfg.dataset == "cifar10":
        train_aug = [transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip()]
        if cfg.strong_aug:
            train_aug.append(transforms.RandAugment(num_ops=cfg.randaug_n, magnitude=cfg.randaug_m))
        train_aug.append(transforms.ToTensor())
        ds_train = datasets.CIFAR10(
            cfg.data_root, train=True, download=True, transform=transforms.Compose(train_aug)
        )
        ds_test = datasets.CIFAR10(
            cfg.data_root, train=False, download=True, transform=transforms.ToTensor()
        )
    else:
        raise ValueError(cfg.dataset)

    train_loader = DataLoader(
        ds_train,
        batch_size=batch_size or cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=cfg.num_workers > 0,
    )
    test_loader = DataLoader(
        ds_test,
        batch_size=cfg.eval_batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=cfg.num_workers > 0,
    )
    return train_loader, test_loader
