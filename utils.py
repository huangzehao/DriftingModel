"""Utilities: EMA, image grid saving, checkpointing."""

import copy
import os
from typing import Optional

import torch
import torch.nn as nn
from torchvision.utils import save_image


@torch.no_grad()
def ema_update(ema_model: nn.Module, model: nn.Module, decay: float = 0.999):
    """Exponential moving average update of model weights."""
    for ema_p, p in zip(ema_model.parameters(), model.parameters()):
        ema_p.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
    for ema_b, b in zip(ema_model.buffers(), model.buffers()):
        ema_b.data.copy_(b.data)


def create_ema(model: nn.Module) -> nn.Module:
    """Create an EMA copy of a model."""
    ema = copy.deepcopy(model)
    ema.eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    return ema


def save_image_grid(images: torch.Tensor, path: str, nrow: int = 8):
    """Save a batch of images as a grid, rescaling from [-1,1] to [0,1]."""
    dirname = os.path.dirname(path)
    if dirname:
        os.makedirs(dirname, exist_ok=True)
    save_image(images * 0.5 + 0.5, path, nrow=nrow, padding=2)


def save_checkpoint(path: str, epoch: int, generator: nn.Module,
                    ema_generator: nn.Module, optimizer: torch.optim.Optimizer,
                    config):
    """Save training checkpoint."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        "epoch": epoch,
        "generator": generator.state_dict(),
        "ema_generator": ema_generator.state_dict(),
        "optimizer": optimizer.state_dict(),
        "config": config,
    }, path)


def load_checkpoint(path: str, generator: nn.Module,
                    ema_generator: Optional[nn.Module] = None,
                    optimizer: Optional[torch.optim.Optimizer] = None):
    """Load training checkpoint. Returns the epoch number."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    generator.load_state_dict(ckpt["generator"])
    if ema_generator is not None and "ema_generator" in ckpt:
        ema_generator.load_state_dict(ckpt["ema_generator"])
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    return ckpt.get("epoch", 0), ckpt.get("config", None)
