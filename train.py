"""Training script for Drifting Generative Modeling (class-conditional).

Usage:
    python train.py --dataset mnist
    python train.py --dataset cifar10
"""

import argparse
import os
import time

import torch
import numpy as np
from torchvision import datasets, transforms

from config import get_mnist_config, get_cifar10_config, TrainConfig
from drifting import drifting_loss
from models import MNISTGenerator, CIFARGenerator
from utils import create_ema, ema_update, save_image_grid, save_checkpoint


def build_dataset(cfg: TrainConfig):
    if cfg.dataset == "mnist":
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ])
        ds = datasets.MNIST("data", train=True, download=True, transform=transform)
    elif cfg.dataset == "cifar10":
        transform = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ])
        ds = datasets.CIFAR10("data", train=True, download=True, transform=transform)
    else:
        raise ValueError(f"Unknown dataset: {cfg.dataset}")
    return ds


def preload_by_class(dataset, device):
    """Pre-load entire dataset into GPU tensors grouped by class.

    Returns:
        class_images: dict[int, Tensor(N_c, C, H, W)] on device
    """
    print("Pre-loading dataset into memory...")
    from torch.utils.data import DataLoader
    loader = DataLoader(dataset, batch_size=1024, num_workers=4, shuffle=False)
    all_images = []
    all_labels = []
    for imgs, lbls in loader:
        all_images.append(imgs)
        all_labels.append(lbls)
    all_images = torch.cat(all_images).to(device)  # (N, C, H, W)
    all_labels = torch.cat(all_labels).to(device)  # (N,)

    class_images = {}
    for c in range(all_labels.max().item() + 1):
        class_images[c] = all_images[all_labels == c]
    print(f"  Loaded {len(all_images)} images, "
          f"{len(class_images)} classes, on {device}")
    return class_images


def sample_class_balanced_batch(class_images, classes_per_batch,
                                samples_per_class):
    """Sample a balanced batch via tensor indexing (fast).

    Returns:
        images: (K*N, C, H, W)  already on device
        labels: (K*N,)          already on device
    """
    num_classes = len(class_images)
    chosen = torch.randperm(num_classes)[:classes_per_batch]
    batch_imgs = []
    batch_lbls = []
    for c in chosen.tolist():
        imgs = class_images[c]
        idx = torch.randint(0, imgs.size(0), (samples_per_class,))
        batch_imgs.append(imgs[idx])
        batch_lbls.append(torch.full((samples_per_class,), c,
                                     dtype=torch.long, device=imgs.device))
    return torch.cat(batch_imgs), torch.cat(batch_lbls)


def build_generator(cfg: TrainConfig, device: torch.device):
    if cfg.dataset == "mnist":
        gen = MNISTGenerator(z_dim=cfg.z_dim, ngf=cfg.ngf,
                             num_classes=cfg.num_classes).to(device)
    else:
        gen = CIFARGenerator(z_dim=cfg.z_dim, ngf=cfg.ngf,
                             num_classes=cfg.num_classes).to(device)
    return gen


def warmup_lr(optimizer, step: int, warmup_steps: int, target_lr: float):
    """Linear LR warmup."""
    if step < warmup_steps:
        lr = target_lr * (step + 1) / warmup_steps
        for pg in optimizer.param_groups:
            pg["lr"] = lr


def train(cfg: TrainConfig):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = cfg.classes_per_batch * cfg.samples_per_class
    print(f"Device: {device}")
    print(f"Dataset: {cfg.dataset}, epochs: {cfg.epochs}")
    print(f"Batch: {cfg.classes_per_batch} classes x {cfg.samples_per_class} "
          f"samples = {batch_size}")
    print(f"Temperatures: {cfg.temperatures}")

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    out_dir = os.path.join(cfg.output_dir, cfg.dataset)
    sample_dir = os.path.join(out_dir, "samples")
    os.makedirs(sample_dir, exist_ok=True)

    dataset = build_dataset(cfg)
    class_images = preload_by_class(dataset, device)

    # Steps per epoch: cover the dataset roughly once
    steps_per_epoch = len(dataset) // batch_size

    generator = build_generator(cfg, device)
    ema_gen = create_ema(generator)

    optimizer = torch.optim.AdamW(generator.parameters(), lr=cfg.lr,
                                  betas=(cfg.beta1, cfg.beta2),
                                  weight_decay=cfg.weight_decay)

    # Fixed noise + labels for tracking progress
    fixed_z = torch.randn(cfg.n_sample, cfg.z_dim, device=device)
    samples_per_class_viz = cfg.n_sample // cfg.num_classes
    fixed_labels = torch.arange(cfg.num_classes, device=device).repeat_interleave(
        samples_per_class_viz)
    if len(fixed_labels) < cfg.n_sample:
        extra = torch.randint(0, cfg.num_classes,
                              (cfg.n_sample - len(fixed_labels),), device=device)
        fixed_labels = torch.cat([fixed_labels, extra])

    global_step = 0

    for epoch in range(1, cfg.epochs + 1):
        generator.train()
        epoch_loss = 0.0
        t0 = time.time()

        diag_accum = {}
        for _ in range(steps_per_epoch):
            # Sample class-balanced batch
            real_images, real_labels = sample_class_balanced_batch(
                class_images, cfg.classes_per_batch,
                cfg.samples_per_class)

            # Generate with the same labels
            z = torch.randn(batch_size, cfg.z_dim, device=device)
            gen_labels = real_labels
            gen_images = generator(z, gen_labels)

            # Drifting loss (class-conditional)
            loss, diag = drifting_loss(
                gen_images, real_images, cfg.temperatures,
                gen_labels, real_labels,
                normalize_x=cfg.normalize_x,
                normalize_dist=cfg.normalize_dist,
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(generator.parameters(), cfg.grad_clip)
            warmup_lr(optimizer, global_step, cfg.warmup_steps, cfg.lr)
            optimizer.step()
            ema_update(ema_gen, generator, cfg.ema_decay)

            epoch_loss += loss.item()
            for k, v in diag.items():
                diag_accum[k] = diag_accum.get(k, 0.0) + v
            global_step += 1

        avg_loss = epoch_loss / steps_per_epoch
        cur_lr = optimizer.param_groups[0]["lr"]
        elapsed = time.time() - t0
        d = {k: v / steps_per_epoch for k, v in diag_accum.items()}
        print(f"Epoch {epoch:4d}/{cfg.epochs} | loss {avg_loss:.6f} | "
              f"lr {cur_lr:.2e} | {elapsed:.1f}s | step {global_step}")
        print(f"  V+ {d['v_plus_norm']:.4f} | V- {d['v_minus_norm']:.4f} | "
              f"V {d['V_norm']:.4f} | gen_std {d['gen_std']:.4f}")

        # Save sample grid
        if epoch % cfg.sample_every == 0 or epoch == 1:
            ema_gen.eval()
            with torch.no_grad():
                samples = ema_gen(fixed_z, fixed_labels)
            save_image_grid(samples, os.path.join(sample_dir, f"epoch_{epoch:04d}.png"))

        # Save checkpoint
        if epoch % cfg.save_every == 0 or epoch == cfg.epochs:
            save_checkpoint(
                os.path.join(out_dir, "ckpt.pt"),
                epoch, generator, ema_gen, optimizer, cfg,
            )


def main():
    parser = argparse.ArgumentParser(description="Train Drifting Generative Model")
    parser.add_argument("--dataset", type=str, default="mnist",
                        choices=["mnist", "cifar10"])
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--classes_per_batch", type=int, default=None)
    parser.add_argument("--samples_per_class", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--normalize_x", type=int, default=None,
                        help="Use extra x-axis softmax normalization (0 or 1)")
    parser.add_argument("--normalize_dist", type=int, default=None,
                        help="Normalize distances to avoid softmax underflow (0 or 1)")
    args = parser.parse_args()

    if args.dataset == "mnist":
        cfg = get_mnist_config()
    else:
        cfg = get_cifar10_config()

    for key in ["epochs", "classes_per_batch", "samples_per_class", "lr",
                "seed", "output_dir", "normalize_x", "normalize_dist"]:
        val = getattr(args, key)
        if val is not None:
            if key in ("normalize_x", "normalize_dist"):
                setattr(cfg, key, bool(val))
            else:
                setattr(cfg, key, val)

    train(cfg)


if __name__ == "__main__":
    main()
