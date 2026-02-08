"""Generate class-conditional samples and GT comparison from a trained checkpoint.

Usage:
    python sample.py --checkpoint outputs/mnist/ckpt.pt
    python sample.py --checkpoint outputs/cifar10/ckpt.pt --cols 10
"""

import argparse

import numpy as np
import torch
from torchvision import datasets, transforms

from config import TrainConfig
from models import MNISTGenerator, CIFARGenerator
from utils import save_image_grid


def load_gt_grid(dataset_name, num_classes, cols):
    """Load real images: cols samples per class, sorted by class."""
    if dataset_name == "mnist":
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ])
        ds = datasets.MNIST("data", train=True, download=True, transform=transform)
    else:
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ])
        ds = datasets.CIFAR10("data", train=True, download=True, transform=transform)

    targets = np.array(ds.targets)
    images = []
    for c in range(num_classes):
        indices = np.where(targets == c)[0]
        chosen = np.random.choice(indices, cols, replace=False)
        for idx in chosen:
            img, _ = ds[idx]
            images.append(img)
    return torch.stack(images)


def main():
    parser = argparse.ArgumentParser(description="Generate samples from checkpoint")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--cols", type=int, default=10,
                        help="Samples per class (columns in grid)")
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)

    cfg = ckpt.get("config", None)
    if cfg is None:
        raise RuntimeError("Checkpoint does not contain config. "
                           "Cannot determine dataset/architecture.")

    if cfg.dataset == "mnist":
        gen = MNISTGenerator(z_dim=cfg.z_dim, ngf=cfg.ngf,
                             num_classes=cfg.num_classes).to(device)
    else:
        gen = CIFARGenerator(z_dim=cfg.z_dim, ngf=cfg.ngf,
                             num_classes=cfg.num_classes).to(device)

    gen.load_state_dict(ckpt["ema_generator"])
    gen.eval()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Generated: 10 rows x cols
    n_total = cfg.num_classes * args.cols
    z = torch.randn(n_total, cfg.z_dim, device=device)
    labels = torch.arange(cfg.num_classes, device=device).repeat_interleave(args.cols)

    with torch.no_grad():
        gen_images = gen(z, labels)

    # GT: 10 rows x cols
    gt_images = load_gt_grid(cfg.dataset, cfg.num_classes, args.cols).to(device)

    # Save both
    base = args.output or f"samples_{cfg.dataset}.png"
    name, ext = base.rsplit(".", 1) if "." in base else (base, "png")

    gen_path = f"{name}_gen.{ext}"
    gt_path = f"{name}_gt.{ext}"

    save_image_grid(gen_images, gen_path, nrow=args.cols)
    save_image_grid(gt_images, gt_path, nrow=args.cols)

    print(f"Generated: {gen_path}")
    print(f"GT:        {gt_path}")


if __name__ == "__main__":
    main()
