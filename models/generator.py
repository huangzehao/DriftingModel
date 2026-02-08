"""DCGAN-style class-conditional generators for MNIST and CIFAR-10."""

import torch
import torch.nn as nn


class MNISTGenerator(nn.Module):
    """Conditional generator: (z, label) -> 1x28x28 image in [-1, 1]."""

    def __init__(self, z_dim: int = 128, ngf: int = 64, num_classes: int = 10):
        super().__init__()
        self.z_dim = z_dim
        self.label_emb = nn.Embedding(num_classes, z_dim)
        # Project and reshape: z_combined -> (ngf*4) x 7 x 7
        self.project = nn.Sequential(
            nn.Linear(z_dim, ngf * 4 * 7 * 7),
            nn.BatchNorm1d(ngf * 4 * 7 * 7),
            nn.ReLU(True),
        )
        self.conv = nn.Sequential(
            # (ngf*4) x 7 x 7 -> (ngf*2) x 14 x 14
            nn.ConvTranspose2d(ngf * 4, ngf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 2),
            nn.ReLU(True),
            # (ngf*2) x 14 x 14 -> 1 x 28 x 28
            nn.ConvTranspose2d(ngf * 2, 1, 4, 2, 1, bias=False),
            nn.Tanh(),
        )

    def forward(self, z: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        emb = self.label_emb(labels)  # (N, z_dim)
        x = self.project(z + emb)
        x = x.view(z.size(0), -1, 7, 7)
        return self.conv(x)


class CIFARGenerator(nn.Module):
    """Conditional generator: (z, label) -> 3x32x32 image in [-1, 1]."""

    def __init__(self, z_dim: int = 128, ngf: int = 128, num_classes: int = 10):
        super().__init__()
        self.z_dim = z_dim
        self.label_emb = nn.Embedding(num_classes, z_dim)
        self.main = nn.Sequential(
            # z -> (ngf*8) x 4 x 4
            nn.ConvTranspose2d(z_dim, ngf * 8, 4, 1, 0, bias=False),
            nn.BatchNorm2d(ngf * 8),
            nn.ReLU(True),
            # -> (ngf*4) x 8 x 8
            nn.ConvTranspose2d(ngf * 8, ngf * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 4),
            nn.ReLU(True),
            # -> (ngf*2) x 16 x 16
            nn.ConvTranspose2d(ngf * 4, ngf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 2),
            nn.ReLU(True),
            # -> 3 x 32 x 32
            nn.ConvTranspose2d(ngf * 2, 3, 4, 2, 1, bias=False),
            nn.Tanh(),
        )

    def forward(self, z: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        emb = self.label_emb(labels)  # (N, z_dim)
        h = (z + emb).view(z.size(0), self.z_dim, 1, 1)
        return self.main(h)
