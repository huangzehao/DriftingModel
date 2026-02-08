"""Hyperparameter configurations for Drifting Generative Modeling."""

from dataclasses import dataclass, field
from typing import List


@dataclass
class TrainConfig:
    dataset: str = "mnist"
    z_dim: int = 128
    ngf: int = 64
    classes_per_batch: int = 4
    samples_per_class: int = 128
    lr: float = 4e-4
    beta1: float = 0.9
    beta2: float = 0.95
    weight_decay: float = 0.01
    epochs: int = 100
    temperatures: List[float] = field(default_factory=lambda: [0.02, 0.05, 0.2])
    ema_decay: float = 0.999
    grad_clip: float = 1.0
    warmup_steps: int = 1000
    sample_every: int = 5       # epochs
    save_every: int = 10        # epochs
    n_sample: int = 64          # images per sample grid
    output_dir: str = "outputs"
    num_workers: int = 4
    num_classes: int = 10
    seed: int = 42
    normalize_x: bool = True
    normalize_dist: bool = True


def get_mnist_config(**overrides) -> TrainConfig:
    defaults = dict(
        dataset="mnist",
        ngf=64,
        classes_per_batch=4,
        samples_per_class=128,
        epochs=100,
        temperatures=[0.02, 0.05, 0.2],
    )
    defaults.update(overrides)
    return TrainConfig(**defaults)


def get_cifar10_config(**overrides) -> TrainConfig:
    defaults = dict(
        dataset="cifar10",
        ngf=128,
        classes_per_batch=4,
        samples_per_class=128,
        epochs=200,
        temperatures=[0.02, 0.05, 0.2],
    )
    defaults.update(overrides)
    return TrainConfig(**defaults)
