# Generative Modeling via Drifting

An unofficial implementation of [Generative Modeling via Drifting](https://arxiv.org/abs/2602.04770) — a generative paradigm that evolves the pushforward distribution at training time and achieves **one-step generation** at inference.

## Status
- Use simple DCGAN generators and pixel space drift for initial exploration.
- MNIST: working and produces diverse digits. (Need double check the implementation of feature normalization and drift normalization.)
- CIFAR-10: **not yet producing reasonable results** in this implementation. (I suspect the pixel space drift is insufficient for complex datasets; feature space drift may be necessary.)

## How it works

1. A generator maps noise `z ~ N(0, I)` to images `x = G(z)`
2. A drift field `V` is computed in feature space between generated and real samples (this implementation uses the pixel space):
   - **V+**: attraction toward real data
   - **V-**: repulsion from other generated samples
   - Kernel: `k(x, y) = exp(-||x - y|| / τ)`, averaged over multiple temperatures
3. The generator is trained with `MSE(x, stopgrad(x + V))` — gradients flow back through the generator only

No discriminator. No diffusion steps. One forward pass at inference.

## Network structure

This repo uses DCGAN-style class-conditional generators:

- **MNIST**: label embedding + linear projection to `ngf*4 x 7 x 7`, then two transposed conv blocks to `1 x 28 x 28`.
- **CIFAR-10**: label embedding + `z` reshaped to `z_dim x 1 x 1`, then four transposed conv blocks to `3 x 32 x 32`.

## Setup

```bash
pip install torch torchvision
```

## Training

```bash
# MNIST
python train.py --dataset mnist

# CIFAR-10
python train.py --dataset cifar10
```

Sample grids are saved to `outputs/<dataset>/samples/` during training. Checkpoints are saved to `outputs/<dataset>/ckpt.pt`.

## Generating samples

```bash
python sample.py --checkpoint outputs/mnist/ckpt.pt
python sample.py --checkpoint outputs/cifar10/ckpt.pt
```

## Sample Grids

**MNIST**

Generated:

![MNIST generated](examples/samples_mnist_gen.png)

GT:

![MNIST ground truth](examples/samples_mnist_gt.png)

**CIFAR-10**

Generated:

![CIFAR-10 generated](examples/samples_cifar10_gen.png)

GT:

![CIFAR-10 ground truth](examples/samples_cifar10_gt.png)

## Project structure

```
config.py           Hyperparameter configs
drifting.py         Drift field computation + loss
models/generator.py DCGAN-style generators (MNIST / CIFAR-10)
train.py            Training loop + CLI
sample.py           Generate from checkpoint
utils.py            EMA, checkpointing, image saving
```

## Configuration

|  | MNIST | CIFAR-10 |
|---|---|---|
| Generator | ngf=64 | ngf=128 |
| Temperatures | 0.02, 0.05, 0.2 | 0.02, 0.05, 0.2 |
| Batch size | 512 | 512 |
| Classes per batch | 4 | 4 |
| Samples per class | 128 | 128 |
| Epochs | 100 | 200 |
| LR | 2e-4 (AdamW) | 2e-4 (AdamW) |
| normalize_x | True | True |
| normalize_dist | True | True |
