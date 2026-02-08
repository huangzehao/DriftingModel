"""Core drifting field computation and loss (class-conditional).

Implements the drifting field from "Generative Modeling via Drifting"
(arXiv 2602.04770), including the paper's Algorithm 2 normalization:
joint pos/neg softmax with an additional x-axis normalization.
Kernel: k(x, y) = exp(-||x - y|| / tau).

Following the paper: per class, Algorithm 1 runs independently.
  x     = generated samples for class c
  y_pos = real samples for class c
  y_neg = x (reuse generated as negatives)
"""

import torch
from typing import Optional


def _pairwise_distances(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Compute pairwise L2 distances between rows of a and b.

    Args:
        a: (N, D)
        b: (M, D)

    Returns:
        (N, M) distance matrix.
    """
    aa = (a * a).sum(dim=1, keepdim=True)  # (N, 1)
    bb = (b * b).sum(dim=1, keepdim=True)  # (M, 1)
    dist_sq = aa + bb.t() - 2.0 * a @ b.t()
    dist_sq = dist_sq.clamp(min=0.0)
    return dist_sq.sqrt()


def compute_V(x: torch.Tensor, y_pos: torch.Tensor, y_neg: torch.Tensor,
              tau: float,
              normalize_x: bool = True,
              normalize_dist: bool = True,
              dist_scale: Optional[torch.Tensor] = None,
              return_parts: bool = False):
    """Compute drifting field V for a single class (Algorithm 2 in paper).

    Implements the paper's joint normalization over pos+neg logits, with an
    additional softmax over the x-axis (normalize_x=True) and reweighting.

    Args:
        x:     (N, D) generated samples (the points being drifted).
        y_pos: (M, D) positive samples (real data, same class).
        y_neg: (K, D) negative samples (generated, same class; typically y_neg = x).
        tau:   temperature for the kernel.
        normalize_x: whether to apply the extra x-axis softmax normalization.
        normalize_dist: whether to normalize distances by a batch scale to
            avoid underflow (matches feature normalization in the paper).
        dist_scale: optional precomputed distance scale (scalar tensor).
        return_parts: if True, also return drift_pos and drift_neg.

    Returns:
        V: (N, D) drift vectors. If return_parts is True, returns (V, drift_pos, drift_neg).
    """
    # compute pairwise distances
    dist_pos = _pairwise_distances(x, y_pos)  # (N, M)
    dist_neg = _pairwise_distances(x, y_neg)  # (N, K)

    if normalize_dist:
        if dist_scale is None:
            # Compute mean distance over pos/neg pairs; exclude self in neg.
            dist_pos_sum = dist_pos.sum()
            dist_pos_cnt = dist_pos.numel()
            if y_neg is x:
                diag = dist_neg.diagonal()
                dist_neg_sum = dist_neg.sum() - diag.sum()
                dist_neg_cnt = dist_neg.numel() - diag.numel()
            else:
                dist_neg_sum = dist_neg.sum()
                dist_neg_cnt = dist_neg.numel()
            scale = (dist_pos_sum + dist_neg_sum) / max(dist_pos_cnt + dist_neg_cnt, 1)
            dist_scale = scale.detach()
        dist_scale = dist_scale.clamp(min=1e-6)
        dist_pos = dist_pos / dist_scale
        dist_neg = dist_neg / dist_scale

    # ignore self (if y_neg is x)
    if y_neg is x:
        self_mask = torch.eye(x.size(0), device=x.device).bool()
        dist_neg = dist_neg.masked_fill(self_mask, 1e6)

    # compute logits and concatenate for joint normalization
    logit_pos = -dist_pos / tau
    logit_neg = -dist_neg / tau
    logit = torch.cat([logit_pos, logit_neg], dim=1)  # (N, M+K)

    # normalize along y-sample axis (and optionally x-sample axis)
    A_row = torch.softmax(logit, dim=-1)
    if normalize_x:
        A_col = torch.softmax(logit, dim=-2)
        A = torch.sqrt(A_row * A_col)
    else:
        A = A_row

    # split back to pos/neg
    A_pos, A_neg = torch.split(A, [y_pos.size(0), y_neg.size(0)], dim=1)

    # compute weights with cross-normalization
    W_pos = A_pos * A_neg.sum(dim=1, keepdim=True)
    W_neg = A_neg * A_pos.sum(dim=1, keepdim=True)

    drift_pos = W_pos @ y_pos
    drift_neg = W_neg @ y_neg
    V = drift_pos - drift_neg

    if return_parts:
        return V, drift_pos, drift_neg
    return V


def compute_V_multi_temp(x: torch.Tensor, y_pos: torch.Tensor,
                         y_neg: torch.Tensor,
                         temperatures: list,
                         normalize_x: bool = True,
                         normalize_dist: bool = True,
                         return_parts: bool = False):
    """Aggregate drift field over multiple temperatures (sum over tau)."""
    V = torch.zeros_like(x)
    if return_parts:
        drift_pos = torch.zeros_like(x)
        drift_neg = torch.zeros_like(x)
        for tau in temperatures:
            V_tau, dp, dn = compute_V(
                x, y_pos, y_neg, tau,
                normalize_x=normalize_x,
                normalize_dist=normalize_dist,
                return_parts=True,
            )
            V = V + V_tau
            drift_pos = drift_pos + dp
            drift_neg = drift_neg + dn
        return V, drift_pos, drift_neg

    for tau in temperatures:
        V = V + compute_V(
            x, y_pos, y_neg, tau,
            normalize_x=normalize_x,
            normalize_dist=normalize_dist,
        )
    return V


def drifting_loss(gen_images: torch.Tensor, real_images: torch.Tensor,
                  temperatures: list, gen_labels: torch.Tensor,
                  real_labels: torch.Tensor,
                  normalize_x: bool = True,
                  normalize_dist: bool = True):
    """Compute the class-conditional drifting loss.

    Per-class independent computation following the paper:
    for each class c, run compute_V with:
        x     = gen samples of class c
        y_pos = real samples of class c
        y_neg = x  (reuse generated as negatives)

    Loss = MSE(x_flat, stopgrad(x_flat + V))

    Returns:
        (loss, diagnostics) where diagnostics is a dict with norms.
    """
    gen_flat = gen_images.flatten(1)    # (N, D)
    real_flat = real_images.flatten(1)  # (M, D)

    with torch.no_grad():
        V = torch.zeros_like(gen_flat)
        attract_total = torch.zeros_like(gen_flat)
        repel_total = torch.zeros_like(gen_flat)
        for c in gen_labels.unique():
            gen_mask = (gen_labels == c)
            real_mask = (real_labels == c)
            x = gen_flat[gen_mask]
            y_pos = real_flat[real_mask]
            y_neg = x
            if x.numel() == 0 or y_pos.numel() == 0:
                continue

            V_c, drift_pos, drift_neg = compute_V_multi_temp(
                x, y_pos, y_neg, temperatures,
                normalize_x=normalize_x, normalize_dist=normalize_dist,
                return_parts=True,
            )
            V[gen_mask] = V_c
            attract_total[gen_mask] = drift_pos
            repel_total[gen_mask] = drift_neg

        target = gen_flat.detach() + V

    loss = torch.nn.functional.mse_loss(gen_flat, target)

    diagnostics = {
        "v_plus_norm": attract_total.norm(dim=1).mean().item(),
        "v_minus_norm": repel_total.norm(dim=1).mean().item(),
        "V_norm": V.norm(dim=1).mean().item(),
        "gen_std": gen_flat.std(dim=0).mean().item(),
    }
    return loss, diagnostics
