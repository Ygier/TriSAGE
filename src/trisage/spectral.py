"""Centered GEN covariance and the protected/editable/null partition (Eqs. 4–6)."""

import torch
from torch import nn


class SpectralPartition(nn.Module):
    def __init__(self, gen, protected_dim, null_dim, gamma=1.0, scale_max=30.0, eps=1e-8):
        super().__init__()
        gen = torch.as_tensor(gen).detach().cpu().double()
        if gen.ndim != 2 or len(gen) < 2 or not torch.isfinite(gen).all():
            raise ValueError("GEN must be a finite [items, semantic_dim] matrix with at least two items.")
        if protected_dim < 0 or null_dim < 0 or protected_dim + null_dim >= gen.shape[1]:
            raise ValueError("The spectral partition must leave at least one editable direction.")
        if eps <= 0 or gamma < 0 or scale_max <= 0:
            raise ValueError("Invalid spectral scaling parameters.")
        mean = gen.mean(0)
        centered = gen - mean
        covariance = centered.T @ centered / (len(gen) - 1)
        basis, values, _ = torch.linalg.svd(covariance)
        self.protected_dim = int(protected_dim)
        self.null_dim = int(null_dim)
        stop = gen.shape[1] - null_dim
        self.register_buffer("mean", mean.float())
        self.register_buffer("basis", basis.float())
        self.register_buffer("spectrum", values.float())
        self.register_buffer("editable_basis", basis[:, protected_dim:stop].float())
        self.register_buffer("spectral_scale", ((values[protected_dim:stop] + eps) ** -gamma).clamp(0, scale_max).float())
        self.register_buffer("protected_scale", (values[:protected_dim] + eps).rsqrt().float())

    def editable(self, embeddings):
        return (embeddings - self.mean) @ self.editable_basis

    def protected(self, embeddings):
        return ((embeddings - self.mean) @ self.basis[:, :self.protected_dim]) * self.protected_scale
