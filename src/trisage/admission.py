"""Multiplicative direction-wise admission and residual landing (Eqs. 13–16)."""

import torch
from torch import nn
import torch.nn.functional as F

from .spectral import SpectralPartition


class TriSAGEEmbedding(nn.Module):
    """Embedding replacement: standardized protected coordinates + behavior slot.

    Item ID 0 is padding. Input tables contain real catalog items only, in the
    same order. External embeddings and the evidence descriptor stay frozen.
    """

    def __init__(self, gen, intent, evidence, evidence_valid=None, embedding_dim=64,
                 protected_dim=32, null_dim=32, adapter_hidden=128, dropout=0.1,
                 threshold=0.1, gamma=1.0, scale_max=30.0):
        super().__init__()
        gen = torch.as_tensor(gen).detach().cpu().float()
        intent = torch.as_tensor(intent).detach().cpu().float()
        evidence = torch.as_tensor(evidence).detach().cpu().float()
        if gen.shape != intent.shape or gen.ndim != 2 or evidence.shape != (len(gen), 9):
            raise ValueError("GEN, INT and nine-dimensional evidence must share a catalog order.")
        if not all(torch.isfinite(x).all() for x in (gen, intent, evidence)):
            raise ValueError("External features must be finite.")
        if not 0 <= protected_dim < embedding_dim or threshold < 0:
            raise ValueError("Invalid protected dimension or admission threshold.")
        if evidence_valid is None:
            evidence_valid = torch.ones(len(gen), dtype=torch.bool)
        evidence_valid = torch.as_tensor(evidence_valid, dtype=torch.bool).cpu()
        if evidence_valid.shape != (len(gen),):
            raise ValueError("evidence_valid must contain one flag per catalog item.")
        self.spectral = SpectralPartition(gen, protected_dim, null_dim, gamma, scale_max)
        self.embedding_dim = embedding_dim
        self.padding_idx = 0
        self.threshold = float(threshold)
        self.protected_dim = protected_dim
        editable_dim = self.spectral.editable_basis.shape[1]

        def padded(table):
            return torch.cat([torch.zeros((1,) + table.shape[1:], dtype=table.dtype), table], 0)

        self.register_buffer("protected_table", padded(self.spectral.protected(gen)))
        self.register_buffer("residual_table", padded(self.spectral.editable(intent) - self.spectral.editable(gen)))
        self.register_buffer("evidence_table", padded(evidence))
        self.register_buffer("evidence_valid", padded(evidence_valid))
        self.behavior = nn.Embedding(len(gen) + 1, embedding_dim - protected_dim, padding_idx=0)
        nn.init.normal_(self.behavior.weight, std=0.02)
        with torch.no_grad():
            self.behavior.weight[0].zero_()
        self.semantic_gate = nn.Linear(editable_dim, editable_dim)
        self.visual_gate = nn.Linear(9, editable_dim)
        self.landing = nn.Sequential(
            nn.Linear(editable_dim, adapter_hidden, bias=False), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(adapter_hidden, embedding_dim - protected_dim, bias=False),
        )
        nn.init.zeros_(self.landing[-1].weight)

    def details(self, item_ids):
        residual = F.embedding(item_ids, self.residual_table)
        evidence = F.embedding(item_ids, self.evidence_table)
        semantic_gate = self.semantic_gate(residual).sigmoid()
        visual_gate = self.visual_gate(evidence).sigmoid()
        coefficient = F.relu(self.spectral.spectral_scale * semantic_gate * visual_gate - self.threshold)
        valid = self.evidence_valid[item_ids].unsqueeze(-1)
        coefficient = coefficient * valid.to(coefficient.dtype)
        admitted = coefficient * residual
        protected = F.embedding(item_ids, self.protected_table)
        base = torch.cat([protected, self.behavior(item_ids)], -1)
        increment = torch.cat([torch.zeros_like(protected), self.landing(admitted)], -1)
        mask = (item_ids != 0).unsqueeze(-1)
        increment = increment * mask
        return {"base": base, "increment": increment, "enhanced": base + increment,
                "residual": residual, "coefficient": coefficient, "admitted": admitted}

    def forward(self, item_ids):
        return self.details(item_ids)["enhanced"]


def safety_regularization(increment, behavior, lambda_amp=1e-4, lambda_deco=1e-3):
    """Weighted amplitude and batch-wise dependence of landed increments.

    Eq. 16 gives mean squared amplitude and ||Delta.T H||_F^2. The weights
    allow the regularization strength to be selected on validation data.
    """
    if increment.ndim != 2 or increment.shape != behavior.shape or len(increment) == 0:
        raise ValueError("Safety regularization expects matching nonempty [batch, embedding_dim] tensors.")
    amplitude = increment.square().sum(-1).mean()
    dependence = (increment.T @ behavior).square().sum()
    return {"amplitude": amplitude, "dependence": dependence,
            "total": lambda_amp * amplitude + lambda_deco * dependence}
