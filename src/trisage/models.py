"""DIN and DeepFM integration with the shared TriSAGE item embedding."""

import torch
from torch import nn


class CTRModel(nn.Module):
    def __init__(self, item_embedding, num_users, backbone="din", hidden_dim=128, dropout=0.1):
        super().__init__()
        if backbone not in {"din", "deepfm"}:
            raise ValueError("Choose din or deepfm.")
        self.item_embedding = item_embedding
        self.backbone = backbone
        dim = item_embedding.embedding_dim
        self.user = nn.Embedding(num_users + 1, dim, padding_idx=0)
        if backbone == "din":
            self.attention = nn.Sequential(nn.Linear(dim * 4, hidden_dim), nn.Sigmoid(), nn.Linear(hidden_dim, 1))
        self.mlp = nn.Sequential(nn.Linear(dim * 3, hidden_dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, 1))
        self.linear = nn.Linear(dim * 3, 1) if backbone == "deepfm" else None

    def forward(self, batch):
        candidate = self.item_embedding.details(batch["item"])
        query = candidate["enhanced"]
        history = self.item_embedding(batch["history"])
        mask = batch["history"] != 0
        if self.backbone == "din":
            tiled = query.unsqueeze(1).expand_as(history)
            score = self.attention(torch.cat([tiled, history, tiled - history, tiled * history], -1)).squeeze(-1)
            score = score.masked_fill(~mask, -1e4)
            weights = score.softmax(-1) * mask
            weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-8)
            interest = (history * weights.unsqueeze(-1)).sum(1)
        else:
            interest = (history * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
        fields = torch.stack([self.user(batch["user"]), query, interest], 1)
        flat = fields.flatten(1)
        logits = self.mlp(flat).squeeze(-1)
        if self.backbone == "deepfm":
            interaction = 0.5 * (fields.sum(1).square() - fields.square().sum(1)).sum(-1)
            logits = logits + interaction + self.linear(flat).squeeze(-1)
        return {"logits": logits, **candidate}
