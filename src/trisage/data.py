"""Aligned catalog features and explicitly supplied train/valid/test splits."""

import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def load_features(path):
    with np.load(path, allow_pickle=False) as archive:
        features = {key: archive[key].copy() for key in ("item_ids", "gen", "intent", "evidence", "evidence_valid")}
    ids = features["item_ids"].tolist()
    if not ids or not all(isinstance(x, str) and x for x in ids) or len(set(ids)) != len(ids):
        raise ValueError("item_ids must be unique nonempty strings.")
    n = len(ids)
    if features["gen"].ndim != 2 or len(features["gen"]) != n or features["gen"].shape != features["intent"].shape:
        raise ValueError("GEN/INT must match the catalog.")
    if features["evidence"].shape != (n, 9) or features["evidence_valid"].shape != (n,):
        raise ValueError("Evidence must have nine columns and one validity flag per item.")
    if features["evidence_valid"].dtype != np.bool_:
        raise ValueError("evidence_valid must be a Boolean array.")
    if not all(np.isfinite(features[key]).all() for key in ("gen", "intent", "evidence")):
        raise ValueError("Feature tables contain NaN or infinity.")
    return features


def read_splits(directory):
    splits, seen = {}, set()
    required = {"sample_id", "user_id", "item_id", "label", "history"}
    for name in ("train", "valid", "test"):
        with (Path(directory) / f"{name}.csv").open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if not required.issubset(reader.fieldnames or []):
                raise ValueError(f"{name}.csv must contain {sorted(required)}.")
            rows = list(reader)
        if not rows:
            raise ValueError(f"{name} must not be empty.")
        for row in rows:
            if not row["sample_id"] or row["sample_id"] in seen:
                raise ValueError("Sample IDs must be unique across all splits.")
            seen.add(row["sample_id"])
            if row["label"] not in {"0", "1"}:
                raise ValueError("Labels must be binary 0/1.")
            row["history"] = json.loads(row["history"])
            if not isinstance(row["history"], list) or not all(isinstance(x, (str, int)) for x in row["history"]):
                raise ValueError("history must be a JSON list of preceding item IDs.")
        splits[name] = rows
    return splits


class CTRDataset(Dataset):
    def __init__(self, rows, item_map, user_map, max_history=50):
        if max_history < 1:
            raise ValueError("max_history must be positive.")
        self.rows = rows
        self.users, self.items, self.histories, self.labels = [], [], [], []
        for row in rows:
            history = [str(x) for x in row["history"]][-max_history:]
            if row["item_id"] not in item_map or any(x not in item_map for x in history):
                raise ValueError("Candidate/history IDs missing from the aligned feature catalog.")
            self.users.append(user_map.get(row["user_id"], 0))
            self.items.append(item_map[row["item_id"]])
            self.histories.append([0] * (max_history - len(history)) + [item_map[x] for x in history])
            self.labels.append(int(row["label"]))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return {"user": torch.tensor(self.users[index]), "item": torch.tensor(self.items[index]),
                "history": torch.tensor(self.histories[index]), "label": torch.tensor(self.labels[index], dtype=torch.float32)}
