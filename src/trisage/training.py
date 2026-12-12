"""AdamW, cosine scheduling, validation selection and held-out evaluation."""

import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import log_loss, roc_auc_score
from torch.utils.data import DataLoader

from .admission import TriSAGEEmbedding, safety_regularization
from .data import CTRDataset, load_features, read_splits
from .models import CTRModel


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_model(features, users, config):
    embedding = TriSAGEEmbedding(features["gen"], features["intent"], features["evidence"],
                                features["evidence_valid"], **config["admission"])
    return CTRModel(embedding, len(users), **config["backbone"])


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    labels, scores = [], []
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        probability = model(batch)["logits"].sigmoid()
        scores.extend(probability.cpu().tolist())
        labels.extend(batch["label"].cpu().tolist())
    if len(set(labels)) != 2:
        raise ValueError("AUC evaluation requires both classes in each evaluation split.")
    return {"auc": float(roc_auc_score(labels, scores)), "logloss": float(log_loss(labels, scores, labels=[0, 1]))}


def run_training(features_path, split_dir, config, output_dir, device="cpu"):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if any(output_dir.iterdir()):
        raise ValueError("Use an empty output directory; previous results are preserved.")
    seed_everything(config["seed"])
    features = load_features(features_path)
    splits = read_splits(split_dir)
    items = {str(item): i + 1 for i, item in enumerate(features["item_ids"])}
    users = {name: i + 1 for i, name in enumerate(sorted({row["user_id"] for row in splits["train"]}))}
    datasets = {name: CTRDataset(rows, items, users, config["max_history"]) for name, rows in splits.items()}
    cfg = config["training"]
    if min(cfg["epochs"], cfg["batch_size"], cfg["patience"]) < 1 or min(cfg["lambda_amp"], cfg["lambda_deco"]) < 0:
        raise ValueError("Training sizes must be positive and safety weights must be nonnegative.")
    loaders = {name: DataLoader(dataset, batch_size=cfg["batch_size"], shuffle=name == "train") for name, dataset in datasets.items()}
    model = make_model(features, users, config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"])
    best, stale, history = -float("inf"), 0, []
    for epoch in range(cfg["epochs"]):
        model.train()
        total, seen = 0.0, 0
        for batch in loaders["train"]:
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad()
            result = model(batch)
            safety = safety_regularization(result["increment"], result["base"], cfg["lambda_amp"], cfg["lambda_deco"])
            loss = F.binary_cross_entropy_with_logits(result["logits"], batch["label"]) + safety["total"]
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total += float(loss.detach()) * len(batch["label"])
            seen += len(batch["label"])
        valid = evaluate(model, loaders["valid"], device)
        row = {"epoch": epoch + 1, "train_loss": total / seen, "valid": valid}
        history.append(row)
        print(json.dumps(row), flush=True)
        if valid["auc"] > best:
            best, stale = valid["auc"], 0
            torch.save({"state_dict": model.state_dict(), "config": config, "users": users,
                        "item_ids": features["item_ids"].tolist(), "best_epoch": epoch + 1}, output_dir / "model.pt")
        else:
            stale += 1
        scheduler.step()
        if stale >= cfg["patience"]:
            break
    checkpoint = torch.load(output_dir / "model.pt", map_location=device)
    model.load_state_dict(checkpoint["state_dict"])
    report = {"seed": config["seed"], "backbone": config["backbone"]["backbone"], "best_epoch": checkpoint["best_epoch"],
              "valid": evaluate(model, loaders["valid"], device), "test": evaluate(model, loaders["test"], device)}
    (output_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    (output_dir / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)
    return report
