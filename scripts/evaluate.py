"""Evaluate a trained checkpoint with its original aligned feature catalog."""
import argparse
import json

from _bootstrap import ROOT
import torch
from torch.utils.data import DataLoader
from trisage.data import CTRDataset, load_features, read_splits
from trisage.training import evaluate, make_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--features", required=True)
    parser.add_argument("--splits", required=True)
    parser.add_argument("--split", choices=["valid", "test"], default="test")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    features = load_features(args.features)
    if features["item_ids"].tolist() != checkpoint["item_ids"]:
        raise ValueError("Evaluation catalog does not match the training item order.")
    config = checkpoint["config"]
    model = make_model(features, checkpoint["users"], config).to(args.device)
    model.load_state_dict(checkpoint["state_dict"])
    item_map = {item: i + 1 for i, item in enumerate(checkpoint["item_ids"])}
    rows = read_splits(args.splits)[args.split]
    dataset = CTRDataset(rows, item_map, checkpoint["users"], config["max_history"])
    loader = DataLoader(dataset, batch_size=config["training"]["batch_size"])
    print(json.dumps({"split": args.split, **evaluate(model, loader, args.device)}, indent=2))


if __name__ == "__main__":
    main()
