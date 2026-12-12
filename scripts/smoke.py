"""Generate disposable synthetic inputs and run CPU training with both backbones."""
import argparse
import csv
import json
from pathlib import Path
import tempfile

from _bootstrap import ROOT, load_config
import numpy as np
import torch
from trisage.evidence import patch_evidence
from trisage.training import run_training, seed_everything


def make_inputs(directory):
    seed_everything(22)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(22)
    n_items, dim = 32, 16
    gen = rng.normal(size=(n_items, dim)).astype("float32")
    intent = gen + rng.normal(scale=0.25, size=gen.shape).astype("float32")
    evidence = patch_evidence(torch.randn(n_items, 9, 8), torch.randn(n_items, 8), torch.randn(n_items, 8))
    np.savez_compressed(directory / "features.npz", item_ids=np.array([f"item-{i}" for i in range(n_items)]),
                        gen=gen, intent=intent, evidence=evidence.numpy(), evidence_valid=np.ones(n_items, dtype=bool))
    for split, count in [("train", 96), ("valid", 32), ("test", 32)]:
        with (directory / f"{split}.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["sample_id", "user_id", "item_id", "label", "history"])
            writer.writeheader()
            for index in range(count):
                item = int(rng.integers(n_items))
                history = [f"item-{int(x)}" for x in rng.integers(n_items, size=int(rng.integers(0, 6)))]
                writer.writerow({"sample_id": f"{split}-{index}", "user_id": f"user-{index % 8}",
                                 "item_id": f"item-{item}", "label": index % 2, "history": json.dumps(history)})
    return directory / "features.npz"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", help="An empty directory; default is a fresh system temporary directory.")
    args = parser.parse_args()
    output = Path(args.output_dir) if args.output_dir else Path(tempfile.mkdtemp(prefix="trisage-smoke-"))
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Use an empty output directory.")
    torch.set_num_threads(1)
    features = make_inputs(output / "inputs")
    reports = {}
    for backbone in ("din", "deepfm"):
        config = load_config(ROOT / "configs/smoke.yaml")
        config["backbone"]["backbone"] = backbone
        reports[backbone] = run_training(features, output / "inputs", config, output / backbone)
    print(f"Synthetic CPU verification completed. Artifacts: {output}")


if __name__ == "__main__":
    main()
