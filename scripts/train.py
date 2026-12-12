"""Train TriSAGE with supplied catalog features and benchmark splits."""
import argparse
from _bootstrap import ROOT, load_config
from trisage.training import run_training


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", required=True)
    parser.add_argument("--splits", required=True)
    parser.add_argument("--config", default=ROOT / "configs/paper.yaml")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    run_training(args.features, args.splits, load_config(args.config), args.output_dir, args.device)


if __name__ == "__main__":
    main()
