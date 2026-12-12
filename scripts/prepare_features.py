"""Prepare dual-view semantics and patch grounding with local encoder weights."""
import argparse
from _bootstrap import ROOT
from trisage.offline import prepare_features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", required=True, help="Item metadata JSONL; no interaction labels.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--llm-path", required=True)
    parser.add_argument("--text-encoder-path", required=True)
    parser.add_argument("--clip-path", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=22)
    args = parser.parse_args()
    path = prepare_features(args.items, args.output_dir, args.llm_path, args.text_encoder_path,
                            args.clip_path, args.device, args.seed)
    print(f"Aligned catalog features: {path}")


if __name__ == "__main__":
    main()
