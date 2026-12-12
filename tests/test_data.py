import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from trisage.data import CTRDataset, load_features, read_splits
from trisage.offline import build_view_messages, parse_views


class DataTests(unittest.TestCase):
    def test_metadata_allowlist_preserves_titles_without_current_targets(self):
        item = {"title": "Independent Record Label", "category": "music", "label": 1, "rating": 5,
                "user_history": "PRIVATE_HISTORY"}
        prompt = build_view_messages(item)[1]["content"]
        self.assertEqual(json.loads(prompt), {"title": item["title"], "category": "music"})

    def test_dual_view_generation_requires_both_nonempty_views(self):
        self.assertEqual(parse_views("<GEN>Identity.</GEN><INT>Appeal.</INT>"), {"GEN": "Identity.", "INT": "Appeal."})
        for text in ("<GEN>Identity.</GEN>", "<GEN></GEN><INT>Appeal.</INT>"):
            with self.assertRaises(ValueError):
                parse_views(text)

    def test_history_padding_unknown_users_and_catalog_alignment(self):
        row = {"user_id": "unseen", "item_id": "a", "label": "1", "history": ["b", "a", "b"]}
        dataset = CTRDataset([row], {"a": 1, "b": 2}, {}, max_history=2)
        self.assertEqual(dataset[0]["user"].item(), 0)
        self.assertEqual(dataset[0]["history"].tolist(), [1, 2])
        with self.assertRaises(ValueError):
            CTRDataset([{**row, "history": ["missing"]}], {"a": 1, "b": 2}, {})

    def test_feature_catalog_rejects_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "features.npz"
            np.savez(path, item_ids=np.array(["a", "a"]), gen=np.ones((2, 4)), intent=np.ones((2, 4)),
                     evidence=np.zeros((2, 9)), evidence_valid=np.ones(2, dtype=bool))
            with self.assertRaises(ValueError):
                load_features(path)

    def test_split_sample_overlap_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            for split in ("train", "valid", "test"):
                with (Path(tmp) / f"{split}.csv").open("w", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=["sample_id", "user_id", "item_id", "label", "history"])
                    writer.writeheader()
                    writer.writerow({"sample_id": "same", "user_id": "u", "item_id": "a", "label": 1, "history": "[]"})
            with self.assertRaises(ValueError):
                read_splits(tmp)


if __name__ == "__main__":
    unittest.main()
