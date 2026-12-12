"""Allow scripts to run directly from a source checkout."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def load_config(path):
    import yaml
    with Path(path).open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)
