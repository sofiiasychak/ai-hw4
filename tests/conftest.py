"""Make src/ importable in tests the same way notebooks import it on Kaggle (sys.path, no package install)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
