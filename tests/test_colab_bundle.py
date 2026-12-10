import json
import sys
import zipfile
from io import StringIO
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "scripts"))

pytestmark = pytest.mark.skipif(not (ROOT / "data" / "train.csv").exists(), reason="needs data/train.csv")


def test_bundle_has_the_train_part_only(tmp_path):
    from make_colab_bundle import SRC_FILES, build

    info = build(tmp_path / "bundle.zip")
    with zipfile.ZipFile(tmp_path / "bundle.zip") as z:
        rows = pd.read_csv(StringIO(z.read("train_part.csv").decode()), dtype={"id": str})
        val_ids = set(map(str, json.loads(z.read("val_ids.json"))))
        names = set(z.namelist())
    assert len(rows) == info["train_part_rows"] == 1126 and len(val_ids) == 400
    assert not set(rows["id"]) & val_ids
    assert {f"src/{f}" for f in SRC_FILES} <= names and "BUNDLE.json" in names
