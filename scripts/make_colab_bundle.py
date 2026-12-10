"""Build colab/bundle.zip for colab/03_teacher_colab.ipynb: the train part (no val rows) and the shared src modules.

    python scripts/make_colab_bundle.py [--out colab/bundle.zip]

The zip holds competition data, so it is gitignored: build it locally and upload it to Google Drive.
"""
import argparse
import io
import json
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))
from hw4_data import split_val  # noqa: E402

# teacher.py and what it imports (answer_format imports error_analysis), plus llm_runtime.looks_garbled
SRC_FILES = ["answer_utils.py", "answer_format.py", "error_analysis.py", "prompting.py", "tool_exec.py", "teacher.py",
             "llm_runtime.py"]


def train_part() -> tuple[pd.DataFrame, list[str]]:
    train = pd.read_csv(ROOT / "data" / "train.csv", dtype={"id": str, "answer": str}, keep_default_na=False)
    tr_df, val_df = split_val(train, ROOT / "results" / "val_ids.json")
    val_ids = json.loads((ROOT / "results" / "val_ids.json").read_text())
    assert not set(tr_df["id"]) & set(map(str, val_ids)), "a validation row is in the train part"
    assert len(tr_df) + len(val_df) == len(train)
    return tr_df, val_ids


def build(out: Path) -> dict:
    tr_df, val_ids = train_part()
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                            text=True).stdout.strip()
    info = {"built": time.strftime("%Y-%m-%d %H:%M"), "git_commit": commit, "train_part_rows": len(tr_df),
            "skills": int(tr_df["skill"].nunique()), "val_rows_excluded": len(val_ids),
            "files": ["train_part.csv", "val_ids.json", *[f"src/{f}" for f in SRC_FILES]]}
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        csv = io.StringIO()
        tr_df.to_csv(csv, index=False)
        z.writestr("train_part.csv", csv.getvalue())
        z.writestr("val_ids.json", json.dumps(val_ids))  # ids only: the notebook asserts none is in train_part.csv
        for name in SRC_FILES:
            z.write(ROOT / "src" / name, f"src/{name}")
        z.writestr("BUNDLE.json", json.dumps(info, indent=1))
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=ROOT / "colab" / "bundle.zip")
    args = parser.parse_args()
    info = build(args.out)
    print(f"wrote {args.out} ({args.out.stat().st_size // 1024} KB): {info['train_part_rows']} train-part rows, "
          f"{info['val_rows_excluded']} val rows excluded, commit {info['git_commit']}")


if __name__ == "__main__":
    main()
