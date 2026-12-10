"""Create the fixed validation split results/val_ids.json (run once; every experiment reuses the file).

400 train rows, stratified by skill, seed 42. Usage (from the repo root):
    python scripts/make_val_split.py [--train data/train.csv] [--out results/val_ids.json]
"""
import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

VAL_SIZE = 400
SEED = 42


def make_val_ids(train: pd.DataFrame, size: int = VAL_SIZE, seed: int = SEED) -> list[str]:
    """Sorted ids of a validation subset stratified by skill."""
    _, val = train_test_split(train, test_size=size, random_state=seed, stratify=train["skill"])
    return sorted(val["id"].tolist())


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train", type=Path, default=root / "data" / "train.csv")
    parser.add_argument("--out", type=Path, default=root / "results" / "val_ids.json")
    args = parser.parse_args()

    if args.out.exists():
        raise SystemExit(f"{args.out} already exists: the split is fixed, do not regenerate it")
    train = pd.read_csv(args.train, dtype={"id": str})
    val_ids = make_val_ids(train)
    per_skill = train[train["id"].isin(val_ids)]["skill"].value_counts()
    args.out.write_text(json.dumps(val_ids, indent=0) + "\n")
    print(f"{len(val_ids)} val ids -> {args.out} | rows per skill: min {per_skill.min()}, max {per_skill.max()}")


if __name__ == "__main__":
    main()
