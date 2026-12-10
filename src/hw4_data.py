"""Competition data, the fixed validation split and submission files (shared by the notebooks)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

VAL_SIZE = 400


def load_data(data_dir) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """train, test, sample_submission with ids and answers as strings (ids like "008297" keep their zeros)."""
    data_dir = Path(data_dir)
    train = pd.read_csv(data_dir / "train.csv", dtype={"id": str, "answer": str})
    test = pd.read_csv(data_dir / "test.csv", dtype={"id": str})
    sample_sub = pd.read_csv(data_dir / "sample_submission.csv", dtype={"id": str})
    return train, test, sample_sub


def split_val(train: pd.DataFrame, val_ids_path, expected: int = VAL_SIZE) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(train part, val) by the committed results/val_ids.json. Val rows are never used for few-shot examples,
    teacher data or training."""
    val_ids = set(json.loads(Path(val_ids_path).read_text()))
    is_val = train["id"].isin(val_ids)
    if is_val.sum() != expected:
        raise ValueError(f"{is_val.sum()} val rows found, expected {expected}")
    return train[~is_val].copy(), train[is_val].copy()


def make_submission(sample_sub: pd.DataFrame, ids, answers) -> tuple[pd.DataFrame, int]:
    """(id,answer in sample_submission order, number of missing answers). Missing answers become "0"."""
    pred = pd.DataFrame({"id": list(ids), "answer": pd.Series(list(answers), dtype=object)})
    sub = sample_sub[["id"]].merge(pred, on="id", how="left")
    n_missing = int(sub["answer"].isna().sum())
    sub["answer"] = sub["answer"].fillna("0").astype(str)
    assert len(sub) == len(sample_sub) and sub["id"].is_unique
    assert (sub["id"].values == sample_sub["id"].values).all()
    assert not sub["answer"].str.contains(r"[ ,]").any(), "answers must be canonical (no spaces or commas)"
    return sub, n_missing
