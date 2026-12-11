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


def check_submission(sub: pd.DataFrame, sample_sub: pd.DataFrame) -> dict:
    """Checks before a submission file is written (AssertionError otherwise): columns id,answer; one row per sample
    id, unique, in sample_submission order; every answer canonical (answer_utils.normalize leaves it unchanged:
    1220, 17.7, 9/10)."""
    from answer_utils import normalize

    assert list(sub.columns) == ["id", "answer"], f"columns {list(sub.columns)}"
    assert len(sub) == len(sample_sub), f"{len(sub)} rows, expected {len(sample_sub)}"
    assert sub["id"].is_unique, f"{int(sub['id'].duplicated().sum())} duplicate ids"
    assert (sub["id"].astype(str).values == sample_sub["id"].astype(str).values).all(), "not in sample order"
    bad = [a for a in sub["answer"] if not isinstance(a, str) or normalize(a) != a]
    assert not bad, f"{len(bad)} answers not canonical, e.g. {bad[:3]}"
    forms = sub["answer"].map(lambda a: "fraction" if "/" in a else "decimal" if "." in a else "integer")
    return {"rows": len(sub), "unique_ids": True, "sample_order": True, "canonical": True,
            "forms": forms.value_counts().to_dict()}
