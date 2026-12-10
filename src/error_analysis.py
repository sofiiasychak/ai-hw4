"""Error analysis of validation runs: summary metrics, per-skill accuracy, error categories, paired comparison.

Works on the per-row validation table every notebook saves (val_<tag>.csv): columns id, skill, answer (gold),
typical_errors, raw (model output), pred (canonical answer or empty), correct.
"""
from __future__ import annotations

import math
from fractions import Fraction

import pandas as pd

from answer_utils import parse_list

ANSWER_MARKER = "Відповідь"
STR_COLS = {"id": str, "answer": str, "pred": str}


def load_val_outputs(path) -> pd.DataFrame:
    """Read a saved val_<tag>.csv keeping ids and answers as strings (empty pred -> None)."""
    df = pd.read_csv(path, dtype=STR_COLS, keep_default_na=False)
    pred = df["pred"].astype(object)  # object dtype keeps None (pandas 3 string dtype would turn it into NaN)
    df["pred"] = pred.where(pred != "", None)
    df["correct"] = df["correct"].astype(str).str.lower().eq("true")
    return df


def _value(answer) -> Fraction | None:
    """Exact value of a canonical answer ('17.7', '9/10', '1220'), None if it is not a number."""
    try:
        return Fraction(str(answer))
    except (ValueError, ZeroDivisionError):
        return None


def categorize(row) -> str:
    """Why a prediction is wrong: no_answer, format (same value, other form), typical_error or other."""
    if row["correct"]:
        return "correct"
    if row["pred"] is None or (isinstance(row["pred"], float) and math.isnan(row["pred"])):
        return "no_answer"
    if _value(row["pred"]) is not None and _value(row["pred"]) == _value(row["answer"]):
        return "format"  # e.g. 0.5 for gold 1/2: right value, not the canonical form
    if row["pred"] in parse_list(row.get("typical_errors")):
        return "typical_error"
    return "other"


def add_categories(res: pd.DataFrame) -> pd.DataFrame:
    out = res.copy()
    out["category"] = out.apply(categorize, axis=1)
    return out


def typical_error_share(res: pd.DataFrame) -> float | None:
    """Share of wrong predictions that equal one of the dataset's typical errors for that problem."""
    wrong = res[~res["correct"]]
    if wrong.empty:
        return None
    hits = [p is not None and p in parse_list(e) for p, e in zip(wrong["pred"], wrong["typical_errors"])]
    return sum(hits) / len(hits)


def summarize(res: pd.DataFrame) -> dict:
    """Headline metrics of one validation run."""
    raw = res["raw"].fillna("").astype(str)
    return {"val_acc": round(float(res["correct"].mean()), 4), "n_val": int(len(res)),
            "no_answer_rate": round(float((~raw.str.contains(ANSWER_MARKER, case=False)).mean()), 4),
            "unparsed_rate": round(float(res["pred"].isna().mean()), 4),
            "typical_error_share": None if (share := typical_error_share(res)) is None else round(share, 3)}


def per_skill(res: pd.DataFrame) -> pd.DataFrame:
    """Accuracy and row count per skill, worst first (≈14 rows per skill: noisy, use for error analysis only)."""
    return (res.groupby("skill")["correct"].agg(acc="mean", n="count")
            .sort_values(["acc", "n"], ascending=[True, False]))


def worst_skills(res: pd.DataFrame, k: int = 5) -> pd.DataFrame:
    return per_skill(res).head(k)


def error_breakdown(res: pd.DataFrame) -> pd.Series:
    """Counts of the categories of wrong predictions."""
    cats = add_categories(res)["category"]
    return cats[cats != "correct"].value_counts()


def mcnemar_p(a_correct, b_correct) -> float:
    """Exact two-sided McNemar test on paired correctness of two runs over the same rows."""
    only_a = sum(bool(a) and not bool(b) for a, b in zip(a_correct, b_correct))
    only_b = sum(bool(b) and not bool(a) for a, b in zip(a_correct, b_correct))
    n = only_a + only_b
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def compare_runs(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    """Paired comparison of two validation runs (joined on id): accuracies, disagreements, McNemar p-value."""
    both = a[["id", "correct"]].merge(b[["id", "correct"]], on="id", suffixes=("_a", "_b"))
    ca, cb = both["correct_a"].astype(bool), both["correct_b"].astype(bool)
    return {"n": int(len(both)), "acc_a": round(float(ca.mean()), 4), "acc_b": round(float(cb.mean()), 4),
            "only_a": int((ca & ~cb).sum()), "only_b": int((cb & ~ca).sum()),
            "mcnemar_p": round(mcnemar_p(ca, cb), 4)}
