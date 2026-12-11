"""Error analysis of validation runs: summary metrics, per-skill accuracy, error categories, paired comparison.

Works on the per-row validation table every notebook saves (val_<tag>.csv): columns id, skill, answer (gold),
typical_errors, raw (model output), pred (canonical answer or empty), correct.
"""
from __future__ import annotations

import ast
import json
import math
import re
from fractions import Fraction

import pandas as pd

from answer_utils import normalize, parse_list

ANSWER_MARKER = "Відповідь"
# skills that are pure computation (by skill title): where executing model-written code should help most
ARITHMETIC_SKILLS = ("N-ADD-MULTI", "N-SUB-MULTI", "N-MUL-MULTI", "N-DIV-MULTI", "N-DIVREM", "N-ORDER", "N-POWER",
                     "D-ADD", "D-SUB", "D-MUL10")
STR_COLS = {"id": str, "answer": str, "pred": str}


def load_val_outputs(path, normalization: str = "off") -> pd.DataFrame:
    """Read a saved val_<tag>.csv keeping ids and answers as strings (empty pred -> None).

    With `normalization` (e.g. "statement"), pred/correct are the normalized columns pred_<n>/correct_<n>.
    """
    head = pd.read_csv(path, nrows=0).columns
    dtype = {**STR_COLS, **{c: str for c in head if c.startswith("pred_")}}
    df = pd.read_csv(path, dtype=dtype, keep_default_na=False)
    if normalization != "off":
        df["pred"], df["correct"] = df[f"pred_{normalization}"], df[f"correct_{normalization}"]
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


def matched_typical_error(pred, cell) -> dict | None:
    """The dataset's typical error ({id, value, explanation}) whose value equals the prediction, if any."""
    if pred is None or (isinstance(pred, float) and math.isnan(pred)):
        return None
    try:
        items = json.loads(cell) if isinstance(cell, str) else []
    except json.JSONDecodeError:
        return None
    for item in items if isinstance(items, list) else []:
        if isinstance(item, dict) and normalize(item.get("value")) == pred:
            return item
    return None


def top_misconceptions(res: pd.DataFrame, k: int = 5) -> pd.DataFrame:
    """Most frequent typical errors matched by wrong predictions: id, count, skills, one explanation."""
    wrong = res[~res["correct"].astype(bool)]
    rows = [(m["id"], skill, m.get("explanation", "")) for p, c, skill in
            zip(wrong["pred"], wrong["typical_errors"], wrong["skill"]) if (m := matched_typical_error(p, c))]
    if not rows:
        return pd.DataFrame(columns=["count", "skills", "explanation"])
    df = pd.DataFrame(rows, columns=["id", "skill", "explanation"])
    return (df.groupby("id").agg(count=("skill", "size"), skills=("skill", lambda s: ", ".join(sorted(set(s)))),
                                 explanation=("explanation", "first"))
            .sort_values("count", ascending=False).head(k))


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


# ---------------- wrong answers of the tool strategies (model-written Python) ----------------
TOOL_ERROR_CATEGORIES = ("program error/timeout", "answer form", "rounding", "number construction",
                         "reasoning/setup")
_COMMA_DECIMAL_RE = re.compile(r"(\d+),(\d+)")
_ROUNDING_WORDS = ("округл", "заокругл")
_ROUNDING_CODE_RE = re.compile(r"\.quantize\(|(?<![\w.])round\s*\(")  # calls, not the ROUND_HALF_UP import


def _code(raw) -> str:
    """The program(s) in a tool output (all fenced python blocks)."""
    from tool_exec import extract_code_blocks
    return "\n".join(extract_code_blocks(raw if isinstance(raw, str) else ""))


def number_construction_issue(code: str, statement: str) -> str | None:
    """How the program built the problem's numbers wrongly, if visibly: Decimal from a float, a comma decimal
    written as a tuple (17,7), or float arithmetic for a decimal statement. None if nothing is visible."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    uses_decimal = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "id", getattr(node.func, "attr", None)) == "Decimal":
            uses_decimal = True
            arg = node.args[0] if node.args else None
            if isinstance(arg, ast.Constant) and isinstance(arg.value, float):
                return "Decimal from a float literal"
            if isinstance(arg, ast.BinOp) or (isinstance(arg, ast.Call) and getattr(arg.func, "id", "") == "float"):
                return "Decimal from a float expression"
    for whole, frac in _COMMA_DECIMAL_RE.findall(statement):
        if re.search(rf"(?<![\w.'\"]){whole},\s*{frac}(?![\w'\"])", code):
            return "comma decimal read as two numbers"
    floats = [n for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, float)]
    if _COMMA_DECIMAL_RE.search(statement) and floats and not uses_decimal:
        return "float arithmetic for decimals"
    return None


def tool_error_category(row) -> str:
    """Why a tool-strategy answer is wrong (TOOL_ERROR_CATEGORIES), checked in that order; 'correct' if right.

    program error/timeout: the program gave no answer (crash, timeout, unsafe code, no block) and the fallback
    answer is wrong; answer form: right value, other written form; rounding: a rounding problem, or rounding code
    (a quantize or round() call) in a problem that asks for none; number construction: see
    number_construction_issue; reasoning/setup: the program ran and built its numbers plausibly, but computed the
    wrong thing.
    """
    if row["correct"]:
        return "correct"
    if row.get("source") in ("fallback", "none") or row["pred"] is None:
        return "program error/timeout"
    if _value(row["pred"]) is not None and _value(row["pred"]) == _value(row["answer"]):
        return "answer form"
    code = _code(row.get("raw"))
    if any(w in str(row["statement"]).lower() for w in _ROUNDING_WORDS) or _ROUNDING_CODE_RE.search(code):
        return "rounding"
    if number_construction_issue(code, str(row["statement"])):
        return "number construction"
    return "reasoning/setup"
