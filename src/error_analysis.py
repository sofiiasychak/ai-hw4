"""Error analysis of validation runs: metrics, error categories, paired comparison."""
from __future__ import annotations

import ast
import json
import math
import re
from fractions import Fraction

import pandas as pd

from answer_utils import normalize, parse_list

ANSWER_MARKER = "Відповідь"
# pure computation skills
ARITHMETIC_SKILLS = ("N-ADD-MULTI", "N-SUB-MULTI", "N-MUL-MULTI", "N-DIV-MULTI", "N-DIVREM", "N-ORDER", "N-POWER",
                     "D-ADD", "D-SUB", "D-MUL10")
STR_COLS = {"id": str, "answer": str, "pred": str}


def load_val_outputs(path, normalization: str = "off") -> pd.DataFrame:
    """Read a saved val_<tag>.csv with ids and answers as strings."""
    head = pd.read_csv(path, nrows=0).columns
    dtype = {**STR_COLS, **{c: str for c in head if c.startswith("pred_")}}
    df = pd.read_csv(path, dtype=dtype, keep_default_na=False)
    if normalization != "off":
        df["pred"], df["correct"] = df[f"pred_{normalization}"], df[f"correct_{normalization}"]
    pred = df["pred"].astype(object)  # keeps None
    df["pred"] = pred.where(pred != "", None)
    df["correct"] = df["correct"].astype(str).str.lower().eq("true")
    return df


def _value(answer) -> Fraction | None:
    try:
        return Fraction(str(answer))
    except (ValueError, ZeroDivisionError):
        return None


def categorize(row) -> str:
    """Category of a prediction: correct, no_answer, format, typical_error or other."""
    if row["correct"]:
        return "correct"
    if row["pred"] is None or (isinstance(row["pred"], float) and math.isnan(row["pred"])):
        return "no_answer"
    if _value(row["pred"]) is not None and _value(row["pred"]) == _value(row["answer"]):
        return "format"  # 0.5 for 1/2
    if row["pred"] in parse_list(row.get("typical_errors")):
        return "typical_error"
    return "other"


def add_categories(res: pd.DataFrame) -> pd.DataFrame:
    out = res.copy()
    out["category"] = out.apply(categorize, axis=1)
    return out


def typical_error_share(res: pd.DataFrame) -> float | None:
    """Share of wrong predictions that equal a listed typical error."""
    wrong = res[~res["correct"]]
    if wrong.empty:
        return None
    hits = [p is not None and p in parse_list(e) for p, e in zip(wrong["pred"], wrong["typical_errors"])]
    return sum(hits) / len(hits)


def matched_typical_error(pred, cell) -> dict | None:
    """The listed typical error whose value equals the prediction, if any."""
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
    """Most frequent typical errors among the wrong predictions."""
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
    """Accuracy and row count per skill, worst first."""
    return (res.groupby("skill")["correct"].agg(acc="mean", n="count")
            .sort_values(["acc", "n"], ascending=[True, False]))


def worst_skills(res: pd.DataFrame, k: int = 5) -> pd.DataFrame:
    return per_skill(res).head(k)


def error_breakdown(res: pd.DataFrame) -> pd.Series:
    """Counts of the categories of wrong predictions."""
    cats = add_categories(res)["category"]
    return cats[cats != "correct"].value_counts()


def mcnemar_p(a_correct, b_correct) -> float:
    """Exact two-sided McNemar p-value on paired correctness."""
    only_a = sum(bool(a) and not bool(b) for a, b in zip(a_correct, b_correct))
    only_b = sum(bool(b) and not bool(a) for a, b in zip(a_correct, b_correct))
    n = only_a + only_b
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def compare_runs(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    """Paired comparison of two validation runs joined on id."""
    both = a[["id", "correct"]].merge(b[["id", "correct"]], on="id", suffixes=("_a", "_b"))
    ca, cb = both["correct_a"].astype(bool), both["correct_b"].astype(bool)
    return {"n": int(len(both)), "acc_a": round(float(ca.mean()), 4), "acc_b": round(float(cb.mean()), 4),
            "only_a": int((ca & ~cb).sum()), "only_b": int((cb & ~ca).sum()),
            "mcnemar_p": round(mcnemar_p(ca, cb), 4)}


# ---------------- tool strategy errors ----------------
TOOL_ERROR_CATEGORIES = ("program error/timeout", "answer form", "rounding", "number construction",
                         "reasoning/setup")
_COMMA_DECIMAL_RE = re.compile(r"(\d+),(\d+)")
_ROUNDING_WORDS = ("округл", "заокругл")
_ROUNDING_CODE_RE = re.compile(r"\.quantize\(|(?<![\w.])round\s*\(")


def _code(raw) -> str:
    from tool_exec import extract_code_blocks
    return "\n".join(extract_code_blocks(raw if isinstance(raw, str) else ""))


def number_construction_issue(code: str, statement: str) -> str | None:
    """How the program visibly misread the statement's numbers, or None."""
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
    """Why a tool answer is wrong, one of TOOL_ERROR_CATEGORIES."""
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
