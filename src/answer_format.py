"""Answer-form normalization: rewrite the model's value in its skill's form."""
from __future__ import annotations

import re
from decimal import Decimal, localcontext
from fractions import Fraction

import pandas as pd

from answer_utils import is_correct, normalize
from error_analysis import categorize

FORMS = ("integer", "decimal", "fraction")
DECIMAL_RE = re.compile(r"\d,\d")     # 17,7
FRACTION_RE = re.compile(r"\d\s*/\s*\d")


def statement_form(statement: str) -> str:
    """Number notation of a statement: 'decimal', 'fraction' or 'integer'."""
    s = str(statement)
    return "decimal" if DECIMAL_RE.search(s) else "fraction" if FRACTION_RE.search(s) else "integer"


def answer_form(answer) -> str | None:
    """'integer', 'decimal' or 'fraction' of a canonical answer, else None."""
    a = normalize(answer)
    if a is None:
        return None
    return "fraction" if "/" in a else "decimal" if "." in a else "integer"


def form_shares(train: pd.DataFrame, ignore_integers: bool = False, key: str = "skill") -> pd.DataFrame:
    """Share of train answers in each form, per value of `key`."""
    forms = train["answer"].map(answer_form)
    if ignore_integers:
        train, forms = train[forms != "integer"], forms[forms != "integer"]
    table = pd.crosstab(train[key], forms).reindex(columns=list(FORMS), fill_value=0)
    n = table.sum(axis=1)
    return table.div(n, axis=0).assign(n=n)


def form_rules(train: pd.DataFrame, threshold: float = 0.95, ignore_integers: bool = False,
               key: str = "skill") -> dict[str, str]:
    """Key value -> form that at least `threshold` of its answers have."""
    shares = form_shares(train, ignore_integers, key)
    rules = {}
    for value, row in shares.iterrows():
        for form in ("decimal", "fraction"):
            if row[form] >= threshold:
                rules[value] = form
    return rules


def _terminates(denominator: int) -> bool:
    for p in (2, 5):
        while denominator % p == 0:
            denominator //= p
    return denominator == 1


def to_form(answer, form: str | None):
    """Rewrite a canonical answer in `form` when that is exact."""
    a = normalize(answer)
    if a is None or form not in ("decimal", "fraction"):
        return answer
    value = Fraction(a)
    if value.denominator == 1:
        return a
    if form == "decimal" and "/" in a and _terminates(value.denominator):
        with localcontext() as ctx:
            ctx.prec = 60
            decimal = Decimal(value.numerator) / Decimal(value.denominator)
        assert Fraction(decimal) == value
        return normalize(str(decimal))
    if form == "fraction" and "." in a:
        return f"{value.numerator}/{value.denominator}"
    return a


def apply_form_rules(preds, keys, rules: dict[str, str]) -> list:
    """Predictions rewritten in the form of their key."""
    return [to_form(p, rules.get(k)) if p is not None else None for p, k in zip(preds, keys)]


def evaluate_form_rules(res: pd.DataFrame, rules: dict[str, str], key: str = "skill") -> dict:
    """Validation accuracy with and without the rules."""
    new_pred = apply_form_rules(res["pred"], res[key], rules)
    new_correct = [is_correct(p, g) for p, g in zip(new_pred, res["answer"])]
    before = res.apply(categorize, axis=1)
    old_correct = res["correct"].astype(bool).tolist()
    return {"rules": rules,
            "val_acc_without": round(sum(old_correct) / len(res), 4),
            "val_acc_with": round(sum(new_correct) / len(res), 4),
            "changed": sum(n != o for n, o in zip(new_pred, res["pred"])),
            "format_errors_before": int((before == "format").sum()),
            "format_errors_fixed": sum(c == "format" and nc for c, nc in zip(before, new_correct)),
            "correct_broken": sum(o and not nc for o, nc in zip(old_correct, new_correct))}
