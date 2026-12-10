"""Answer-form normalization: write the model's value in the form a skill uses (normalization, not solving).

The value always comes from the model; only its written form may change, and only exactly:
a terminating fraction becomes a decimal (1/4 -> 0.25) in decimal skills, a decimal becomes a fraction in lowest
terms (0.25 -> 1/4) in fraction skills; integers and non-terminating fractions are never touched.

Which skills are "decimal" or "fraction" skills is decided from TRAIN answers only (never validation rows):
a skill gets a rule when at least `threshold` of its train answers have that form.
"""
from __future__ import annotations

from decimal import Decimal, localcontext
from fractions import Fraction

import pandas as pd

from answer_utils import is_correct, normalize
from error_analysis import categorize

FORMS = ("integer", "decimal", "fraction")


def answer_form(answer) -> str | None:
    """'integer', 'decimal' or 'fraction' of a canonical answer; None if there is no number."""
    a = normalize(answer)
    if a is None:
        return None
    return "fraction" if "/" in a else "decimal" if "." in a else "integer"


def form_shares(train: pd.DataFrame, ignore_integers: bool = False) -> pd.DataFrame:
    """Per skill: share of train answers in each form and n.

    With ignore_integers the shares are over non-integer answers only (integers look the same in every form).
    """
    forms = train["answer"].map(answer_form)
    if ignore_integers:
        train, forms = train[forms != "integer"], forms[forms != "integer"]
    table = pd.crosstab(train["skill"], forms).reindex(columns=list(FORMS), fill_value=0)
    n = table.sum(axis=1)
    return table.div(n, axis=0).assign(n=n)


def form_rules(train: pd.DataFrame, threshold: float = 0.95, ignore_integers: bool = False) -> dict[str, str]:
    """skill -> 'decimal' or 'fraction' for skills whose train answers are at least `threshold` in that form."""
    shares = form_shares(train, ignore_integers)
    rules = {}
    for skill, row in shares.iterrows():
        for form in ("decimal", "fraction"):
            if row[form] >= threshold:
                rules[skill] = form
    return rules


def _terminates(denominator: int) -> bool:
    for p in (2, 5):
        while denominator % p == 0:
            denominator //= p
    return denominator == 1


def to_form(answer, form: str | None):
    """Rewrite a canonical answer in `form` when that is exact; otherwise return it unchanged."""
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


def apply_form_rules(preds, skills, rules: dict[str, str]) -> list:
    """Predictions rewritten in their skill's form (skills without a rule are left as they are)."""
    return [to_form(p, rules.get(s)) if p is not None else None for p, s in zip(preds, skills)]


def evaluate_form_rules(res: pd.DataFrame, rules: dict[str, str]) -> dict:
    """Validation accuracy without/with the rules, and how many 'format' errors they fix or correct answers break."""
    new_pred = apply_form_rules(res["pred"], res["skill"], rules)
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
