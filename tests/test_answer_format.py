"""Tests for src/answer_format.py: exact form rewriting and skill rules fitted on train answers."""
import json
from pathlib import Path

import pandas as pd
import pytest

from answer_format import (answer_form, apply_form_rules, evaluate_form_rules, form_rules, form_shares,
                           statement_form, to_form)

ROOT = Path(__file__).resolve().parents[1]
TRAIN_CSV, VAL_IDS = ROOT / "data" / "train.csv", ROOT / "results" / "val_ids.json"


@pytest.mark.parametrize("answer, form", [("1220", "integer"), ("17.7", "decimal"), ("9/10", "fraction"),
                                          ("17,70", "decimal"), (None, None), ("немає", None)])
def test_answer_form(answer, form):
    assert answer_form(answer) == form


@pytest.mark.parametrize(
    "answer, form, expected",
    [
        ("1/4", "decimal", "0.25"),
        ("177/10", "decimal", "17.7"),
        ("-3/8", "decimal", "-0.375"),
        ("1/3", "decimal", "1/3"),        # non-terminating: stays a fraction
        ("0.25", "decimal", "0.25"),
        ("0.25", "fraction", "1/4"),
        ("2.5", "fraction", "5/2"),
        ("3/4", "fraction", "3/4"),
        ("12", "decimal", "12"),          # integers never change
        ("12", "fraction", "12"),
        ("1/4", None, "1/4"),             # no rule for the skill
        (None, "decimal", None),
    ],
)
def test_to_form(answer, form, expected):
    assert to_form(answer, form) == expected


def _train(rows):
    return pd.DataFrame(rows, columns=["skill", "answer"])


def test_form_rules_threshold_and_integers():
    train = _train([("D", "1.5")] * 19 + [("D", "2")] + [("F", "1/2")] * 6 + [("F", "3")] * 4 + [("I", "5")] * 5)
    assert form_rules(train) == {"D": "decimal"}                       # D: 95% decimal; F: 60% fraction
    assert form_rules(train, ignore_integers=True) == {"D": "decimal", "F": "fraction"}
    shares = form_shares(train)
    assert shares.loc["D", "decimal"] == 0.95 and shares.loc["F", "n"] == 10


def test_apply_and_evaluate_rules():
    res = pd.DataFrame({"skill": ["D", "D", "F", "X"], "answer": ["0.5", "0.2", "3/4", "1/4"],
                        "pred": ["1/2", "1/3", "0.75", "1/4"], "typical_errors": "[]"})
    res["correct"] = res["pred"] == res["answer"]
    rules = {"D": "decimal", "F": "fraction"}
    assert apply_form_rules(res["pred"], res["skill"], rules) == ["0.5", "1/3", "3/4", "1/4"]
    report = evaluate_form_rules(res, rules)
    assert report["val_acc_without"] == 0.25 and report["val_acc_with"] == 0.75
    assert (report["changed"], report["format_errors_before"], report["format_errors_fixed"],
            report["correct_broken"]) == (2, 2, 2, 0)


@pytest.mark.skipif(not TRAIN_CSV.exists(), reason="data/train.csv not downloaded")
@pytest.mark.parametrize("ignore_integers", [False, True])
def test_rules_from_train_never_change_a_train_gold_answer(ignore_integers):
    train = pd.read_csv(TRAIN_CSV, dtype={"id": str, "answer": str})
    train = train[~train["id"].isin(set(json.loads(VAL_IDS.read_text())))]  # fitted on non-val rows only
    rules = form_rules(train, ignore_integers=ignore_integers)
    assert rules  # at least one decimal skill
    rewritten = apply_form_rules(train["answer"], train["skill"], rules)
    assert (pd.Series(rewritten, index=train.index) == train["answer"]).all()


@pytest.mark.parametrize("statement, form", [
    ("Обчисли: 26,38 - 23,3", "decimal"),
    ("Запиши неправильний дріб 25/2 мішаним числом.", "fraction"),
    ("Скороти дріб 18 / 24.", "fraction"),
    ("Обчисли: 926 : 1000", "integer"),
    ("Знайди середнє арифметичне чисел 16, 18, 23, 21 і 7.", "integer"),  # list commas have a space
])
def test_statement_form(statement, form):
    assert statement_form(statement) == form


@pytest.mark.skipif(not TRAIN_CSV.exists(), reason="data/train.csv not downloaded")
def test_statement_form_rules_from_train():
    train = pd.read_csv(TRAIN_CSV, dtype={"id": str, "answer": str})
    train = train[~train["id"].isin(set(json.loads(VAL_IDS.read_text())))]
    train = train.assign(statement_form=train["statement"].map(statement_form))
    rules = form_rules(train, ignore_integers=True, key="statement_form")
    assert rules == {"decimal": "decimal", "fraction": "fraction", "integer": "fraction"}
    rewritten = apply_form_rules(train["answer"], train["statement_form"], rules)
    assert (pd.Series(rewritten, index=train.index) == train["answer"]).all()
    res = pd.DataFrame({"pred": ["0.926", "3.08"], "answer": ["463/500", "3.08"], "correct": [False, True],
                        "statement_form": ["integer", "decimal"], "typical_errors": ["[]", "[]"]})
    report = evaluate_form_rules(res, rules, key="statement_form")
    assert (report["val_acc_with"], report["format_errors_fixed"], report["correct_broken"]) == (1.0, 1, 0)
