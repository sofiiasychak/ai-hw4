"""Tests for src/error_analysis.py on a small synthetic validation table."""
import json

import pandas as pd
import pytest

from error_analysis import (add_categories, compare_runs, error_breakdown, load_val_outputs, matched_typical_error,
                            mcnemar_p, per_skill, summarize, top_misconceptions, typical_error_share, worst_skills)

ERRS = json.dumps([{"id": "e1", "value": "12", "explanation": "..."}])


@pytest.fixture
def res():
    rows = [  # id, skill, gold, pred, raw
        ("a", "s1", "17.7", "17.7", "... Відповідь: 17,7"),
        ("b", "s1", "1/2", "0.5", "... Відповідь: 0,5"),      # right value, wrong form
        ("c", "s2", "10", "12", "... Відповідь: 12"),          # typical error
        ("d", "s2", "10", None, "обірваний текст"),             # no answer line
        ("e", "s2", "7", "8", "... Відповідь: 8"),             # other
        ("f", "s3", "3", "3", "... Відповідь: 3"),
    ]
    df = pd.DataFrame(rows, columns=["id", "skill", "answer", "pred", "raw"])
    df["typical_errors"] = ERRS
    df["correct"] = df["pred"] == df["answer"]
    return df


def test_categories(res):
    cats = add_categories(res).set_index("id")["category"].to_dict()
    assert cats == {"a": "correct", "b": "format", "c": "typical_error", "d": "no_answer", "e": "other",
                    "f": "correct"}
    assert error_breakdown(res).to_dict() == {"format": 1, "typical_error": 1, "no_answer": 1, "other": 1}


def test_summary(res):
    s = summarize(res)
    assert s["val_acc"] == round(2 / 6, 4) and s["n_val"] == 6
    assert s["no_answer_rate"] == round(1 / 6, 4) and s["unparsed_rate"] == round(1 / 6, 4)
    assert s["typical_error_share"] == 0.25 == round(typical_error_share(res), 3)


def test_per_skill_worst_first(res):
    table = per_skill(res)
    assert list(table.index) == ["s2", "s1", "s3"]
    assert table.loc["s2", "acc"] == 0 and table.loc["s2", "n"] == 3
    assert list(worst_skills(res, k=2).index) == ["s2", "s1"]


def test_mcnemar():
    assert mcnemar_p([1] * 10, [0] * 10) == pytest.approx(2 / 1024)
    assert mcnemar_p([1, 0], [0, 1]) == 1.0
    assert mcnemar_p([1, 1], [1, 1]) == 1.0


def test_compare_runs(res):
    other = res.copy()
    other["correct"] = [True, True, True, False, False, False]
    cmp = compare_runs(res, other)
    assert (cmp["only_a"], cmp["only_b"], cmp["n"]) == (1, 2, 6)


def test_load_val_outputs_roundtrip(res, tmp_path):
    path = tmp_path / "val_x.csv"
    res.assign(id=["007", "b", "c", "d", "e", "f"]).to_csv(path, index=False)
    back = load_val_outputs(path)
    assert back["id"].iloc[0] == "007" and back["pred"].iloc[3] is None
    assert back["correct"].tolist() == res["correct"].tolist()
    assert summarize(back) == summarize(res)


def test_matched_typical_error():
    assert matched_typical_error("12", ERRS)["id"] == "e1"
    assert matched_typical_error("12.0", ERRS) is None      # predictions are canonical already
    assert matched_typical_error(None, ERRS) is None
    assert matched_typical_error("12", "not json") is None


def test_top_misconceptions(res):
    top = top_misconceptions(res)
    assert top.index.tolist() == ["e1"] and top.loc["e1", "count"] == 1 and top.loc["e1", "skills"] == "s2"
    assert top_misconceptions(res[res["id"] == "a"]).empty


def test_load_val_outputs_normalized_view(tmp_path):
    path = tmp_path / "val_x.csv"
    pd.DataFrame({"id": ["1", "2"], "answer": ["1220", "463/500"], "pred": ["1220.0", "0.926"],
                  "correct": [True, False], "pred_statement": ["1220", "463/500"],
                  "correct_statement": [True, True]}).to_csv(path, index=False)
    assert load_val_outputs(path)["pred"].tolist() == ["1220.0", "0.926"]
    view = load_val_outputs(path, "statement")
    assert view["pred"].tolist() == ["1220", "463/500"] and view["correct"].all()


def test_number_construction_issue():
    from error_analysis import number_construction_issue

    st = "Обчисли: 17,7 - 2,35"
    assert number_construction_issue("from decimal import Decimal\nanswer = Decimal(17.7) - Decimal('2.35')", st) \
        == "Decimal from a float literal"
    assert number_construction_issue("a = 17,7\nanswer = a", st) == "comma decimal read as two numbers"
    assert number_construction_issue("answer = 17.7 - 2.35", st) == "float arithmetic for decimals"
    assert number_construction_issue("from decimal import Decimal\nanswer = Decimal('17.7') - Decimal('2.35')", st) \
        is None
    assert number_construction_issue("answer = 12 * 3", "Обчисли: 12 · 3") is None


def test_tool_error_category():
    from error_analysis import tool_error_category

    base = {"statement": "Обчисли: 17,7 - 2,35", "answer": "15.35", "correct": False, "source": "code",
            "raw": "```python\nanswer = 17.7 - 2.35\nprint(answer)\n```\nВідповідь: 15.35"}
    assert tool_error_category({**base, "correct": True, "pred": "15.35"}) == "correct"
    assert tool_error_category({**base, "source": "fallback", "pred": "15"}) == "program error/timeout"
    assert tool_error_category({**base, "pred": "307/20"}) == "answer form"
    assert tool_error_category({**base, "pred": "15.3"}) == "number construction"
    assert tool_error_category({**base, "statement": "Округли 4567 до сотень.", "answer": "4600",
                                "pred": "4500"}) == "rounding"
    ok_code = "```python\nfrom decimal import Decimal\nanswer = Decimal('17.7') + Decimal('2.35')\n```"
    assert tool_error_category({**base, "raw": ok_code, "pred": "20.05"}) == "reasoning/setup"


def test_needless_rounding_counts_as_rounding():
    from error_analysis import tool_error_category

    raw = ("```python\nfrom decimal import Decimal, ROUND_HALF_UP\n"
           "answer = (Decimal(8010) / 2).quantize(Decimal('1'), rounding=ROUND_HALF_UP) * 100\n```")
    row = {"statement": "Обчисли: 8010 : 2", "answer": "4005", "pred": "400500", "correct": False, "source": "code",
           "raw": raw}
    assert tool_error_category(row) == "rounding"


def test_importing_round_half_up_is_not_rounding():
    from error_analysis import tool_error_category

    raw = "```python\nfrom decimal import Decimal, ROUND_HALF_UP\nanswer = Decimal(8010) / 3\n```"
    row = {"statement": "Обчисли: 8010 : 2", "answer": "4005", "pred": "2670", "correct": False, "source": "code",
           "raw": raw}
    assert tool_error_category(row) == "reasoning/setup"
