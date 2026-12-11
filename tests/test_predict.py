"""Tests for src/predict.py with fake model outputs (no model involved)."""
from predict import predict, source_rates, vote_curve

CODE_OK = "```python\nfrom decimal import Decimal\nanswer = Decimal('26.38') - Decimal('23.3')\nprint(answer)\n```\nВідповідь: 3.1"
CODE_FAILS = "```python\nanswer = 1 / 0\n```\nВідповідь: 7"
NO_CODE_NO_ANSWER = "не знаю"
CODE_PRINTS_NOTHING = "```python\nx = 5\n```\nВідповідь: 5"


def test_tool_answers_come_from_code_then_fallback():
    pred = predict([CODE_OK, CODE_FAILS, NO_CODE_NO_ANSWER, CODE_PRINTS_NOTHING], tool=True, workers=2)
    assert pred["pred"].tolist() == ["3.08", "7", None, "5"]          # code wins over the model's own 3.1
    assert pred["source"].tolist() == ["code", "fallback", "none", "fallback"]
    assert pred["code_ok"].tolist() == [True, False, False, True]
    assert "ZeroDivisionError" in pred["exec_error"][1] and pred["exec_error"][3] == "no answer printed"
    assert source_rates(pred) == {"code_rate": 0.25, "fallback_rate": 0.75}


def test_text_strategies_read_the_answer_line():
    pred = predict(["Обчислимо... Відповідь: 17,70", "нічого"], tool=False)
    assert pred["pred"].tolist() == ["17.7", None] and pred["source"].tolist() == ["text", "none"]
    assert source_rates(pred) == {"code_rate": None, "fallback_rate": None}


def test_vote_curve_uses_first_n_samples_and_greedy_tie_break():
    samples = [["1", "2", "2", "3", "3", "3", "1", "1"],   # n=4: 2 wins; n=8: 1 and 3 tie at 3 -> greedy 3
               [None, "5", "5", "6", "6", "6", "6", "5"]]
    curve = vote_curve(samples, greedy=["3", "5"], ns=(1, 4, 8))
    assert curve[1] == ["1", None] and curve[4] == ["2", "5"] and curve[8] == ["3", "6"]


def test_sc_answers_vote_over_answers_in_the_statement_form():
    from predict import sc_answers
    rules = {"fraction": "fraction", "decimal": "decimal"}
    out = sc_answers([["0.5", "1/2", "3/4"],            # fraction statement: 0.5 and 1/2 are one answer
                      ["7", "8", None],                  # tie 7 / 8 -> the greedy answer
                      [None, None],                      # no sampled answer -> greedy
                      ["1/4", "0.25", "0.3"]],           # decimal statement: 1/4 -> 0.25
                     greedy=["3/4", "8", "5", "0.3"], forms=["fraction", "integer", "integer", "decimal"], rules=rules)
    assert out["answer"].tolist() == ["1/2", "8", "5", "0.25"]
    assert out["agrees"].tolist() == [False, True, True, False]
    assert out["share"].tolist() == [0.667, 0.333, 0.0, 0.667]
