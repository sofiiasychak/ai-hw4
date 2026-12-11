import json

import pandas as pd

from teacher import (CHECKS, answer_from_statement, select_sft, statement_numbers, stats_markdown, steps_present,
                     student_messages, teacher_messages, verify)

STATEMENT = "Обчисли: 2,5 + 1,25"
GOLD = "3.75"
GOOD = ("Додаємо десяткові дроби, вирівнюючи розряди: спочатку сотні частини, потім цілі.\n"
        "```python\nfrom decimal import Decimal\na = Decimal(\"2.5\")\nb = Decimal(\"1.25\")\n"
        "answer = a + b\nprint(answer)\n```\nВідповідь: 3.75")


def reasons(text, gold=GOLD, steps="[]", n_tokens=120):
    return verify(text, gold, steps, n_tokens)["reasons"]


def test_teacher_prompt_is_the_student_prompt_plus_hints():
    plain = student_messages(STATEMENT)
    assert teacher_messages(STATEMENT) == plain
    hinted = teacher_messages(STATEMENT, json.dumps(["Вирівняй коми.", "Додай порозрядно."]))
    assert hinted[-1]["content"].startswith(plain[-1]["content"])
    assert hinted[-1]["content"].endswith("- Вирівняй коми.\n- Додай порозрядно.")
    assert "rounding=ROUND_HALF_UP" in plain[-1]["content"] and "Задача: " + STATEMENT in plain[-1]["content"]


def test_a_good_solution_passes_every_check():
    result = verify(GOOD, GOLD, json.dumps(["2.5"]), 120)
    assert result["ok"] and result["exec_answer"] == "3.75" and result["exec_correct"]


def test_each_check_rejects():
    assert reasons(GOOD, gold="4") == ["answer", "answer_line"]
    assert reasons(GOOD, n_tokens=700) == ["length"]
    assert reasons(GOOD, steps=json.dumps(["7"])) == ["steps"]
    assert "format" in reasons(GOOD.replace("Відповідь: 3.75", "Отже, 3.75"))
    assert "format" in reasons(GOOD + "\n```python\nprint(1)\n```\nВідповідь: 3.75")
    assert reasons(GOOD.replace("answer = a + b", "answer = a + b + 1")) == ["answer"]
    assert reasons(GOOD.replace("answer = a + b", "answer = a / 0")) == ["exec", "answer"]
    russian = GOOD.replace("Додаємо десяткові дроби", "Складываем десятичные дроби, это")
    assert reasons(russian) == ["language"]
    assert reasons(GOOD.replace("answer = a + b", "answer = round(a + b, 2)")) == ["no_round"]
    assert reasons(GOOD.replace("потім цілі.", "потім цілі, як у підказці.")) == ["no_hint_mention"]
    assert "reasoning" in reasons(GOOD.split("\n", 1)[1])
    assert list(CHECKS) == sorted(CHECKS, key=list(CHECKS).index)


def test_bold_answer_line_is_formatting_only():
    assert verify(GOOD.replace("Відповідь: 3.75", "**Відповідь:** 3.75"), GOLD, "[]", 120)["ok"]


def test_steps_found_in_text_or_program_values():
    assert steps_present(json.dumps(["137/20"]), "Маємо 6,85 кг.")          # same value, other form
    assert steps_present(json.dumps(["10"]), "без чисел", values=("10",))
    assert not steps_present(json.dumps(["10", "7"]), "Маємо 10.")
    assert steps_present("[]", "")


def test_select_sft_keeps_two_distinct_verified_solutions():
    rows = pd.DataFrame({"id": ["a", "b", "c"], "skill": ["D-ADD", "D-ADD", "N-ROUND"],
                         "statement": ["s1", "s2", "s3"], "answer": ["1", "2", "3"]})
    raw = pd.DataFrame([
        {"id": "a", "pass": 1, "sample": 0, "text": "x  y", "ok": True},
        {"id": "a", "pass": 1, "sample": 1, "text": "x y", "ok": True},      # same text up to spaces
        {"id": "a", "pass": 1, "sample": 2, "text": "z", "ok": True},
        {"id": "a", "pass": 1, "sample": 3, "text": "w", "ok": True},
        {"id": "b", "pass": 1, "sample": 0, "text": "bad", "ok": False},
        {"id": "b", "pass": 2, "sample": 1, "text": "hinted", "ok": True},
    ])
    sft = select_sft(raw.assign(reasons=[[]] * 4 + [["answer"], []]), rows)
    assert sft["solution"].tolist() == ["x  y", "z", "hinted"]
    assert sft["source"].tolist() == ["teacher", "teacher", "teacher+hint"]
    assert set(sft.columns) == {"id", "skill", "statement", "solution", "answer", "source"}


def test_stats_markdown_has_every_section():
    rows = pd.DataFrame({"id": ["a", "b"], "skill": ["D-ADD", "N-ROUND"], "statement": ["s1", "s2"],
                         "answer": ["1", "2"]})
    raw = pd.DataFrame([
        {"id": "a", "skill": "D-ADD", "pass": 1, "sample": 0, "text": "t", "ok": True, "reasons": [],
         "exec_correct": True},
        {"id": "b", "skill": "N-ROUND", "pass": 1, "sample": 0, "text": "t", "ok": False,
         "reasons": ["answer", "answer_line"], "exec_correct": False},
    ])
    md = stats_markdown(raw, select_sft(raw, rows), rows, {"pass 1": "1 min"})
    for title in ("## Generated", "## Teacher first-sample accuracy", "## Kept", "## Rejected samples by reason",
                  "## Coverage per skill", "## Timings"):
        assert title in md
    assert "| answer | 1 | 1 |" in md and "50.0%" in md


def test_quantize_only_when_the_problem_asks_to_round():
    code = ("Ділимо націло, результат ціле число без залишку.\n```python\nfrom decimal import Decimal, ROUND_HALF_UP\n"
            "answer = (Decimal(8010) / 2).quantize(Decimal('1'), rounding=ROUND_HALF_UP)\nprint(answer)\n```\n"
            "Відповідь: 4005")
    assert verify(code, "4005", "[]", 100, statement="Обчисли: 8010 : 2")["reasons"] == ["no_needless_rounding"]
    assert verify(code, "4005", "[]", 100, statement="Обчисли 8010 : 2 і округли до одиниць.")["ok"]
    assert verify(code, "4005", "[]", 100)["ok"]  # without the statement the check is skipped


def test_select_sft_fallback_only_for_problems_without_a_verified_sample():
    rows = pd.DataFrame({"id": ["a", "b", "c"], "skill": ["D-ADD"] * 3, "statement": ["s1", "s2", "s3"],
                         "answer": ["1", "2", "3"]})
    raw = pd.DataFrame([
        {"id": "a", "pass": 1, "sample": 0, "text": "ok", "ok": True, "reasons": []},
        {"id": "a", "pass": 1, "sample": 1, "text": "steps only", "ok": False, "reasons": ["steps"]},  # a is covered
        {"id": "b", "pass": 1, "sample": 0, "text": "b1", "ok": False, "reasons": ["steps"]},
        {"id": "b", "pass": 2, "sample": 0, "text": "b2", "ok": False, "reasons": ["steps"]},
        {"id": "b", "pass": 2, "sample": 1, "text": "b3", "ok": False, "reasons": ["steps"]},           # keep = 2
        {"id": "c", "pass": 1, "sample": 0, "text": "c1", "ok": False, "reasons": ["answer", "steps"]},  # wrong
    ])
    assert select_sft(raw, rows)["id"].tolist() == ["a"]
    sft = select_sft(raw, rows, fallback=("steps",))
    assert sft["solution"].tolist() == ["ok", "b1", "b2"]
    assert sft["source"].tolist() == ["teacher", "teacher_nosteps", "teacher+hint_nosteps"]


def test_statement_numbers_read_comma_decimals_and_grouped_thousands():
    assert statement_numbers("Обчисли: 3,54 - 2,6 і 12 500 кг") >= {"3.54", "2.6", "12500"}


def test_answer_from_statement_follows_the_data_flow():
    stmt = "Скільки з чисел 372, 215, 894 діляться на 2?"
    loop = "nums = [372, 215, 894]\ncount = 0\nfor n in nums:\n    if n % 2 == 0:\n        count += 1\nanswer = count"
    assert answer_from_statement(loop, stmt)
    assert answer_from_statement('from decimal import Decimal\nanswer = Decimal("3.54") - Decimal("2.6")',
                                 "Обчисли: 3,54 - 2,6")
    assert answer_from_statement('from fractions import Fraction\nprint(Fraction("18/27").denominator)',
                                 "Скороти дріб 18/27.")                       # no `answer`: the printed value
    typed = '# 10 * 10 = 100, 100 + 7 = 107\nfrom decimal import Decimal\nanswer = Decimal("107")\nprint(answer)'
    assert answer_from_statement(typed, "Запиши в міліметрах: 10 см 7 мм.") is False
    assert answer_from_statement("answer = (", "1 + 1") is None


def test_verify_rejects_a_typed_in_answer_only_with_the_statement():
    typed = GOOD.replace('answer = a + b', 'answer = Decimal("3.75")')
    assert reasons(typed) == []                                               # Colab ran without the statement
    assert verify(typed, GOLD, "[]", 120, statement=STATEMENT)["reasons"] == ["from_statement"]
    assert verify(GOOD, GOLD, "[]", 120, statement=STATEMENT)["reasons"] == []
