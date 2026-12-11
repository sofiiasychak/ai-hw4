import json

import pandas as pd
import pytest

from sft import coverage, holdout_split, load_sft_examples, model_card, to_messages

TRAIN = pd.DataFrame({"id": [f"p{i}" for i in range(40)], "skill": ["A"] * 20 + ["B"] * 20,
                      "statement": [f"Обчисли: {i} + 1" for i in range(40)], "answer": [str(i + 1) for i in range(40)]})


def sft_rows(ids):
    rows = []
    for i in ids:
        for k in range(2):
            rows.append({"id": f"p{i}", "skill": "A" if i < 20 else "B", "statement": f"Обчисли: {i} + 1",
                         "solution": f"розв'язок {k}", "answer": str(i + 1), "source": "teacher"})
    return rows


def write(tmp_path, rows):
    path = tmp_path / "teacher_sft.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    return path


def test_load_checks_val_ids_and_answers(tmp_path):
    df = load_sft_examples(write(tmp_path, sft_rows(range(10))), TRAIN, val_ids=["v1"])
    assert len(df) == 20
    with pytest.raises(AssertionError, match="validation"):
        load_sft_examples(write(tmp_path, sft_rows(range(3))), TRAIN, val_ids=["p1"])
    bad = sft_rows(range(2))
    bad[0]["answer"] = "999"
    with pytest.raises(AssertionError, match="answers"):
        load_sft_examples(write(tmp_path, bad), TRAIN, val_ids=[])


def test_holdout_keeps_problems_whole():
    df = pd.DataFrame(sft_rows(range(40)))
    train, held = holdout_split(df, frac=0.05, seed=42)
    assert len(train) + len(held) == len(df) and len(held) >= 0.05 * len(df)
    assert not set(train["id"]) & set(held["id"])
    assert holdout_split(df, 0.05, 42)[1]["id"].tolist() == held["id"].tolist()  # deterministic


def test_messages_use_the_inference_prompt():
    msgs = to_messages("Обчисли: 2 + 3", "Додаємо.\nВідповідь: 5")
    assert [m["role"] for m in msgs] == ["user", "assistant"]
    assert "rounding=ROUND_HALF_UP" in msgs[0]["content"] and msgs[0]["content"].endswith("Задача: Обчисли: 2 + 3")


def test_coverage_and_card():
    cov = coverage(pd.DataFrame(sft_rows(range(10))), TRAIN)
    assert cov.loc["A", "covered"] == 10 and cov.loc["B", "covered"] == 0 and cov.loc["A", "examples"] == 20
    card = model_card("INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0", "sft_A_teacher", {"r": 16},
                      {"examples": 20, "problems": 10, "holdout_examples": 2}, {"tool_cot": "0.9"})
    assert card.startswith("---\nbase_model: INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0") and "| tool_cot | 0.9 |" in card
