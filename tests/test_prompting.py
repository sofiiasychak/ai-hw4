from prompting import COT_UK_V1, build_messages


def test_cot_prompt_matches_the_baseline_text():
    assert COT_UK_V1.startswith("Розв'яжи задачу з математики для 5 класу.\n")
    assert "- Останній рядок має бути у форматі: Відповідь: <число>\n" in COT_UK_V1
    assert COT_UK_V1.endswith("Задача: {question}") and len(COT_UK_V1) == 504


def test_build_messages_inserts_the_question():
    msgs = build_messages("Знайди 17,7 + 2,3.")
    assert len(msgs) == 1 and msgs[0]["role"] == "user"
    assert msgs[0]["content"].endswith("Задача: Знайди 17,7 + 2,3.")
