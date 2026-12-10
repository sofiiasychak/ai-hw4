from prompting import COT_UK_V1, build_messages


def test_cot_prompt_matches_the_baseline_text():
    assert COT_UK_V1.startswith("Розв'яжи задачу з математики для 5 класу.\n")
    assert "- Останній рядок має бути у форматі: Відповідь: <число>\n" in COT_UK_V1
    assert COT_UK_V1.endswith("Задача: {question}") and len(COT_UK_V1) == 504


def test_build_messages_inserts_the_question():
    msgs = build_messages("Знайди 17,7 + 2,3.")
    assert len(msgs) == 1 and msgs[0]["role"] == "user"
    assert msgs[0]["content"].endswith("Задача: Знайди 17,7 + 2,3.")


def test_tool_prompts_ask_for_exact_types_and_half_up_rounding():
    for prompt_id in ("tool_uk_v1", "tool_cot_uk_v1"):
        for form in ("decimal", "fraction", "integer"):
            text = build_messages("Округли 4567 до сотень.", prompt_id, form=form)[0]["content"]
            assert "rounding=ROUND_HALF_UP" in text and "Не використовуй round()" in text
            assert 'Decimal("17.7")' in text and "Fraction" in text
            assert "{" not in text and text.endswith("Задача: Округли 4567 до сотень.")
