"""Prompt texts and chat messages for every prompting strategy (shared by the notebooks).

The prompts are instructions only: they contain no worked solutions. Few-shot examples come from train rows
(never val) and are rendered from their `steps` and `answer` columns by code.
"""
from __future__ import annotations

COT_UK_V1 = """Розв'яжи задачу з математики для 5 класу.
Міркуй крок за кроком і ретельно перевіряй кожне обчислення: додавання та віднімання багатоцифрових чисел виконуй у стовпчик, уважно працюй з десятковими дробами, округленням і скороченням дробів.

Вимоги до відповіді:
- Останній рядок має бути у форматі: Відповідь: <число>
- Пиши лише число, без одиниць вимірювання та слів.
- Десятковий дріб пиши з крапкою (наприклад, 17.7).
- Звичайний дріб пиши як a/b і скорочуй його (наприклад, 9/10).

Задача: {question}"""

PROMPTS = {"cot_uk_v1": COT_UK_V1}


def build_messages(question: str, prompt_id: str = "cot_uk_v1") -> list[dict]:
    return [{"role": "user", "content": PROMPTS[prompt_id].format(question=question)}]
