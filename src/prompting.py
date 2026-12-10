"""Prompt texts and chat messages for every prompting strategy (shared by the notebooks).

The prompts are instructions only: they contain no worked solutions. Few-shot examples come from train rows
(never val): their statement, and a short solution rendered by code from the row's `steps` (intermediate values
written by the dataset authors) and `answer` columns.
"""
from __future__ import annotations

import json

import pandas as pd

ANSWER_RULES = """Вимоги до відповіді:
- Останній рядок має бути у форматі: Відповідь: <число>
- Пиши лише число, без одиниць вимірювання та слів.
- Десятковий дріб пиши з крапкою (наприклад, 17.7).
- Звичайний дріб пиши як a/b і скорочуй його (наприклад, 9/10)."""

# (b) zero-shot CoT: the 01 baseline prompt, unchanged
COT_UK_V1 = """Розв'яжи задачу з математики для 5 класу.
Міркуй крок за кроком і ретельно перевіряй кожне обчислення: додавання та віднімання багатоцифрових чисел виконуй у стовпчик, уважно працюй з десятковими дробами, округленням і скороченням дробів.

Вимоги до відповіді:
- Останній рядок має бути у форматі: Відповідь: <число>
- Пиши лише число, без одиниць вимірювання та слів.
- Десятковий дріб пиши з крапкою (наприклад, 17.7).
- Звичайний дріб пиши як a/b і скорочуй його (наприклад, 9/10).

Задача: {question}"""

# (a) zero-shot direct answer
DIRECT_UK_V1 = """Розв'яжи задачу з математики для 5 класу.
Не пиши розв'язання і пояснень: дай лише відповідь одним рядком.

""" + ANSWER_RULES + """

Задача: {question}"""

# (d) program of thought, (d2) short reasoning then the program; {form} is one of FORM_INSTRUCTIONS
_TOOL_UK = """Розв'яжи задачу з математики для 5 класу за допомогою програми на Python.
{plan}

Вимоги до програми:
- Напиши рівно один блок коду ```python ... ```, який обчислює відповідь.
- Десяткові дроби з умови записуй у коді з крапкою: 17,7 → 17.7.
- Можна імпортувати лише math, fractions і decimal. Не використовуй input() і файли.
- Звичайні дроби рахуй через Fraction, десяткові — через Decimal з рядка, наприклад Decimal("17.7"). Ніколи не рахуй десяткові дроби через float.
- Не використовуй round(). Округлюй лише тоді, коли задача про це просить, і лише так (5 і більше — вгору): Decimal(str(x)).quantize(Decimal("1") або Decimal("0.1"), Decimal("0.01")..., rounding=ROUND_HALF_UP). Наприклад, до сотень: (Decimal(4567) / 100).quantize(Decimal("1"), rounding=ROUND_HALF_UP) * 100.
- Збережи результат у змінній answer і виведи його: print(answer).
- {{form}}

Після блоку коду напиши останній рядок у форматі: Відповідь: <число>

Задача: {{question}}"""
TOOL_UK_V1 = _TOOL_UK.format(plan="Одразу напиши програму, без пояснень.")
TOOL_COT_UK_V1 = _TOOL_UK.format(plan="Спочатку коротко (2–4 речення) поясни, як розв'язати задачу, потім напиши програму.")

# Answer form by the statement's number notation (answer_format.statement_form). On train it always matches the
# gold form: comma decimals -> decimal answers; a/b in the statement -> fraction or integer answers; integers only ->
# integer answers, except divisions like 926 : 1000 whose answers are fractions (463/500).
FORM_INSTRUCTIONS = {
    "decimal": "В умові є десяткові дроби, тому відповідь — десятковий дріб з крапкою (або ціле число).",
    "fraction": "В умові є звичайні дроби, тому відповідь — скорочений звичайний дріб a/b або ціле число (наприклад, "
                "чисельник, знаменник чи ціла частина, якщо задача питає про них). print(Fraction(25, 2)) виведе 25/2.",
    "integer": "В умові лише цілі числа, тому відповідь — ціле число. Якщо ділення не виходить націло, рахуй через "
               "Fraction і виведи скорочений дріб a/b.",
}

PROMPTS = {"cot_uk_v1": COT_UK_V1, "direct_uk_v1": DIRECT_UK_V1, "tool_uk_v1": TOOL_UK_V1,
           "tool_cot_uk_v1": TOOL_COT_UK_V1}

# strategy -> prompt, whether it adds few-shot examples of the same skill, whether its code is executed
STRATEGIES = {
    "direct": {"prompt": "direct_uk_v1", "shots": False, "tool": False},
    "cot": {"prompt": "cot_uk_v1", "shots": False, "tool": False},
    "fewshot": {"prompt": "cot_uk_v1", "shots": True, "tool": False},
    "tool": {"prompt": "tool_uk_v1", "shots": False, "tool": True},
    "tool_cot": {"prompt": "tool_cot_uk_v1", "shots": False, "tool": True},
}


def render_solution(steps, answer) -> str:
    """Few-shot solution text from a train row: its intermediate values (`steps`) and its answer."""
    values = json.loads(steps) if isinstance(steps, str) and steps.strip() else []
    lines = []
    if values:
        label = "Проміжний результат" if len(values) == 1 else "Проміжні результати"
        lines.append(f"{label}: {'; '.join(map(str, values))}.")
    lines.append(f"Відповідь: {answer}")
    return "\n".join(lines)


def pick_few_shot(pool: pd.DataFrame, k: int = 3, seed: int = 42) -> dict[str, list[tuple[str, str]]]:
    """skill -> k (statement, solution) pairs sampled from `pool`, which must not contain validation rows."""
    shots = {}
    for skill, rows in pool.groupby("skill"):
        picked = rows.sample(min(k, len(rows)), random_state=seed)
        shots[skill] = [(r.statement, render_solution(r.steps, r.answer)) for r in picked.itertuples()]
    return shots


def build_messages(question: str, prompt_id: str = "cot_uk_v1", *, form: str = "integer",
                   shots=()) -> list[dict]:
    """Chat messages: optional solved examples (user/assistant turns with the same prompt), then the question."""
    template = PROMPTS[prompt_id]
    form_text = FORM_INSTRUCTIONS[form]
    messages = []
    for shot_question, solution in shots:
        messages += [{"role": "user", "content": template.format(question=shot_question, form=form_text)},
                     {"role": "assistant", "content": solution}]
    messages.append({"role": "user", "content": template.format(question=question, form=form_text)})
    return messages
