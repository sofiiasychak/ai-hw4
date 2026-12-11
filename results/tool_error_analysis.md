# Tool use vs CoT: error analysis (MamayLM-Gemma-3-4B-IT-v1.0, val, statement normalization)

| strategy | val acc % | paired with cot: only cot right | only this right | McNemar p |
|---|---|---|---|---|
| cot | 86.8 | | | |
| tool | 77.8 | 75 | 39 | 0.001 |
| tool_cot | 81.2 | 59 | 37 | 0.0315 |

## Wrong answers by cause

Checked in this order: program error/timeout (no answer from the program, fallback line wrong) → answer form (right value, other form) → rounding (a rounding problem, or rounding code in a problem that asks for none) → number construction (Decimal from a float, `17,7` read as two numbers, float arithmetic for decimals) → reasoning/setup (the rest: the program ran and computed the wrong thing). Heuristic, for error analysis.

| cause | wrong: tool | wrong: tool_cot | lost vs cot: tool | lost vs cot: tool_cot |
|---|---|---|---|---|
| program error/timeout | 3 | 8 | 2 | 7 |
| answer form | 0 | 0 | 0 | 0 |
| rounding | 62 | 46 | 55 | 36 |
| number construction | 0 | 0 | 0 | 0 |
| reasoning/setup | 24 | 21 | 18 | 16 |

Rounding errors split:

| strategy | rounding errors in rounding problems | rounding code where none is asked (wrong) | programs with rounding code, no rounding asked | of those right |
|---|---|---|---|---|
| tool | 4 | 58 | 220 of 384 | 160 |
| tool_cot | 16 | 30 | 202 of 384 | 170 |

Program errors by kind:

| error | tool | tool_cot |
|---|---|---|
| AttributeError | 2 | 1 |
| InvalidOperation | 0 | 1 |
| TypeError | 1 | 1 |
| unsafe code (sandbox) | 0 | 5 |

## The 5 worst skills of the 01 baseline

| skill | n | cot | tool | tool_cot |
|---|---|---|---|---|
| N-ADD-MULTI | 16 | 43.8 | 100.0 | 100.0 |
| D-SUB | 16 | 50.0 | 100.0 | 100.0 |
| N-ROUND | 16 | 50.0 | 75.0 | 0.0 |
| N-DIVTEST | 16 | 62.5 | 100.0 | 100.0 |
| U-MASS | 15 | 73.3 | 46.7 | 53.3 |
| F-REDUCE | 15 | 73.3 | 26.7 | 26.7 |

Skills where tool_cot lost most against cot (≈14 rows each: noisy):

| skill | cot | tool | tool_cot | tool_cot - cot |
|---|---|---|---|---|
| N-DIV-MULTI | 100.0 | 0.0 | 26.7 | -73.3 |
| N-ROUND | 50.0 | 75.0 | 0.0 | -50.0 |
| N-DIVREM | 100.0 | 20.0 | 53.3 | -46.7 |
| F-REDUCE | 73.3 | 26.7 | 26.7 | -46.7 |
| F-MIXED | 77.8 | 0.0 | 33.3 | -44.4 |

## Examples (CoT right, tool strategy wrong)

### N-DIVREM · `tool_cot` · rounding

**Problem:** Знайди остачу від ділення 88 на 3.

Gold `1` · CoT `1` (right) · tool_cot `-1` (answer from: code)

````python
from fractions import Fraction
from decimal import Decimal, ROUND_HALF_UP

# Обчислення остачі від ділення 88 на 3
division_result = Decimal(88) / Decimal(3)
remainder = division_result.quantize(Decimal("1"), rounding=ROUND_HALF_UP) * Decimal(3) - Decimal(88)

# Виведення остачі
answer = int(remainder)
print(answer)
````

### F-REDUCE · `tool_cot` · reasoning/setup

**Problem:** Скороти дріб 27/36 повністю. Який чисельник має скорочений дріб?

Gold `3` · CoT `3` (right) · tool_cot `0` (answer from: code)

````python
from fractions import Fraction
from decimal import Decimal, ROUND_HALF_UP

numerator = 27
denominator = 36

# Скорочуємо дріб
fraction = Fraction(numerator, denominator)
reduced_fraction = fraction.numerator / fraction.denominator

# Виводимо результат
answer = int(reduced_fraction)
print(answer)
````

### N-ORDER · `tool_cot` · program error/timeout

**Problem:** Обчисли: 147 - 18 × 7

Gold `21` · CoT `21` (right) · tool_cot `105` (answer from: fallback; unsafe: name 'eval' is not allowed)

````python
from fractions import Fraction
from decimal import Decimal, ROUND_HALF_UP

# Обчислення виразу
expression = "147 - 18 × 7"
result = eval(expression)

# Перетворення на дріб, якщо результат не ціле число
if not isinstance(result, int):
    result = Fraction(result).limit_denominator()

# Виведення результату
answer = str(result)
print(f"Відповідь: {answer}")
````
