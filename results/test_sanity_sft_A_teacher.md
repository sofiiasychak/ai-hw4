# Test sanity check: sft_A_teacher tool_cot (val vs test)

Signs of a pipeline problem, on the val run and the test run of the same model and prompt. vLLM finish reasons are not saved, so a cut at max_tokens (1024) is detected by its traces: an unclosed code block, a missing "Відповідь:" line, or outputs near the length limit.

| check | val | test |
|---|---|---|
| rows | 400 | 3561 |
| answer from executed code | 399 (99.75%) | 3527 (99.05%) |
| fallback to the Відповідь line | 1 (0.25%) | 34 (0.95%) |
| no answer (unparsed) | 0 (0.00%) | 0 (0.00%) |
| unclosed code block | 0 (0.00%) | 0 (0.00%) |
| no closed code block | 0 (0.00%) | 0 (0.00%) |
| no Відповідь line | 0 (0.00%) | 0 (0.00%) |
| output chars, median / p99 / max | 357 / 587 / 627 | 362 / 599 / 790 |

## Programs that failed (answer taken from the Відповідь line)

| skill | error | test rows | skill test rows |
|---|---|---|---|
| G-AREA | TypeError: unsupported operand type(s) for ** or pow():  | 1 | 37 |
| G-VOL | AttributeError: 'float' object has no attribute 'to_integral_ | 13 | 100 |
| P-PCT | TypeError: both arguments should be Rational instances | 19 | 138 |
| WORD-2 | NameError: name 'зошити_в_ящиках' is not defined | 1 | 140 |

Val: P-PCT: TypeError: both arguments should be Rational instances.

## Answer forms (% of rows)

| answers | integer | decimal | fraction |
|---|---|---|---|
| train (non-val) answers | 89.2 | 9.1 | 1.7 |
| val gold | 90.5 | 8.2 | 1.2 |
| val predictions | 89.8 | 8.2 | 2.0 |
| test, expected from train (per-skill shares × test skill mix) | 89.2 | 9.1 | 1.7 |
| test submission_sft_A.csv | 89.0 | 8.6 | 2.4 |
| test submission_final_mamay_cot_sc8.csv | 88.2 | 8.6 | 3.2 |

## Fraction answers in skills whose train answers are never fractions (test rows)

| skill (no fraction answers in train) | submission_sft_A.csv | submission_final_mamay_cot_sc8.csv |
|---|---|---|
| AVG | 0 | 11 |
| F-REDUCE | 0 | 21 |
| MOTION | 0 | 5 |
| N-DIVREM | 14 | 0 |
| P-PCT | 3 | 2 |
| U-MASS | 0 | 13 |
| WORD-2 | 0 | 1 |
