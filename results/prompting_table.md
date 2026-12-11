# Prompting strategies (02_prompting)

Validation accuracy (%, 400 rows of the fixed split). `+statement`: with answer-form normalization by the statement's notation (rule fitted on the train part; normalization, not solving), the default post-processing. Best per model in bold. A per-skill normalization rule was also tried (on the 01 baseline): it changed no answer, so it is not used.

| strategy | Gemma | Gemma +statement | MamayLM | MamayLM +statement |
|---|---|---|---|---|
| direct | 63.7 | 64.5 | 69.0 | 69.8 |
| cot | 84.0 | 84.8 | 86.0 | 86.8 |
| fewshot | 81.5 | 82.2 | 69.2 | 70.0 |
| tool | 86.8 | 86.8 | 77.8 | 77.8 |
| tool_cot | 89.0 | **89.2** | 81.2 | 81.2 |
| sc1_cot |  |  | 82.0 | 82.8 |
| sc4_cot |  |  | 92.8 | 93.5 |
| sc8_cot |  |  | 94.5 | **95.2** |

## Answers, fallbacks and time (normalization off)

| model | strategy | unparsed | no 'Відповідь' line | code answers | fallback | format errors | fixed by statement rule | generation, min |
|---|---|---|---|---|---|---|---|---|
| MamayLM | direct | 0.0 | 0.0 |  |  | 3 | 3 | 0.5 |
| MamayLM | cot | 0.0 | 0.5 |  |  | 3 | 3 | 4.2 |
| MamayLM | fewshot | 0.0 | 0.0 |  |  | 3 | 3 | 6.3 |
| MamayLM | tool | 0.0 | 0.0 | 95.0 | 5.0 | 0 | 0 | 2.6 |
| MamayLM | tool_cot | 0.0 | 0.0 | 90.8 | 9.2 | 0 | 0 | 2.9 |
| MamayLM | sc1_cot | 0.0 | 0.2 |  |  | 3 | 3 | 33.5 |
| MamayLM | sc4_cot | 0.0 | 0.2 |  |  | 3 | 3 | 33.5 |
| MamayLM | sc8_cot | 0.0 | 0.2 |  |  | 3 | 3 | 33.5 |
| Gemma | direct | 0.0 | 2.8 |  |  | 3 | 3 | 0.6 |
| Gemma | cot | 0.0 | 0.2 |  |  | 3 | 3 | 6.8 |
| Gemma | fewshot | 0.0 | 0.0 |  |  | 3 | 3 | 9.4 |
| Gemma | tool | 0.0 | 0.2 | 91.8 | 8.2 | 0 | 0 | 3.8 |
| Gemma | tool_cot | 0.0 | 1.0 | 88.2 | 11.8 | 1 | 1 | 7.4 |

Batch size (vLLM `max_num_seqs`):

- MamayLM: max_num_seqs 64 on `cot`: val 86.0% in 288 s vs the 01 baseline 86.0% in 254 s (max_num_seqs 32) -> reverted to 32.
- Gemma: max_num_seqs 32, no check.

## Gemma vs MamayLM, same strategy (paired, statement normalization)

Both models on the same 400 val rows with the same prompts and greedy decoding (max_num_seqs 32). McNemar test on the rows where exactly one model is right.

| strategy | Gemma | MamayLM | only Gemma right | only MamayLM right | McNemar p |
|---|---|---|---|---|---|
| direct | 64.5 | 69.8 | 23 | 44 | 0.0139 |
| cot | 84.8 | 86.8 | 35 | 43 | 0.4282 |
| fewshot | 82.2 | 70.0 | 74 | 25 | 0.0 |
| tool | 86.8 | 77.8 | 57 | 21 | 0.0001 |
| tool_cot | 89.2 | 81.2 | 49 | 17 | 0.0001 |

**Best configuration:** MamayLM · `sc8_cot` + statement normalization · val accuracy 95.2%.

## Error analysis (best vs CoT, per model, with statement normalization)

### MamayLM: `sc8_cot` vs `cot`

McNemar (paired, n=400): only CoT right 3, only `sc8_cot` right 37, p = 0.0.

Wrong answers by reason:

| strategy | no_answer | format | typical_error | other |
|---|---|---|---|---|
| cot | 0 | 0 | 16 | 37 |
| sc8_cot | 0 | 0 | 5 | 14 |

Most frequent typical errors matched (best):

| id | count | skills | explanation |
|---|---|---|---|
| cut_off | 2 | N-ROUND | Схоже, цифри праворуч просто відкинуто. Подивись на першу відкинуту цифру: якщо вона не менша за п'ятірку, ост |
| add_instead | 1 | WORD-1 | Схоже, числа додано, хоча в задачі йдеться про іншу дію. Уяви історію з умови: що відбувається з кількістю пре |
| rule_for_five | 1 | N-DIVTEST | Схоже, застосовано ознаку для іншого дільника. Тут число має закінчуватися саме тією цифрою, яку вимагає ця оз |
| rule_for_three | 1 | N-DIVTEST | Схоже, застосовано ознаку для меншого дільника. Для цього дільника сума цифр має ділитися саме на нього, а не  |

The 5 worst skills of the 01 baseline, accuracy % by strategy (4–16 rows each: noisy, for error analysis only):

| skill | n | 01 baseline | direct | cot | fewshot | tool | tool_cot | sc1_cot | sc4_cot | sc8_cot |
|---|---|---|---|---|---|---|---|---|---|---|
| N-ADD-MULTI | 16 | 43.8 | 87.5 | 43.8 | 93.8 | 100.0 | 100.0 | 56.2 | 87.5 | 87.5 |
| D-SUB | 16 | 50.0 | 56.2 | 50.0 | 12.5 | 100.0 | 100.0 | 87.5 | 100.0 | 100.0 |
| N-ROUND | 16 | 50.0 | 87.5 | 50.0 | 81.2 | 75.0 | 0.0 | 68.8 | 56.2 | 68.8 |
| N-DIVTEST | 16 | 62.5 | 12.5 | 62.5 | 25.0 | 100.0 | 100.0 | 87.5 | 81.2 | 87.5 |
| U-MASS | 15 | 73.3 | 66.7 | 73.3 | 80.0 | 46.7 | 53.3 | 60.0 | 66.7 | 66.7 |
| F-REDUCE | 15 | 73.3 | 26.7 | 73.3 | 60.0 | 26.7 | 26.7 | 73.3 | 80.0 | 80.0 |

Arithmetic skills (N-ADD-MULTI, N-SUB-MULTI, N-MUL-MULTI, N-DIV-MULTI, N-DIVREM, N-ORDER, N-POWER, D-ADD, D-SUB, D-MUL10), pooled:

| strategy | arithmetic skills acc | n | other skills acc |
|---|---|---|---|
| cot | 86.8 | 151 | 86.7 |
| tool | 80.1 | 151 | 76.3 |
| tool_cot | 82.1 | 151 | 80.7 |

### Gemma: `tool_cot` vs `cot`

McNemar (paired, n=400): only CoT right 29, only `tool_cot` right 47, p = 0.0505.

Wrong answers by reason:

| strategy | no_answer | format | typical_error | other |
|---|---|---|---|---|
| cot | 0 | 0 | 14 | 47 |
| tool_cot | 0 | 0 | 1 | 42 |

Most frequent typical errors matched (best):

| id | count | skills | explanation |
|---|---|---|---|
| round_up_quotient | 1 | N-DIVREM | Схоже, неповну частку збільшено. Вона містить лише повні вміщення дільника, а те, що лишилося, це остача. |

The 5 worst skills of the baseline (02 cot), accuracy % by strategy (4–16 rows each: noisy, for error analysis only):

| skill | n | baseline (02 cot) | direct | cot | fewshot | tool | tool_cot |
|---|---|---|---|---|---|---|---|
| D-ADD | 14 | 28.6 | 100.0 | 28.6 | 100.0 | 100.0 | 100.0 |
| N-ROUND | 16 | 37.5 | 25.0 | 37.5 | 75.0 | 37.5 | 43.8 |
| F-REDUCE | 15 | 66.7 | 6.7 | 66.7 | 60.0 | 66.7 | 60.0 |
| N-ADD-MULTI | 16 | 68.8 | 100.0 | 68.8 | 93.8 | 100.0 | 100.0 |
| N-LCM | 11 | 72.7 | 81.8 | 72.7 | 90.9 | 90.9 | 90.9 |

Arithmetic skills (N-ADD-MULTI, N-SUB-MULTI, N-MUL-MULTI, N-DIV-MULTI, N-DIVREM, N-ORDER, N-POWER, D-ADD, D-SUB, D-MUL10), pooled:

| strategy | arithmetic skills acc | n | other skills acc |
|---|---|---|---|
| cot | 81.5 | 151 | 86.7 |
| tool | 93.4 | 151 | 82.7 |
| tool_cot | 92.7 | 151 | 87.1 |

![Per-skill accuracy, CoT vs best](../images/per_skill.png)
