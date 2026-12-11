# Teacher data (Qwen3-4B, tool_cot format)

## Generated

Train-part problems: 1126.

| pass | problems | samples | verified | verified % | problems with a verified sample |
|---|---|---|---|---|---|
| 1 | 1126 | 4504 | 2081 | 46.2 | 650 |
| 2 | 455 | 1820 | 291 | 16.0 | 142 |

## Teacher first-sample accuracy (pass 1, sample 0)

- executed answer = gold: 91.5% of 1126 problems
- all checks passed: 46.6%

## Kept (teacher_sft.jsonl)

2002 examples for 1074 of 1126 problems (95.4%), up to 2 distinct verified solutions per problem. Problems with no verified sample get up to 2 samples that fail only the `steps` check (source `*_nosteps`: executed answer and answer line = gold, every other check passed).

| source | examples | problems |
|---|---|---|
| teacher | 1219 | 650 |
| teacher+hint | 229 | 142 |
| teacher+hint_nosteps | 51 | 38 |
| teacher_nosteps | 503 | 265 |

## Rejected samples by reason

3952 of 6324 samples rejected. First failed check (checks in this order) and every failed check:

| check | first failed | failed (any) |
|---|---|---|
| format | 1 | 1 |
| reasoning | 0 | 0 |
| exec | 43 | 43 |
| answer | 520 | 563 |
| answer_line | 649 | 818 |
| steps | 2531 | 2931 |
| language | 1 | 2 |
| length | 0 | 0 |
| no_round | 0 | 0 |
| no_needless_rounding | 203 | 869 |
| from_statement | 4 | 6 |
| no_hint_mention | 0 | 0 |

format: exactly one ```python block and a last line `Відповідь: ...`; reasoning: some Ukrainian text before the code; exec: the program runs in the sandbox and sets/prints an answer; answer: executed answer = gold; answer_line: the `Відповідь:` line = gold; steps: every train `steps` value appears in the text or among the program's values; language: Ukrainian prose (no Russian-only letters, no CJK); length: < 700 tokens; no_round: no round() (banker's rounding); no_needless_rounding: no quantize() unless the problem asks to round (added after the 02 tool error analysis, so applied in the local re-check); from_statement: the program's answer is computed from the statement's numbers, not typed in as a literal (applied in the local re-check); no_hint_mention: does not mention the hints.

## Coverage per skill

| skill | problems | covered | examples | coverage % | first-sample acc % |
|---|---|---|---|---|---|
| N-DIVTEST | 44 | 29 | 53 | 65.9 | 100.0 |
| F-MIXED | 25 | 22 | 31 | 88.0 | 48.0 |
| AVG | 44 | 39 | 65 | 88.6 | 97.7 |
| WORD-2 | 44 | 39 | 68 | 88.6 | 100.0 |
| U-MASS | 41 | 37 | 68 | 90.2 | 85.4 |
| N-DIVREM | 43 | 39 | 70 | 90.7 | 67.4 |
| N-ROUND | 44 | 41 | 78 | 93.2 | 68.2 |
| MOTION | 44 | 41 | 78 | 93.2 | 97.7 |
| N-POWER | 31 | 29 | 48 | 93.5 | 100.0 |
| U-LEN | 41 | 39 | 77 | 95.1 | 95.1 |
| N-LCM | 32 | 31 | 61 | 96.9 | 96.9 |
| N-GCD | 38 | 37 | 73 | 97.4 | 94.7 |
| N-DIV-MULTI | 43 | 42 | 82 | 97.7 | 100.0 |
| WORD-1 | 44 | 43 | 86 | 97.7 | 100.0 |
| D-MUL10 | 44 | 43 | 67 | 97.7 | 47.7 |
| P-PCT | 44 | 43 | 73 | 97.7 | 97.7 |
| N-ADD-MULTI | 44 | 44 | 87 | 100.0 | 100.0 |
| U-TIME | 38 | 38 | 76 | 100.0 | 100.0 |
| EQ-MUL | 41 | 41 | 82 | 100.0 | 85.4 |
| N-SUB-MULTI | 44 | 44 | 87 | 100.0 | 100.0 |
| F-REDUCE | 41 | 41 | 73 | 100.0 | 90.2 |
| G-AREA | 12 | 12 | 24 | 100.0 | 100.0 |
| N-ORDER | 44 | 44 | 80 | 100.0 | 100.0 |
| N-MUL-MULTI | 44 | 44 | 77 | 100.0 | 93.2 |
| G-PERIM | 11 | 11 | 22 | 100.0 | 100.0 |
| D-SUB | 44 | 44 | 84 | 100.0 | 97.7 |
| D-ADD | 41 | 41 | 82 | 100.0 | 92.7 |
| G-VOL | 32 | 32 | 62 | 100.0 | 96.9 |
| EQ-ADD-SUB | 44 | 44 | 88 | 100.0 | 100.0 |

## Timings

- model_load_s: 475
- pass1_problems: 526
- pass1_gen_s: 1119
- pass1_verify_s: 57
- pass1_tokens: 343332
- pass2_problems: 455
- pass2_gen_s: 1377
- pass2_verify_s: 49
- pass2_tokens: 337094
- total_min: 59.599999999999994
- pass1_tok_per_s: 307
- pass2_tok_per_s: 245

## Local re-verification

- every sample re-checked locally with `teacher.verify` (gold and steps from data/train.csv): 207 of 6324 flags differ from Colab's (first failed local check: {'no_needless_rounding': 203, 'from_statement': 4}; `no_needless_rounding` and `from_statement` are applied locally only)
- re-derived verified examples DIFFER from Colab's teacher_sft.jsonl (1448 vs 1517: the local `no_needless_rounding` and `from_statement` checks); plus 554 `*_nosteps` fallback examples
- train-part problems attempted: 1126 of 1126
- validation rows in the teacher files: 0 (asserted)
