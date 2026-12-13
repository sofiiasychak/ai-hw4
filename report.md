---
title: Homework 4 — Ukrainian School Math with Small LLMs
author: Sofiia Sychak
course: Artificial Intelligence · UCU
date: 2026-12-13
---

## Setup

The task is to make a 4B model (Gemma-3-4B-it or MamayLM-Gemma-3-4B-IT) solve Ukrainian grade-5 math problems (29 skills; 1,526 train, 3,561 test rows; metric: exact-match accuracy on the canonical answer form). All comparisons use **one fixed validation split of 400 train rows** (stratified by skill, seed 42, `results/val_ids.json`); the remaining 1,126 rows ("train part") are the only source of few-shot examples and training data. With n = 400 the 95% interval is about ±3 pp, so paired methods are compared with a McNemar test. Hardware: Kaggle 2×T4. vLLM refuses float16 for Gemma 3 and T4 has no bfloat16, so inference ran in **float32 with tensor parallelism 2** and FlexAttention. All answers pass through one normalizer (`src/answer_utils.py`) that writes integers, dot decimals and reduced fractions.

## Inference and prompting

Both models were evaluated on the same split with five greedy strategies: *direct* (answer only), *CoT* (Ukrainian step-by-step prompt ending in `Відповідь: X`), *few-shot* (3 train-part examples of the same skill), *tool* (the model writes Python, which we execute in a sandbox with `Decimal`/`Fraction` and `ROUND_HALF_UP`) and *tool_cot* (short reasoning, then code). Self-consistency (n = 8, T = 0.7, top-p 0.95, majority vote, ties → greedy) was run on MamayLM CoT (Table A1).

- Reasoning matters: direct gives 64–70%, CoT 85–87%. On CoT the two models are tied (McNemar p = 0.43).
- **Self-consistency is the best prompting method: MamayLM 86.8% → 95.2%.** A single sample at T = 0.7 is worse than greedy (82.8%), but voting over 8 diverse samples gains 8.4 pp.
- Tool use helps Gemma (84.8% → 89.2% with tool_cot, the best greedy result) but hurts MamayLM (81.2%). The error analysis (`results/tool_error_analysis.md`) shows why: MamayLM added rounding code to problems that never ask for rounding (58 of its 89 *tool* errors). Few-shot also broke MamayLM (70.0%) while Gemma used it well (82.2%).

**Errors.** The baseline (MamayLM CoT, 86.0%) fails on *computation*, not reasoning: the worst skills are multi-digit addition (44%), decimal subtraction (50%), rounding (50%) and divisibility tests (63%). 29% of wrong answers equal a dataset *typical error*, mostly digits after the decimal point read as a whole number and digits cut off instead of rounded. What we did: moved arithmetic to Python (tool use, then SFT), voted over samples, and added an answer-form normalization by the statement's notation (decimal vs common fraction; a rule fitted on the train part that never computes the answer), which fixed 3 form errors (+0.75 pp). A per-skill form rule changed nothing and was dropped.

## Fine-tuning

**Data: distillation from Qwen3-4B** (teacher only, thinking disabled; vLLM on a Colab T4). For every train-part problem the teacher wrote 4 solutions in the *tool_cot* format, with exactly the student's inference prompt. Problems without a verified solution got a second pass with the dataset `hints` in the teacher prompt only (hints never enter the training text). **Verification**: the program is executed in the sandbox and must return the gold answer, the `Відповідь` line must equal gold, every `steps` value must appear in the solution, plus checks for Ukrainian text, length, no `round()`, no needless rounding, and that the answer is computed from the statement numbers. Of 6,324 samples, 2,372 passed; the teacher's first sample was correct for 91.5% of problems (`results/teacher_stats.md`). **SFT A** uses 2,003 examples for 1,074 of 1,126 problems: 1,449 fully verified plus 554 with a correct executed answer that failed only the `steps` check.

**Method**: LoRA SFT of **MamayLM** with Unsloth (4-bit base, QLoRA), r = 16, alpha = 32, dropout 0, all attention and MLP projections, lr 2e-4 (cosine, 3% warmup), **2 epochs**, effective batch 16, max length 1,024, loss on responses only, 5% held out for loss (238 steps, 86 min on T4; `images/sft_loss.png`).

**Result: 98.0% on validation (tool_cot, greedy) vs 95.2% for the best prompt** (SC n = 8; McNemar 17 vs 6, p = 0.035) and vs 81.2% for the same model and format before training. The adapter is public: [ssychak/mamaylm-4b-ukr-math5-lora](https://huggingface.co/ssychak/mamaylm-4b-ukr-math5-lora).

## Bonus

1. **Distillation from Qwen3 into MamayLM** (above): +16.8 pp in the same format.
2. **Data ablation.** SFT B uses the same notebook and hyperparameters but only the 1,449 fully verified examples. It reaches **99.75% on validation vs 98.0% for SFT A** (8 vs 1 discordant, p = 0.039): solutions with a correct answer but incomplete steps slightly hurt, so data quality mattered more than quantity. SFT B was evaluated on validation only (no test run).

## What worked, what did not

The largest gain came from **fine-tuning on verified teacher solutions** (81.2% → 98.0% in the tool format; +11 pp over the CoT baseline); among inference methods, self-consistency (+8.4 pp). It works because the model reasons well but computes badly: Python does the exact arithmetic and SFT teaches the model to write correct code. Did not work: tool use and few-shot for MamayLM, the per-skill form rule, a larger vLLM batch (64 sequences: same accuracy, slower), and float16 inference for Gemma 3.

## Final model and submissions

Both final Kaggle selections were chosen on validation: **SFT A, tool_cot greedy** (val 98.0%; public 0.983, private **0.974**) and **MamayLM CoT + SC n = 8** (val 95.2%; public 0.936, private 0.940). The baseline submission (MamayLM CoT greedy) scored 0.827 public. The private ranking agrees with validation.

## Appendix

### A1. Validation accuracy, % (400 rows, statement normalization)

| strategy | Gemma-3-4B | MamayLM |
|---|---|---|
| direct | 64.5 | 69.8 |
| CoT | 84.8 | 86.8 |
| few-shot CoT | 82.2 | 70.0 |
| tool | 86.8 | 77.8 |
| tool_cot | **89.2** | 81.2 |
| CoT + SC n = 1 / 4 / 8 | — | 82.8 / 93.5 / **95.2** |
| SFT A (tool_cot) | — | **98.0** |
| SFT A (CoT prompt) | — | 91.8 |
| SFT B, verified only (tool_cot) | — | **99.75** |

### A2. Teacher data

| | problems | samples | verified |
|---|---|---|---|
| pass 1 (no hints) | 1,126 | 4,504 | 2,081 |
| pass 2 (hints) | 455 | 1,820 | 291 |
| SFT A / SFT B examples | 1,074 / 792 | 2,003 / 1,449 | |

### A3. Figures

![Per-skill accuracy, CoT vs best strategy](images/per_skill.png)

![SFT A training and held-out loss](images/sft_loss.png)

### A4. Repository and reproduction

`src/` shared code (normalizer, prompts, sandbox, vLLM runtime, teacher checks, SFT), `notebooks/` Kaggle notebooks run in order 01 → 02 → 04 → 04b → 05 (`notebooks/executed/` keeps outputs), `colab/03_teacher_colab.ipynb` teacher data, `kaggle/` kernel settings, `results/` logs (`results.jsonl`) and tables, `scripts/` report builders, `tests/` pytest. Kaggle: GPU T4 ×2, internet on, competition data and the `hw4-src` dataset attached; the Gemma weights come from Kaggle Models.

**Data and acknowledgements.** Kmit Math 5 (CC BY 4.0) via the course competition; teacher Qwen3-4B (Apache 2.0); Gemma terms apply to the adapter. Libraries: vLLM, Unsloth, TRL, PEFT, transformers. Claude Code was used as a coding assistant; all experiments, data checks and decisions are documented in `results/`.
