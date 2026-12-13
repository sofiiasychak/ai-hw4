---
title: Homework 4 — Ukrainian School Math with Small LLMs
author: Sofiia Sychak
course: Artificial Intelligence · UCU
date: 2026-12-13
---

## Task and setup

The task is to make a small language model solve Ukrainian math problems for grade 5. Only two models can give the answers: Gemma-3-4B and MamayLM. MamayLM is Gemma-3-4B with more training on Ukrainian text. The data has 1,526 training problems and 3,561 test problems in 29 skills. The metric is accuracy: the share of problems with an exactly correct answer.

I kept 400 training problems as a fixed validation set. I used this set for all comparisons. I did not use it for examples or for training. The other 1,126 problems are the "train part". With 400 problems, the uncertainty is about ±3 percentage points. Thus, to compare two methods, I used a paired statistical test (McNemar) on the same problems.

I ran all models on Kaggle with two T4 GPUs. Gemma 3 does not work in 16-bit precision on this GPU. Thus, I used 32-bit precision and split the model between the two GPUs. One function writes every answer in the correct form: an integer, a decimal with a dot, or a reduced fraction.

## Prompting

I tested five prompts on both models. In "direct", the model gives only the answer. In "CoT" (chain of thought), the model solves step by step and then writes "Відповідь: X". In "few-shot", the prompt also has three solved examples of the same skill. In "tool", the model writes a short Python program, and I run it to get the answer. In "tool_cot", the model first explains the solution and then writes the program. I also tested self-consistency on MamayLM: the model writes 8 different solutions, and the most frequent answer wins.

Table A1 shows the results. Step-by-step solving is important: direct answers gave 64–70%, and CoT gave 85–87%. With CoT, the two models are almost equal. Self-consistency gave the best result without training: MamayLM increased from 86.8% to 95.2%. One random solution is worse than the normal answer (82.8%), but a vote of 8 solutions is much better.

Python programs helped Gemma (89.2%, its best result) but made MamayLM worse (81.2%). The error analysis shows the cause: MamayLM added rounding to its programs when the problem did not ask for rounding. Solved examples in the prompt also made MamayLM worse (70.0%), but Gemma used them well (82.2%).

**Model errors.** The normal MamayLM model (86.0%) made most errors in calculation, not in reasoning. The weakest skills were addition of large numbers (44%), subtraction of decimals(50%), rounding (50%) and divisibility rules (63%). About 29% of wrong answers were typical errors from the dataset. For example, the model read the digits after the decimal point as a whole number, or it cut digits instead of rounding. I did three things against these errors. I let Python do the calculation. I used a vote of several solutions. I also wrote the answer in the same form as the problem (decimal or fraction). This step does not solve the problem; it only changes the form. It fixed 3 answers (+0.75 percentage points).

## Fine-tuning

I made the training data with a larger teacher model, Qwen3-4B. The rules let me use Qwen3 only as a teacher, not for test answers. The teacher solved each of the 1,126 train-part problems 4 times. Each solution had a short explanation, a Python program and the answer. When the teacher found no correct solution, it tried again with the hints from the dataset. The hints did not go into the training data.

I checked each solution automatically. I ran the program, and its answer had to be equal to the correct answer. The solution also had to contain the intermediate values from the dataset, use Ukrainian text, and not round without a reason. 2,372 of 6,324 solutions passed all checks. I trained the first model (SFT A) on 2,003 examples for 1,074 problems. Of these, 1,449 examples passed all checks, and 554 examples had the correct answer but did not show all intermediate values.

I trained MamayLM model with LoRA. LoRA trains a small set of extra weights and does not change the base model. I used the Unsloth library with a 4-bit base model. The main settings were: rank 16, alpha 32, learning rate 0.0002, 2 epochs and a batch of 16 examples. Training took 86 minutes on a T4 GPU (`images/sft_loss.png`).

The trained model got **98.0%** on the validation set. The best prompt without training got 95.2%, and the test shows that this difference is real (p = 0.035). Before training, the same model with the same prompt got only 81.2%. The model is public on Hugging Face: [ssychak/mamaylm-4b-ukr-math5-lora](https://huggingface.co/ssychak/mamaylm-4b-ukr-math5-lora).

## Bonus

My bonus is distillation from Qwen3 into MamayLM: the large model taught the small model. With the same prompt, accuracy increased by 16.8 percentage points.

I also tested the effect of the data. I trained a second model(SFT B) with the same settings, but only on the 1,449 examples that passed all checks. This model got **99.75%** on the validation set, against 98.0% for SFT A (p = 0.039). Thus, the quality of the data was more important than the quantity. I tested SFT B only on the validation set, not on Kaggle.

## What worked and what did not

Training on the checked teacher solutions gave the largest increase: from 81.2% to 98.0%. Without training, the vote of 8 solutions gave the largest increase (+8.5 percentage points). The reason is clear. The model can reason, but it makes calculation errors. Python calculates without errors, and the training teaches the model to write correct programs. Some methods did not work: Python programs and solved examples for MamayLM, a form rule per skill, a larger batch in the inference engine (same accuracy, but slower), and 16-bit precision for Gemma 3.

## Final submissions

I selected the two final submissions with the validation set, not with the public leaderboard. The first is SFT A(`submission_sft_A.csv`) with Python programs (validation 98.0%, public 0.983, private **0.974**). The second is MamayLM with a vote of 8 solutions (validation 95.2%, public 0.936, private 0.940; `submission_final_mamay_cot_sc8.csv`). The first simple submission got 0.827 on the public leaderboard. The private results agree with the validation results.


## Appendix

### A1. Validation accuracy, % (400 problems)

| prompt or model | Gemma-3-4B | MamayLM |
|---|---|---|
| direct | 64.5 | 69.8 |
| CoT | 84.8 | 86.8 |
| few-shot CoT | 82.2 | 70.0 |
| tool | 86.8 | 77.8 |
| tool_cot | **89.2** | 81.2 |
| CoT, vote of 1 / 4 / 8 solutions | — | 82.8 / 93.5 / **95.2** |
| SFT A (tool_cot) | — | **98.0** |
| SFT A (CoT prompt) | — | 91.8 |
| SFT B, checked examples only (tool_cot) | — | **99.75** |

### A2. Teacher data

| | problems | solutions | passed all checks |
|---|---|---|---|
| attempt 1 (no hints) | 1,126 | 4,504 | 2,081 |
| attempt 2 (with hints) | 455 | 1,820 | 291 |
| training examples, SFT A / SFT B | 1,074 / 792 | 2,003 / 1,449 | |

### A3. Figures

![Accuracy per skill, CoT and the best prompt](images/per_skill.png)

![SFT A training loss](images/sft_loss.png)

### A4. Repository and how to run

The folder `src/` has the shared code. The folder `notebooks/` has the Kaggle notebooks. Run them in this order: 01, 02, 04, 04b, 05. The folder `notebooks/executed/` has the executed runs of 02, 04b and 05. The file `colab/03_teacher_colab.ipynb` makes the teacher data. The folder `results/` has all logs and tables, `scripts/` makes the tables, and `tests/` has the tests. On Kaggle, use GPU T4 ×2, turn on the internet, and attach the competition data and the `hw4-src` dataset.

**Data and thanks.** The dataset is Kmit Math 5 (CC BY 4.0). The teacher is Qwen3-4B (Apache 2.0). The Gemma terms apply to the adapter. I used vLLM, Unsloth, TRL, PEFT and transformers. I used Claude Code as a coding assistant. All experiments, data checks and decisions are in `results/`.
