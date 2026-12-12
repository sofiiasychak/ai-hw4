# Kaggle submissions

Public leaderboard = 30% of test (n ≈ 1068); private = the other 70%. Methods are selected on the fixed validation
split (`results/val_ids.json`, n = 400) only, never on public scores.

| date (Kyiv) | file | model / method | val acc | public | how submitted |
|---|---|---|---|---|---|
| 2026-12-10 | `submission_MamayLM-Gemma-3-4B-IT-v1.0__cot_uk_v1.csv` (kernel `hw4-01-baseline-mamay`, v5) | MamayLM, zero-shot CoT, greedy, fp32 (01 baseline) | 0.8600 | 0.82677 | manually, from the kernel's Output tab |

## Ready, not submitted (waiting for the user's decision)

- `submission_final_mamay_cot_sc8.csv` (kernel `hw4-05-final-mamay`, v1, 2026-12-11): MamayLM, zero-shot CoT,
  self-consistency n=8 (T=0.7, top-p 0.95) with greedy tie-break, statement normalization; val 0.9525 (02 `sc8_cot`,
  same procedure). All 3561 rows answered, submission checks passed; 87.4% of answers equal the greedy answer.

- `submission_sft_A.csv` (kernel `hw4-04-sft-eval-mamay`, v3, 2026-12-12): MamayLM + SFT A LoRA (Qwen3-4B teacher
  distillation), `tool_cot`, greedy, statement normalization; val 0.9800 (McNemar vs the SC n=8 run: 17 vs 6,
  p = 0.035). All 3561 rows answered, submission checks passed; 92.4% of answers equal the SC n=8 file.

## Notes

- **01 baseline MamayLM, val–public gap of 3.3 pp is within sampling noise.** 95% intervals: val 0.860 ± 0.034
  (n = 400), public 0.827 ± 0.023 (n ≈ 1068); the difference has SE ≈ 0.021 (z ≈ 1.6, p ≈ 0.11). We keep selecting on
  val only.
- **No Gemma 01 baseline submission.** The Gemma 01 run was dropped to save a run while the Kaggle T4 queue was slow
  (2026-12-10); Gemma's baseline is the `cot` strategy of `hw4-02-prompting-gemma` (same prompt and greedy decoding as
  01), evaluated on val only.
