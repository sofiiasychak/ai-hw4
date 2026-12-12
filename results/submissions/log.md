# Kaggle submissions

Public leaderboard = 30% of test (n ≈ 1068); private = the other 70%. Methods are selected on the fixed validation
split (`results/val_ids.json`, n = 400) only, never on public scores.

| date (Kyiv) | file | model / method | val acc | public | how submitted |
|---|---|---|---|---|---|
| 2026-12-10 | `submission_MamayLM-Gemma-3-4B-IT-v1.0__cot_uk_v1.csv` (kernel `hw4-01-baseline-mamay`, v5) | MamayLM, zero-shot CoT, greedy, fp32 (01 baseline) | 0.8600 | 0.82677 | manually, from the kernel's Output tab |
| 2026-12-12 12:33 | `submission_MamayLM-Gemma-3-4B-IT-v1.0__cot_uk_v1.csv` (same file again) | MamayLM 01 baseline | 0.8600 | 0.82677 | by the user (file upload) |
| 2026-12-12 12:35 | `submission_sft_A.csv` (kernel `hw4-04-sft-eval-mamay`, v3) | MamayLM + SFT A LoRA (Qwen3-4B teacher distillation), `tool_cot`, greedy, statement normalization | 0.9800 | **0.98314** | by the user (file upload) |
| 2026-12-12 12:36 | `submission_final_mamay_cot_sc8.csv` (kernel `hw4-05-final-mamay`, v1) | MamayLM, zero-shot CoT, self-consistency n=8 (T=0.7, top-p 0.95), greedy tie-break, statement normalization | 0.9525 | 0.93632 | by the user (file upload) |

Public scores as listed by `kaggle competitions submissions` (times converted from UTC to Kyiv). The files in this folder
are byte-identical (md5) to the kernel outputs they came from.

**Final selection (by the user in the Kaggle UI): `submission_sft_A.csv` and `submission_final_mamay_cot_sc8.csv`.**

## Notes

- **01 baseline MamayLM, val–public gap of 3.3 pp is within sampling noise.** 95% intervals: val 0.860 ± 0.034
  (n = 400), public 0.827 ± 0.023 (n ≈ 1068); the difference has SE ≈ 0.021 (z ≈ 1.6, p ≈ 0.11). We keep selecting on
  val only.
- **No Gemma 01 baseline submission.** The Gemma 01 run was dropped to save a run while the Kaggle T4 queue was slow
  (2026-12-10); Gemma's baseline is the `cot` strategy of `hw4-02-prompting-gemma` (same prompt and greedy decoding as
  01), evaluated on val only.
- **Val–public gaps of the final picks are within noise, and the ranking matches val.** SFT A: val 0.980, public 0.983
  (+0.3 pp, z ≈ 0.4). SC n=8: val 0.9525, public 0.936 (−1.6 pp, SE ≈ 0.013, z ≈ 1.2, p ≈ 0.21). On public SFT A is
  4.7 pp above SC n=8; on val it is 2.75 pp above (17 vs 6 discordant rows, McNemar p = 0.035).
- **SFT A test predictions pass the pipeline sanity check** (`results/test_sanity_sft_A_teacher.md`, made by
  `scripts/test_sanity.py`): no unparsed answers and no output cut at max_tokens (every output has a closed code block
  and a "Відповідь:" line; the longest is 790 characters), code-failure fallback 0.95% on test vs 0.25% on val (34 rows,
  model errors such as `Fraction(349, 0.5)`), and an answer-form mix close to train's. Its one form anomaly,
  fraction remainders in N-DIVREM (`Fraction(a, b) % b`, 14 of 135 test rows), is a model error val shows too (2 of 15).
