# SFT ablation: the steps-only fallback (sft_B_teacher_verified vs sft_A_teacher)

Same notebook and hyperparameters; SFT B trains on SFT A's file without the 554 `*_nosteps` examples (1449 teacher-verified examples, 792 problems, vs 2003 / 1074). Validation, 400 rows, statement normalization.

| model (tool_cot, greedy) | val % |
|---|---|
| SFT B (verified only) | 99.8 |
| SFT A (verified + fallback) | 98.0 |
| MamayLM (before SFT) | 81.2 |

## Paired comparisons (McNemar)

| A | B | A % | B % | only A right | only B right | McNemar p |
|---|---|---|---|---|---|---|
| SFT B (verified only) | SFT A (verified + fallback) | 99.8 | 98.0 | 8 | 1 | 0.0391 |
| SFT B (verified only) | MamayLM (before SFT) | 99.8 | 81.2 | 75 | 1 | <0.0001 |
| SFT A (verified + fallback) | MamayLM (before SFT) | 98.0 | 81.2 | 71 | 4 | <0.0001 |

## The five arithmetic skills that only the fallback covers (accuracy %, 14–16 rows each: noisy)

| skill | n | SFT B (verified only) | SFT A (verified + fallback) | MamayLM (before SFT) | Δ B − A | Δ B − before SFT |
|---|---|---|---|---|---|---|
| N-ADD-MULTI | 16 | 100.0 | 100.0 | 100.0 | +0.0 | +0.0 |
| N-SUB-MULTI | 16 | 100.0 | 100.0 | 100.0 | +0.0 | +0.0 |
| N-DIV-MULTI | 15 | 100.0 | 100.0 | 26.7 | +0.0 | +73.3 |
| D-ADD | 14 | 100.0 | 100.0 | 100.0 | +0.0 | +0.0 |
| D-SUB | 16 | 100.0 | 100.0 | 100.0 | +0.0 | +0.0 |

Other 24 skills (pooled): SFT B (verified only) 99.7%, SFT A (verified + fallback) 97.5%, MamayLM (before SFT) 80.2%.
