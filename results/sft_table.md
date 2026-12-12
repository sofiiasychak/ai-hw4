# SFT sft_A_teacher: validation (400 rows, statement normalization)

LoRA adapter on Hugging Face (public): https://huggingface.co/ssychak/mamaylm-4b-ukr-math5-lora

| configuration | val % |
|---|---|
| SFT sft_A_teacher · tool_cot greedy | 98.0 |
| SFT sft_A_teacher · cot greedy | 91.8 |
| MamayLM cot SC n=8 | 95.2 |
| Gemma tool_cot greedy | 89.2 |
| MamayLM tool_cot greedy (before SFT) | 81.2 |
| MamayLM cot greedy (before SFT) | 86.8 |

## Paired comparisons (McNemar, same 400 rows)

| SFT | vs | SFT % | other % | only SFT right | only other right | McNemar p |
|---|---|---|---|---|---|---|
| tool_cot greedy | MamayLM cot SC n=8 | 98.0 | 95.2 | 17 | 6 | 0.0347 |
| tool_cot greedy | Gemma tool_cot greedy | 98.0 | 89.2 | 40 | 5 | <0.0001 |
| tool_cot greedy | MamayLM tool_cot greedy (before SFT) | 98.0 | 81.2 | 71 | 4 | <0.0001 |
| tool_cot greedy | MamayLM cot greedy (before SFT) | 98.0 | 86.8 | 52 | 7 | <0.0001 |
| cot greedy | MamayLM cot greedy (before SFT) | 91.8 | 86.8 | 41 | 21 | 0.0151 |
| cot greedy | MamayLM cot SC n=8 | 91.8 | 95.2 | 12 | 26 | 0.0336 |

## The five arithmetic skills covered only by the steps-only fallback (accuracy %, 14–16 rows each: noisy)

| skill | n | SFT tool_cot | SFT cot | MamayLM cot SC n=8 | Gemma tool_cot greedy | MamayLM tool_cot greedy (before SFT) | MamayLM cot greedy (before SFT) | Δ SFT tool_cot vs MamayLM tool_cot | Δ SFT tool_cot vs MamayLM SC n=8 |
|---|---|---|---|---|---|---|---|---|---|
| N-ADD-MULTI | 16 | 100.0 | 87.5 | 87.5 | 100.0 | 100.0 | 43.8 | +0.0 | +12.5 |
| N-SUB-MULTI | 16 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 87.5 | +0.0 | +0.0 |
| N-DIV-MULTI | 15 | 100.0 | 86.7 | 100.0 | 100.0 | 26.7 | 100.0 | +73.3 | +0.0 |
| D-ADD | 14 | 100.0 | 85.7 | 100.0 | 100.0 | 100.0 | 100.0 | +0.0 | +0.0 |
| D-SUB | 16 | 100.0 | 81.2 | 100.0 | 100.0 | 100.0 | 50.0 | +0.0 | +0.0 |
