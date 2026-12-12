---
title: Homework 1 -- Your Title Here
author: John Doe
course: Artificial Intelligence · UCU
date: 2026-10-12
---

## Introduction

Write your report here using regular **Markdown**. This text is an example — replace it.

## Method

Inline math works with single dollars: $f(x) = \sigma(Wx + b)$. Display math uses double dollars:

$$
\mathcal{L}(\theta) = -\frac{1}{N}\sum_{i=1}^{N} y_i \log \hat{y}_i
$$

Code blocks are highlighted:

```python
def accuracy(y_true, y_pred):
    return (y_true == y_pred).mean()
```

## Results

| Model    | Accuracy | F1   |
|----------|----------|------|
| Baseline | 0.71     | 0.68 |
| Ours     | 0.84     | 0.82 |

Images go into the `images/` folder:

<!-- ![Training loss](images/loss.png) -->

## Fine-tuned model on Hugging Face

The best model, SFT A, is public as a LoRA adapter for `INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0`:
[ssychak/mamaylm-4b-ukr-math5-lora](https://huggingface.co/ssychak/mamaylm-4b-ukr-math5-lora). It was trained on
verified Qwen3-4B teacher solutions in the `tool_cot` format (explanation, a Python program that computes the answer,
`Відповідь: X`). Validation (400 rows, greedy, statement normalization): `tool_cot` 0.980, `cot` 0.9175. Kaggle public
leaderboard: 0.98314.

## Conclusion

> Summarize your findings here.
