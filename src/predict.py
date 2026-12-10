"""Model outputs -> canonical answers for each prompting strategy, and self-consistency votes.

Text strategies: the answer is the model's last "Відповідь: ..." line (answer_utils.extract_answer).
Tool strategies (program of thought): the model's Python block is run in the sandbox (tool_exec); when it fails or
prints no number, the answer falls back to the model's own "Відповідь:" line.
"""
from __future__ import annotations

import pandas as pd

from answer_utils import extract_answer, majority_vote
from tool_exec import execute_many

SOURCES = ("code", "text", "fallback", "none")  # where an answer came from


def predict(texts: list[str], tool: bool, workers: int = 4) -> pd.DataFrame:
    """One row per output: pred, source (see SOURCES), code_ok and exec_error (tool strategies only)."""
    if not tool:
        preds = [extract_answer(t) for t in texts]
        rows = [(p, "text" if p is not None else "none", None, None) for p in preds]
        return _frame(rows)
    rows = []
    for text, run in zip(texts, execute_many(texts, workers=workers)):
        if run.ok and run.answer is not None:
            rows.append((run.answer, "code", True, None))
        else:
            fallback = extract_answer(text)
            rows.append((fallback, "fallback" if fallback is not None else "none", run.ok,
                         run.error or "no answer printed"))
    return _frame(rows)


def _frame(rows) -> pd.DataFrame:
    # object dtype keeps None as None (pandas 3 would turn missing answers in a string column into NaN)
    return pd.DataFrame(rows, columns=["pred", "source", "code_ok", "exec_error"], dtype=object)


def source_rates(pred: pd.DataFrame) -> dict[str, float | None]:
    """Tool strategies: share of answers from executed code, and of outputs whose code failed (fallback used)."""
    src = pred["source"]
    if (src == "text").any():  # a text strategy: no code was run
        return {"code_rate": None, "fallback_rate": None}
    return {"code_rate": round(float((src == "code").mean()), 4),
            "fallback_rate": round(float(src.isin(["fallback", "none"]).mean()), 4)}


def vote_curve(sample_preds: list[list], greedy: list, ns=(1, 4, 8)) -> dict[int, list]:
    """n -> majority vote over the first n samples of each question (ties -> the greedy answer)."""
    return {n: [majority_vote(samples[:n], prefer=g)[0] for samples, g in zip(sample_preds, greedy)]
            for n in ns}
