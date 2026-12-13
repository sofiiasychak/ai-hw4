"""Model outputs -> canonical answers, and self-consistency votes."""
from __future__ import annotations

import pandas as pd

from answer_format import to_form
from answer_utils import extract_answer, majority_vote, normalize
from tool_exec import execute_many

SOURCES = ("code", "text", "fallback", "none")


def predict(texts: list[str], tool: bool, workers: int = 4) -> pd.DataFrame:
    """One row per output: pred, source, code_ok and exec_error."""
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
    # keeps None
    return pd.DataFrame(rows, columns=["pred", "source", "code_ok", "exec_error"], dtype=object)


def source_rates(pred: pd.DataFrame) -> dict[str, float | None]:
    """Share of answers from executed code and from the fallback."""
    src = pred["source"]
    if (src == "text").any():  # text strategy
        return {"code_rate": None, "fallback_rate": None}
    return {"code_rate": round(float((src == "code").mean()), 4),
            "fallback_rate": round(float(src.isin(["fallback", "none"]).mean()), 4)}


def vote_curve(sample_preds: list[list], greedy: list, ns=(1, 4, 8)) -> dict[int, list]:
    """n -> majority vote over the first n samples of each question."""
    return {n: [majority_vote(samples[:n], prefer=g)[0] for samples, g in zip(sample_preds, greedy)]
            for n in ns}


def sc_answers(sample_preds: list[list], greedy: list, forms: list, rules: dict[str, str]) -> pd.DataFrame:
    """Self-consistency vote over answers normalized to their statement's form."""
    rows = []
    for samples, g, form in zip(sample_preds, greedy, forms):
        rule = rules.get(form)
        g_norm = normalize(to_form(g, rule)) if g is not None else None
        answer, share = majority_vote([to_form(a, rule) if a is not None else None for a in samples], prefer=g_norm)
        if answer is None:
            answer = g_norm
        rows.append({"answer": answer, "share": round(share, 3), "greedy": g_norm, "agrees": answer == g_norm})
    return pd.DataFrame(rows, columns=["answer", "share", "greedy", "agrees"])
