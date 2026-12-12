"""SFT data (Step 4): verified teacher solutions -> chat examples in the student's tool_cot format.

Shared by notebooks/04_sft.ipynb (the Unsloth/TRL training itself stays in the notebook). Only verified teacher
solutions are used (train part only, never val rows); problems without one are left out: we never write solutions.
The user turn is exactly the inference prompt (teacher.student_messages), so the student learns its own format.
"""
from __future__ import annotations

import random

import pandas as pd

from teacher import read_jsonl, student_messages


def load_sft_examples(path, train_part: pd.DataFrame, val_ids) -> pd.DataFrame:
    """teacher_sft.jsonl rows, checked: no validation row, only train-part ids, answers equal train.csv's."""
    df = read_jsonl(path)
    if df.empty:
        raise ValueError(f"no examples in {path}")
    df["id"] = df["id"].astype(str)
    leaked = set(df["id"]) & set(map(str, val_ids))
    assert not leaked, f"{len(leaked)} validation rows in the SFT data"
    gold = train_part.set_index("id")["answer"]
    assert set(df["id"]) <= set(gold.index), "SFT ids that are not in the train part"
    assert (df["answer"].astype(str).values == gold.loc[df["id"]].values).all(), "SFT answers differ from train.csv"
    return df.reset_index(drop=True)


def holdout_split(df: pd.DataFrame, frac: float = 0.05, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(train, holdout): whole problems are held out (both solutions of a problem stay together) until the holdout
    has at least `frac` of the examples. The holdout is for the loss curve only."""
    ids = sorted(df["id"].unique())
    random.Random(seed).shuffle(ids)
    target, held, n = frac * len(df), set(), 0
    sizes = df["id"].value_counts()
    for problem_id in ids:
        if n >= target:
            break
        held.add(problem_id)
        n += int(sizes[problem_id])
    is_held = df["id"].isin(held)
    return df[~is_held].reset_index(drop=True), df[is_held].reset_index(drop=True)


def to_messages(statement: str, solution: str) -> list[dict]:
    """One training conversation: the inference prompt, then the teacher's verified solution."""
    return student_messages(statement) + [{"role": "assistant", "content": solution}]


def coverage(sft: pd.DataFrame, train_part: pd.DataFrame) -> pd.DataFrame:
    """Per skill: train-part problems, problems with a verified solution, examples, coverage %."""
    cov = train_part.groupby("skill").agg(problems=("id", "nunique"))
    cov["covered"] = sft.groupby("skill")["id"].nunique().reindex(cov.index).fillna(0).astype(int)
    cov["examples"] = sft.groupby("skill").size().reindex(cov.index).fillna(0).astype(int)
    cov["coverage %"] = (100 * cov["covered"] / cov["problems"]).round(1)
    return cov.sort_values("coverage %")


def model_card(base_model: str, run: str, config: dict, data: dict, results: dict | None = None) -> str:
    """README.md for the LoRA adapter (draft: validation results are added after evaluation)."""
    lines = ["---", f"base_model: {base_model}", "library_name: peft", "language:", "- uk", "tags:", "- lora",
             "- unsloth", "- math", "license: gemma", "---", "",
             f"# {run}: LoRA adapter for {base_model.split('/')[-1]} (Ukrainian grade-5 math)", "",
             "A QLoRA adapter (Unsloth, 4-bit base, float32 compute: Unsloth does not train Gemma 3 in fp16) that teaches the model to solve Ukrainian grade-5 math problems in "
             "the `tool_cot` format: a short explanation in Ukrainian, one Python block that computes `answer` "
             "exactly (`Decimal` / `Fraction`, rounding half up only when asked), then `Відповідь: X`. The program is "
             "run in a sandbox and its printed value is the answer.", "",
             "## Data", "",
             f"- {data.get('examples')} training examples for {data.get('problems')} problems of the competition's "
             "train split (the 400 validation rows excluded); up to 2 solutions per problem.",
             "- Solutions were written by Qwen/Qwen3-4B as a teacher (thinking off) and kept only if verified: the "
             "program runs and returns the gold answer, the answer line matches, all intermediate values of the "
             "dataset are present, Ukrainian text, < 700 tokens, no rounding unless the problem asks for it. For "
             "problems with no such solution, solutions that pass every check except the intermediate values are "
             "used (the dataset's values for column arithmetic are digits a program never prints). Problems without "
             "either are left out.",
             f"- {data.get('holdout_examples')} examples held out for the loss curve only.", "",
             "## Training", "", *[f"- {k}: {v}" for k, v in config.items()], ""]
    if results:
        lines += ["## Validation (400 rows of the train split, greedy)", "",
                  "| prompt | accuracy |", "|---|---|", *[f"| {k} | {v} |" for k, v in results.items()], ""]
    else:
        lines += ["## Validation", "", "(draft: added after evaluation)", ""]
    lines += ["## Use", "", "Load the base model and this adapter with PEFT, or serve the merged weights with vLLM "
              "(float32 on T4). Build the prompt with the same `tool_cot` instructions as in training.", ""]
    return "\n".join(lines)
