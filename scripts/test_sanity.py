"""Sanity check of a tool-strategy test run against its val run: is a val/test difference a pipeline issue?

Compares, on val and on test: answer sources (executed code / fallback to the model's "Відповідь:" line / none),
program errors (the failed test programs are re-run in the sandbox, since test_raw keeps no error column), unparsed
answers, signs of outputs cut at max_tokens (unclosed code block, no "Відповідь:" line, length), and the answer-form
mix (integer / decimal / fraction) against train. Writes results/test_sanity_<run>.md.

    python scripts/test_sanity.py [--run sft_A_teacher] [--strategy tool_cot] [--submission submission_sft_A.csv]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from answer_format import FORMS, answer_form, form_shares  # noqa: E402
from answer_utils import ANSWER_RE  # noqa: E402
from hw4_data import load_data, split_val  # noqa: E402
from tool_exec import execute_many, extract_code_blocks  # noqa: E402

MAMAY = "MamayLM-Gemma-3-4B-IT-v1.0"


def md_table(df: pd.DataFrame) -> str:
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(map(str, row)) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def output_checks(raw: pd.Series, source: pd.Series, pred: pd.Series) -> dict:
    """Counts of the failure signs in one run's outputs."""
    raw = raw.fillna("")
    n = len(raw)
    count = lambda mask: f"{int(mask.sum())} ({100 * mask.mean():.2f}%)"  # noqa: E731
    return {"rows": n, "answer from executed code": count(source == "code"),
            "fallback to the Відповідь line": count(source == "fallback"), "no answer (unparsed)": count(pred.isna()),
            "unclosed code block": count(raw.str.count("```") % 2 == 1),
            "no closed code block": count(raw.map(lambda s: not extract_code_blocks(s))),
            "no Відповідь line": count(~raw.map(lambda s: bool(ANSWER_RE.search(s)))),
            "output chars, median / p99 / max": f"{int(raw.str.len().median())} / "
                                                f"{int(raw.str.len().quantile(0.99))} / {raw.str.len().max()}"}


def form_counts(answers: pd.Series) -> pd.Series:
    return answers.map(answer_form).value_counts().reindex(list(FORMS), fill_value=0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", default="sft_A_teacher")
    parser.add_argument("--strategy", default="tool_cot")
    parser.add_argument("--submission", default="submission_sft_A.csv")
    parser.add_argument("--compare", default="submission_final_mamay_cot_sc8.csv", help="another submission file")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    raw_dir, sub_dir = ROOT / "results" / "raw", ROOT / "results" / "submissions"

    train, test, _ = load_data(args.data_dir)
    train_part, _ = split_val(train, ROOT / "results" / "val_ids.json")
    val = pd.read_csv(raw_dir / f"val_{MAMAY}__{args.run}_{args.strategy}.csv",
                      dtype={"id": str, "answer": str, "pred": str, "pred_statement": str})
    tst = pd.read_csv(raw_dir / f"test_raw_{MAMAY}__{args.run}_{args.strategy}.csv", dtype={"id": str, "pred": str})
    tst = tst.merge(test[["id", "skill"]], on="id", how="left")
    sub = pd.read_csv(sub_dir / args.submission, dtype={"id": str, "answer": str}).merge(test[["id", "skill"]], on="id")
    other = pd.read_csv(sub_dir / args.compare, dtype={"id": str, "answer": str}).merge(test[["id", "skill"]], on="id")

    checks = pd.DataFrame({"val": output_checks(val["raw"], val["source"], val["pred"]),
                           "test": output_checks(tst["raw"], tst["source"], tst["pred"])})

    failed = tst[tst["source"] != "code"]
    errors = [r.error or "" for r in execute_many(failed["raw"].fillna("").tolist())]
    failed = failed.assign(error=[e.split(":")[0] + ": " + e.split(":", 1)[1].strip()[:45] if ":" in e else e
                                  for e in errors])
    err_table = (failed.groupby(["skill", "error"]).size().rename("test rows").reset_index()
                 .assign(**{"skill test rows": lambda d: d["skill"].map(test["skill"].value_counts())}))
    val_err = val.loc[val["source"] != "code", ["skill", "exec_error"]]

    shares = form_shares(train_part)[list(FORMS)]
    expected = shares.mul(test["skill"].value_counts(), axis=0).sum()
    pct = lambda s, n: (100 * s / n).round(1)  # noqa: E731
    forms = pd.DataFrame({"train (non-val) answers": pct(form_counts(train_part["answer"]), len(train_part)),
                          "val gold": pct(form_counts(val["answer"]), len(val)),
                          "val predictions": pct(form_counts(val["pred_statement"]), len(val)),
                          "test, expected from train (per-skill shares × test skill mix)": pct(expected, len(test)),
                          f"test {args.submission}": pct(form_counts(sub["answer"]), len(sub)),
                          f"test {args.compare}": pct(form_counts(other["answer"]), len(other))}).T
    # skills where a test file has fraction answers although train has none in that skill
    no_frac = shares.index[shares["fraction"] == 0]
    stray = pd.DataFrame({name: d[d["skill"].isin(no_frac) & (d["answer"].map(answer_form) == "fraction")]["skill"]
                          .value_counts() for name, d in ((args.submission, sub), (args.compare, other))}).fillna(0)
    stray = stray.astype(int).rename_axis("skill (no fraction answers in train)").reset_index()

    md = "\n".join([
        f"# Test sanity check: {args.run} {args.strategy} (val vs test)", "",
        "Signs of a pipeline problem, on the val run and the test run of the same model and prompt. vLLM finish "
        "reasons are not saved, so a cut at max_tokens (1024) is detected by its traces: an unclosed code block, a "
        "missing \"Відповідь:\" line, or outputs near the length limit.", "",
        md_table(checks.rename_axis("check").reset_index()), "",
        "## Programs that failed (answer taken from the Відповідь line)", "",
        md_table(err_table) if len(err_table) else "None.", "",
        "Val: " + ("; ".join(f"{s}: {e}" for s, e in val_err.itertuples(index=False)) or "none") + ".", "",
        "## Answer forms (% of rows)", "",
        md_table(forms.rename_axis("answers").reset_index()), "",
        "## Fraction answers in skills whose train answers are never fractions (test rows)", "",
        md_table(stray) if len(stray) else "None.", ""])
    out = ROOT / "results" / f"test_sanity_{args.run}.md"
    out.write_text(md)
    print(md)


if __name__ == "__main__":
    main()
