"""Re-verify the Colab teacher outputs locally and write the stats and the SFT file (CPU only).

    python scripts/teacher_report.py [--data-dir data] [--results-dir results] [--train-data-dir train_data]

Reads data/teacher_raw.jsonl and data/teacher_sft.jsonl (and data/teacher_log.json if present), re-runs every check
of teacher.verify with gold answers and steps from data/train.csv (not from the Colab file), compares the flags and
the selected solutions with Colab's, then writes results/teacher_stats.md and train_data/teacher_sft.jsonl (the
locally re-derived selection). Fails if any teacher row is a validation row.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))
from hw4_data import split_val  # noqa: E402
from teacher import SFT_FALLBACK, read_jsonl, select_sft, stats_markdown, verify_many  # noqa: E402


def reverify(raw: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    """raw with every check re-run locally; Colab's flags kept as colab_ok / colab_reasons."""
    info = rows.set_index("id")
    items = [{"text": r["text"], "gold": info.at[r["id"], "answer"], "steps": info.at[r["id"], "steps"],
              "n_tokens": r["n_tokens"], "statement": info.at[r["id"], "statement"]} for r in raw.to_dict("records")]
    checks = pd.DataFrame(verify_many(items), index=raw.index)
    out = raw.rename(columns={"ok": "colab_ok", "reasons": "colab_reasons"}).drop(
        columns=[c for c in checks.columns if c in raw.columns and c not in ("ok", "reasons")])
    return pd.concat([out, checks], axis=1)


def check_only(raw: pd.DataFrame, rows: pd.DataFrame, val: pd.DataFrame) -> None:
    """Coverage and verified rates of a partial teacher_raw.jsonl (Colab flags and local re-check)."""
    assert not set(raw["id"]) & set(val["id"]), "validation rows in teacher_raw.jsonl"
    checked = reverify(raw, rows)
    print(f"problems {raw['id'].nunique()} of {len(rows)} train-part rows | samples {len(raw)} | "
          f"flags differing from Colab: {int((checked['ok'] != checked['colab_ok'].astype(bool)).sum())}")
    by_pass = checked.groupby("pass").agg(problems=("id", "nunique"), samples=("id", "size"),
                                         verified=("ok", "mean"), exec_correct=("exec_correct", "mean"))
    by_pass["solved_problems"] = checked[checked["ok"]].groupby("pass")["id"].nunique()
    print(by_pass.round(3).to_string())
    first = checked[(checked["pass"] == 1) & (checked["sample"] == 0)]
    print(f"first-sample accuracy (executed answer = gold): {first['exec_correct'].mean():.3f} over {len(first)}")
    rejected = checked[~checked["ok"]]
    print("rejected, first failed check:", rejected["reasons"].map(lambda r: r[0]).value_counts().to_dict())
    print("rejected, any failed check:  ", pd.Series([c for r in rejected["reasons"] for c in r]).value_counts().to_dict())
    print("SFT examples if the run stopped here:", len(select_sft(checked, rows, fallback=SFT_FALLBACK)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--train-data-dir", type=Path, default=ROOT / "train_data")
    parser.add_argument("--check-only", action="store_true",
                        help="partial run: print coverage and verified rates (re-checked locally), write nothing")
    args = parser.parse_args()

    train = pd.read_csv(args.data_dir / "train.csv", dtype={"id": str, "answer": str}, keep_default_na=False)
    rows, val = split_val(train, ROOT / "results" / "val_ids.json")
    raw = read_jsonl(args.data_dir / "teacher_raw.jsonl").drop_duplicates(["id", "pass", "sample"], keep="last")
    if args.check_only:
        return check_only(raw, rows, val)
    colab_sft = read_jsonl(args.data_dir / "teacher_sft.jsonl")
    for name, df in (("teacher_raw", raw), ("teacher_sft", colab_sft)):
        leaked = set(df["id"]) & set(val["id"])
        assert not leaked, f"{name} has {len(leaked)} validation rows"
        assert set(df["id"]) <= set(rows["id"]), f"{name} has ids that are not in train.csv"

    checked = reverify(raw, rows)
    mismatch = checked[checked["ok"] != checked["colab_ok"].astype(bool)]
    sft = select_sft(checked, rows, fallback=SFT_FALLBACK)
    key = ["id", "solution"]
    strict = sft[~sft["source"].str.endswith("_nosteps")]  # Colab selected verified samples only
    same_sft = (len(strict) == len(colab_sft)
                and strict[key].sort_values(key).reset_index(drop=True).equals(
                    colab_sft[key].sort_values(key).reset_index(drop=True)))
    log_path = args.data_dir / "teacher_log.json"
    timings = json.loads(log_path.read_text()).get("timings") if log_path.exists() else None
    md = stats_markdown(checked, sft, rows, timings)
    md += "\n" + "\n".join(["## Local re-verification", "",
                     f"- every sample re-checked locally with `teacher.verify` (gold and steps from data/train.csv): "
                     f"{len(mismatch)} of {len(checked)} flags differ from Colab's (first failed local check: "
                     f"{mismatch['reasons'].map(lambda r: r[0] if r else 'passed').value_counts().to_dict()}; "
                     "`no_needless_rounding` and `from_statement` are applied locally only)",
                     f"- re-derived verified examples {'equal' if same_sft else 'DIFFER from'} Colab's teacher_sft.jsonl "
                     f"({len(strict)} vs {len(colab_sft)}: the local `no_needless_rounding` and `from_statement` "
                     "checks); plus "
                     f"{len(sft) - len(strict)} `*_nosteps` fallback examples",
                     f"- train-part problems attempted: {raw['id'].nunique()} of {len(rows)}",
                     "- validation rows in the teacher files: 0 (asserted)", ""])
    args.results_dir.mkdir(parents=True, exist_ok=True)
    (args.results_dir / "teacher_stats.md").write_text(md)
    args.train_data_dir.mkdir(parents=True, exist_ok=True)
    sft.to_json(args.train_data_dir / "teacher_sft.jsonl", orient="records", lines=True, force_ascii=False)

    print(f"samples {len(checked)} | verified {int(checked['ok'].sum())} | flags differing from Colab: {len(mismatch)}"
          f" | SFT {len(sft)} examples, {sft['id'].nunique()}/{len(rows)} problems | same as Colab: {same_sft}")
    for r in mismatch.head(3).to_dict("records"):
        print(f"  {r['id']} pass {r['pass']} sample {r['sample']}: colab {r['colab_reasons']} -> local {r['reasons']}")
    print("wrote", args.results_dir / "teacher_stats.md", args.train_data_dir / "teacher_sft.jsonl")


if __name__ == "__main__":
    main()
