"""Analyze validation runs locally (CPU only) from their raw CSVs in results/raw/.

    python scripts/analyze_run.py results/raw/val_<tag>.csv [more val CSVs ...]

Per run: headline metrics, 5 worst skills, error categories, answer-form normalization with and without
(rules fitted on non-val train answers). With two or more runs: a paired comparison of each pair.
"""
import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))

from answer_format import evaluate_form_rules, form_rules  # noqa: E402
from error_analysis import compare_runs, error_breakdown, load_val_outputs, summarize, worst_skills  # noqa: E402


def non_val_train() -> pd.DataFrame:
    train = pd.read_csv(ROOT / "data" / "train.csv", dtype={"id": str, "answer": str})
    val_ids = set(json.loads((ROOT / "results" / "val_ids.json").read_text()))
    return train[~train["id"].isin(val_ids)]


def report(path: Path, train: pd.DataFrame) -> pd.DataFrame:
    res = load_val_outputs(path)
    print(f"\n=== {path.name}")
    print(json.dumps(summarize(res), ensure_ascii=False))
    print("worst skills:\n" + worst_skills(res, k=5).round(3).to_string())
    print("wrong answers by category:", error_breakdown(res).to_dict())
    for ignore_integers in (False, True):
        rules = form_rules(train, ignore_integers=ignore_integers)
        result = evaluate_form_rules(res, rules)
        print(f"form normalization (shares over {'non-integer' if ignore_integers else 'all'} train answers):",
              json.dumps(result, ensure_ascii=False))
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("val_csv", nargs="+", type=Path)
    args = parser.parse_args()
    train = non_val_train()
    runs = {p.name: report(p, train) for p in args.val_csv}
    for (name_a, a), (name_b, b) in combinations(runs.items(), 2):
        print(f"\n=== {name_a} vs {name_b}\n" + json.dumps(compare_runs(a, b)))


if __name__ == "__main__":
    main()
