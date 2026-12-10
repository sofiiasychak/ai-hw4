"""End-to-end check of the CPU side of the pipeline on a few real train rows with fake model outputs.

Fake outputs are test fixtures only (they echo the gold answer or a listed typical error; nothing is solved):
answer extraction (CoT text with Ukrainian comma decimals), sandboxed code execution, majority voting,
scoring and error analysis. Only non-validation rows are used. Skipped when data/ is not downloaded.
"""
import json
from pathlib import Path

import pandas as pd
import pytest

from answer_utils import extract_answer, is_correct, majority_vote, parse_list
from error_analysis import add_categories, summarize
from tool_exec import execute_many

ROOT = Path(__file__).resolve().parents[1]
TRAIN_CSV, VAL_IDS = ROOT / "data" / "train.csv", ROOT / "results" / "val_ids.json"

pytestmark = pytest.mark.skipif(not TRAIN_CSV.exists(), reason="data/train.csv not downloaded")


@pytest.fixture(scope="module")
def rows():
    train = pd.read_csv(TRAIN_CSV, dtype={"id": str, "answer": str})
    val_ids = set(json.loads(VAL_IDS.read_text()))
    non_val = train[~train["id"].isin(val_ids)]
    # one decimal, one fraction and integer answers, all with at least one typical error
    picks = [non_val[non_val["answer"].str.contains(r"\.")].iloc[0], non_val[non_val["answer"].str.contains("/")].iloc[0],
             *[r for _, r in non_val[~non_val["answer"].str.contains(r"[./]")].head(3).iterrows()]]
    df = pd.DataFrame(picks).reset_index(drop=True)
    assert not df["id"].isin(val_ids).any()
    return df


def _cot(answer: str) -> str:
    return f"Розв'язання.\n1) Записуємо умову.\n2) Обчислюємо.\nВідповідь: {answer.replace('.', ',')}"


def _code(answer: str) -> str:
    return f"Розв'язок програмою:\n```python\nanswer = '{answer}'\nprint(answer)\n```"


def test_vote_over_cot_code_and_typical_error(rows):
    wrong = [parse_list(e)[0] for e in rows["typical_errors"]]
    cot = [extract_answer(_cot(a)) for a in rows["answer"]]
    code = [r.answer for r in execute_many([_code(a) for a in rows["answer"]])]
    voted = [majority_vote([c, p, w]) for c, p, w in zip(cot, code, wrong)]
    assert cot == list(rows["answer"]) and code == list(rows["answer"])
    assert all(share == pytest.approx(2 / 3) for _, share in voted)

    res = rows.assign(raw=[_cot(a) for a in rows["answer"]], pred=[a for a, _ in voted])
    res["correct"] = [is_correct(p, g) for p, g in zip(res["pred"], res["answer"])]
    assert summarize(res)["val_acc"] == 1.0 and summarize(res)["no_answer_rate"] == 0.0


def test_typical_errors_are_recognised(rows):
    wrong = [parse_list(e)[0] for e in rows["typical_errors"]]
    res = rows.assign(raw=[_cot(w) for w in wrong], pred=[extract_answer(_cot(w)) for w in wrong])
    res["correct"] = [is_correct(p, g) for p, g in zip(res["pred"], res["answer"])]
    cats = add_categories(res)["category"]
    assert set(cats) <= {"typical_error", "format"}  # a typical error can equal the gold value in another form
    assert summarize(res)["typical_error_share"] == 1.0
