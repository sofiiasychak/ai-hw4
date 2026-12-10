import json

import pandas as pd
import pytest

from hw4_data import load_data, make_submission, split_val


@pytest.fixture
def data_dir(tmp_path):
    pd.DataFrame({"id": ["001", "002", "003"], "skill": ["s"] * 3, "statement": ["q1", "q2", "q3"],
                  "answer": ["1220", "17.70", "9/10"]}).to_csv(tmp_path / "train.csv", index=False)
    pd.DataFrame({"id": ["010", "011"], "statement": ["t1", "t2"]}).to_csv(tmp_path / "test.csv", index=False)
    pd.DataFrame({"id": ["011", "010"], "answer": [0, 0]}).to_csv(tmp_path / "sample_submission.csv", index=False)
    (tmp_path / "val_ids.json").write_text(json.dumps(["002"]))
    return tmp_path


def test_load_keeps_ids_and_answers_as_strings(data_dir):
    train, test, sample = load_data(data_dir)
    assert train["id"].tolist() == ["001", "002", "003"] and train["answer"].tolist() == ["1220", "17.70", "9/10"]
    assert test["id"].tolist() == ["010", "011"] and sample["id"].tolist() == ["011", "010"]


def test_split_val(data_dir):
    train, _, _ = load_data(data_dir)
    part, val = split_val(train, data_dir / "val_ids.json", expected=1)
    assert val["id"].tolist() == ["002"] and part["id"].tolist() == ["001", "003"]
    with pytest.raises(ValueError):
        split_val(train, data_dir / "val_ids.json", expected=400)


def test_make_submission_follows_sample_order(data_dir):
    _, _, sample = load_data(data_dir)
    sub, missing = make_submission(sample, ["010", "011"], ["17.7", None])
    assert sub.to_dict("list") == {"id": ["011", "010"], "answer": ["0", "17.7"]} and missing == 1
    with pytest.raises(AssertionError):
        make_submission(sample, ["010", "011"], ["17,7", "1"])
