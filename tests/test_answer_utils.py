"""Tests for src/answer_utils.py: canonical answer format, answer extraction, scoring, typical-error parsing."""
from pathlib import Path

import pytest

from answer_utils import extract_answer, is_correct, majority_vote, normalize, parse_list

TRAIN_CSV = Path(__file__).resolve().parents[1] / "data" / "train.csv"


@pytest.mark.parametrize(
    "raw, expected",
    [
        # integers: no separators, no leading zeros
        ("1220", "1220"),
        ("1 220", "1220"),
        ("1 220 000", "1220000"),
        ("12 345", "12345"),  # non-breaking space as thousands separator
        ("007", "7"),
        ("0", "0"),
        # decimals: dot, no trailing zeros, integral decimals become integers
        ("17,7", "17.7"),
        ("17,70", "17.7"),
        ("0.50", "0.5"),
        ("5.0", "5"),
        # fractions: lowest terms, whole fractions become integers
        ("9/10", "9/10"),
        ("18/20", "9/10"),
        ("4/2", "2"),
        ("1,5/3", "1/2"),
        ("3:4", "3/4"),
        # mixed numbers become improper fractions
        ("2 1/3", "7/3"),
        ("-2 1/2", "-5/2"),
        # signs and unicode minus
        ("-5", "-5"),
        ("−5", "-5"),
        # markup and units around the number
        ("\\frac{3}{4}", "3/4"),
        ("\\dfrac{6}{8}", "3/4"),
        ("\\boxed{12}", "12"),
        ("$17.7$", "17.7"),
        ("**12**", "12"),
        ("12 см", "12"),
    ],
)
def test_normalize_canonical_format(raw, expected):
    assert normalize(raw) == expected


@pytest.mark.parametrize("raw", [None, "", "   ", "немає", "відповіді немає"])
def test_normalize_returns_none_without_a_number(raw):
    assert normalize(raw) is None


def test_normalize_is_idempotent():
    for raw in ["1 220", "17,70", "18/20", "2 1/3", "\\frac{3}{4}"]:
        once = normalize(raw)
        assert normalize(once) == once


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Розв'язання: 10 + 7,7 = 17,7\nВідповідь: 17,7 см", "17.7"),
        ("Відповідь: 3\nПеревірка...\nВідповідь: 4", "4"),  # last answer line wins
        ("Відповідь: **12**", "12"),
        ("Відповідь: 2 1/3", "7/3"),
        ("Відповідь: 9/12 кг", "3/4"),
        ("відповідь: 1 220", "1220"),  # case-insensitive marker
        ("2 + 3 = 5", "5"),  # no answer line: last number
        ("Відповідь: невідомо\nотже 5", "5"),  # unparsable answer line: fall back to last number
    ],
)
def test_extract_answer(text, expected):
    assert extract_answer(text) == expected


@pytest.mark.parametrize("text", [None, "", "нічого не знайдено"])
def test_extract_answer_returns_none_without_a_number(text):
    assert extract_answer(text) is None


@pytest.mark.parametrize(
    "pred, gold, expected",
    [
        ("17.70", "17.7", True),
        ("3/6", "1/2", True),
        ("1 220", "1220", True),
        ("2", "3", False),
        ("0.5", "1/2", False),  # decimal and fraction are different canonical answers
        (None, "1", False),
    ],
)
def test_is_correct(pred, gold, expected):
    assert is_correct(pred, gold) is expected


@pytest.mark.parametrize(
    "cell, expected",
    [
        ('[{"id": "wrong_direction", "value": "1/6", "explanation": "..."}, {"value": "1000"}]', ["1/6", "1000"]),
        ('[{"answer": "12"}, {"wrong_answer": "2,5"}]', ["12", "2.5"]),
        ('["1", "2,5"]', ["1", "2.5"]),
        ("12; 13", ["12", "13"]),
        ("12 | 13", ["12", "13"]),
        (["3", None, "без числа"], ["3"]),
        (float("nan"), []),
        (None, []),
    ],
)
def test_parse_list(cell, expected):
    assert parse_list(cell) == expected


@pytest.mark.skipif(not TRAIN_CSV.exists(), reason="data/train.csv not downloaded")
def test_train_gold_answers_are_canonical_and_typical_errors_parse():
    pd = pytest.importorskip("pandas")
    train = pd.read_csv(TRAIN_CSV)
    gold = train["answer"].astype(str)
    assert (gold.map(normalize) == gold).all()
    assert train["typical_errors"].map(parse_list).map(len).gt(0).all()


@pytest.mark.parametrize(
    "answers, expected",
    [
        (["5", "5", "6"], ("5", 2 / 3)),
        (["0,50", "0.5", "1/2"], ("0.5", 2 / 3)),  # same canonical form votes together; 1/2 is a different form
        (["7", "8"], ("7", 1 / 2)),               # tie: first seen wins
        ([None, None, "3"], ("3", 1 / 3)),        # missing answers never win but count in the share
        ([None, "немає"], (None, 0.0)),
        ([], (None, 0.0)),
    ],
)
def test_majority_vote(answers, expected):
    assert majority_vote(answers) == expected


@pytest.mark.parametrize("answers, prefer, expected", [
    (["5", "7", "7", "5"], "5", ("5", 0.5)),          # tie -> the greedy answer
    (["5", "7", "7", "5"], "7", ("7", 0.5)),
    (["5", "7", "7", "5"], "9", ("5", 0.5)),          # greedy answer not tied -> first seen
    (["5", "7", "7", "8"], "5", ("7", 0.5)),          # no tie: the majority wins over the greedy answer
    (["0,5", "1/2", "0.5"], "1/2", ("0.5", 2 / 3)),   # 0,5 = 0.5 after normalize; 1/2 is another form
    ([None, None], "3", (None, 0.0)),
])
def test_majority_vote_tie_break(answers, prefer, expected):
    assert majority_vote(answers, prefer=prefer) == expected
