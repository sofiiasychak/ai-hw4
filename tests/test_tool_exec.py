"""Tests for src/tool_exec.py: code extraction, sandboxed execution, answer reading, isolation layers."""
import sys

import pytest

import tool_exec
from tool_exec import execute_many, execute_model_code, extract_code_blocks, run_code


# ---------------- extraction ----------------
def test_extract_code_blocks_variants():
    text = ("Міркування...\n```python\na = 2\n```\nще\n```py\nprint(a)\n```\n```\nb = 3\n```\n"
            "```text\nне код\n```\n```python\nunclosed = 1\n")
    assert extract_code_blocks(text) == ["a = 2", "print(a)", "b = 3"]


@pytest.mark.parametrize("text", [None, "", "Відповідь: 5", "```python\n```"])
def test_extract_code_blocks_none(text):
    assert extract_code_blocks(text) == []


# ---------------- answers ----------------
@pytest.mark.parametrize(
    "code, expected",
    [
        ("print(2 + 3)", "5"),
        ("print('Відповідь:', 17.5)", "17.5"),
        ("print(0.1 * 177)", "17.7"),  # float noise is rounded away
        ("x = 1\nprint(x)\nanswer = 2", "2"),  # `answer` wins over printed lines
        ("result = 7 * 6", "42"),
        ("from fractions import Fraction\nanswer = Fraction(18, 20)", "9/10"),
        ("import fractions\nprint(fractions.Fraction(3, 4) + fractions.Fraction(1, 4))", "1"),
        ("from decimal import Decimal\nprint(Decimal('12.30') + Decimal('5.40'))", "17.7"),
        ("import math\nprint(math.gcd(12, 18))", "6"),
        ("import math as m\nprint(m.floor(7.9))", "7"),
        ("def area(a, b):\n    return a * b\nprint(area(12, 5))", "60"),
        ("print(round(2 / 3, 2))", "0.67"),
        ("answer = 0.1 + 0.2", "0.3"),
    ],
)
def test_run_code_answers(code, expected):
    result = run_code(code)
    assert result.ok and result.error is None
    assert result.answer == expected


def test_run_code_without_output_has_no_answer():
    result = run_code("x = 5")
    assert result.ok and result.answer is None and result.error == "no answer printed"


@pytest.mark.parametrize(
    "code, error_start",
    [
        ("print(1 +", "SyntaxError"),
        ("print(1 / 0)", "ZeroDivisionError"),
        ("print('partial')\nraise ValueError('bad')", "ValueError"),
        ("def f(n):\n    return f(n + 1)\nf(0)", "RecursionError"),
        ("class A:\n    pass", "unsafe"),
    ],
)
def test_run_code_errors_give_no_answer(code, error_start):
    result = run_code(code)
    assert not result.ok and result.answer is None and result.error.startswith(error_start)


def test_timeout():
    result = run_code("while True:\n    pass", timeout_s=1)
    assert not result.ok and result.error.startswith("timeout")


# ---------------- isolation: static check ----------------
@pytest.mark.parametrize(
    "code",
    [
        "import os", "import socket", "import subprocess", "import math, os", "from os import path",
        "from . import x", "import urllib.request", "__import__('os')", "open('/etc/hosts')", "eval('1+1')",
        "exec('x=1')", "getattr(1, 'real')", "print(().__class__)", "g = (i for i in [1])\nprint(g.gi_frame)",
        "print(abs.__self__)", "x = 'a' * (10 ** 5)\n" * 5000,
    ],
)
def test_static_check_rejects(code):
    result = run_code(code)
    assert not result.ok and result.error.startswith("unsafe")


# ---------------- isolation: runtime layers alone (static check switched off) ----------------
@pytest.fixture
def no_static_check(monkeypatch):
    monkeypatch.setattr(tool_exec, "check_code", lambda code: None)


@pytest.mark.parametrize(
    "code, error_start",
    [
        ("import os", "ImportError"),                                     # import whitelist
        ("import fractions\nprint(fractions.sys)", "AttributeError"),     # module copies hold no submodules
        ("print(open('x.txt', 'w'))", "NameError"),                        # builtins whitelist
        ("abs.__self__.open('x.txt', 'w')", "PermissionError"),             # audit hook: files
        ("abs.__self__.open('/etc/hosts').read()", "PermissionError"),
        ("abs.__self__.__import__('socket')", "PermissionError"),          # audit hook: new imports (network)
        ("abs.__self__.__import__('os').system('echo hi')", "PermissionError"),  # audit hook: processes
        ("abs.__self__.__import__('os').listdir('.')", "PermissionError"),       # audit hook: os.*
    ],
)
def test_runtime_layers_block_escapes(no_static_check, code, error_start):
    result = run_code(code)
    assert not result.ok and result.answer is None
    assert result.error.startswith(error_start), result.error


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="RLIMIT_AS is enforced on Linux (Kaggle) only")
def test_memory_limit(no_static_check):
    result = run_code("x = [0] * (10 ** 10)")
    assert not result.ok and result.error.startswith("MemoryError")


def test_output_limit():
    result = run_code("for i in range(10 ** 6):\n    print(i)")
    assert not result.ok and "output too long" in result.error


# ---------------- model outputs ----------------
def test_execute_model_code_joins_blocks():
    text = "Спочатку функція:\n```python\ndef total(a, b):\n    return a + b\n```\nТепер:\n```python\nprint(total(1220, 5))\n```"
    result = execute_model_code(text)
    assert result.ok and result.answer == "1225"


def test_execute_model_code_falls_back_to_last_block():
    text = "```python\nprint(undefined_name)\n```\nВиправлений код:\n```python\nprint(3 * 4)\n```"
    assert execute_model_code(text).answer == "12"


def test_execute_model_code_without_code():
    result = execute_model_code("Міркую словами.\nВідповідь: 5")
    assert not result.ok and result.error == "no code block"


def test_execute_many_keeps_order():
    texts = [f"```python\nprint({i} * 10)\n```" for i in range(8)] + ["без коду"]
    answers = [r.answer for r in execute_many(texts, workers=4)]
    assert answers == [str(i * 10) for i in range(8)] + [None]


# Grade 5 rounds half up; Python's round() rounds half to even. The tool prompts ask for this Decimal pattern.
@pytest.mark.parametrize("code, expected", [
    ("from decimal import Decimal, ROUND_HALF_UP\n"
     "answer = Decimal(str(2.5)).quantize(Decimal('1'), rounding=ROUND_HALF_UP)", "3"),
    ("from decimal import Decimal, ROUND_HALF_UP\n"
     "answer = Decimal(str(0.125)).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)", "0.13"),
    ("from decimal import Decimal, ROUND_HALF_UP\n"  # whole numbers to hundreds: divide, round, multiply back
     "answer = (Decimal(4567) / 100).quantize(Decimal('1'), rounding=ROUND_HALF_UP) * 100", "4600"),
    ("from decimal import Decimal, ROUND_HALF_UP\n"  # quantize to 1E2 gives 4.6E+3: read as 4600
     "answer = Decimal(4567).quantize(Decimal('1E2'), rounding=ROUND_HALF_UP)", "4600"),
    ("from decimal import Decimal, ROUND_HALF_UP\n"
     "print(Decimal(4567).quantize(Decimal('1E2'), rounding=ROUND_HALF_UP))", "4600"),
    ("answer = round(2.5)", "2"),  # banker's rounding: why the prompts forbid round()
])
def test_round_half_up_pattern(code, expected):
    result = run_code(code)
    assert result.ok and result.answer == expected, result


def test_run_code_reports_the_values_of_variables():
    code = ("from fractions import Fraction\nfrom decimal import Decimal\n"
            "price = Decimal('17.70')\nparts = [Fraction(1, 4), 3]\nflag = True\nanswer = price * 2\nprint(answer)")
    result = run_code(code)
    assert result.ok and result.answer == "35.4"
    assert set(result.values) == {"17.7", "1/4", "3", "35.4"}  # booleans and modules are not numbers
