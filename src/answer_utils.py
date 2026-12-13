"""Answer extraction, canonical normalization, scoring and majority vote."""
from __future__ import annotations

import json
import re
from collections import Counter
from decimal import Decimal, InvalidOperation
from fractions import Fraction

ANSWER_RE = re.compile(r"Відповідь\s*[:：]\s*(.+)", re.IGNORECASE)

# signed number
_NUM = r"-?\d+(?:[.,]\d+)?"
MIXED_RE = re.compile(rf"(-?\d+)\s+(\d+)\s*/\s*(\d+)")          # 2 1/3
FRAC_RE = re.compile(rf"({_NUM})\s*/\s*({_NUM})")                # 7/9, 1,5/3
NUM_RE = re.compile(_NUM)


def _clean(s: str) -> str:
    s = str(s)
    s = s.replace("\u2212", "-").replace("\u2013", "-")             # unicode minus
    s = re.sub(r"\\[dt]?frac\{([^{}]+)\}\{([^{}]+)\}", r"\1/\2", s)  # LaTeX \frac{a}{b}
    s = re.sub(r"\\boxed\{([^{}]*)\}", r"\1", s)
    s = s.replace("$", "").replace("*", "").replace("\\", "")
    s = s.replace(":", "/") if re.fullmatch(r"\s*\d+\s*:\s*\d+\s*", s) else s  # ratio as fraction
    # thousands separators
    s = re.sub(r"(?<=\d)[ \u00a0\u202f\u2009](?=\d{3}(?!\d)(?!\s*/))", "", s)
    return s.strip()


def _fmt_decimal(d: Decimal) -> str:
    if d == d.to_integral_value():
        return str(int(d))
    out = format(d.normalize(), "f")
    return out.rstrip("0").rstrip(".") if "." in out else out


def _fmt_fraction(fr: Fraction) -> str:
    return str(fr.numerator) if fr.denominator == 1 else f"{fr.numerator}/{fr.denominator}"


def normalize(raw) -> str | None:
    """Canonical form of a raw answer, or None without a number."""
    if raw is None:
        return None
    s = _clean(raw)
    if not s:
        return None
    try:
        m = MIXED_RE.search(s)
        if m and "." not in m.group(0) and "," not in m.group(0):
            whole, num, den = int(m.group(1)), int(m.group(2)), int(m.group(3))
            sign = -1 if whole < 0 or m.group(1).startswith("-") else 1
            return _fmt_fraction(sign * (abs(whole) + Fraction(num, den)))
        m = FRAC_RE.search(s)
        if m:
            num = Fraction(Decimal(m.group(1).replace(",", ".")))
            den = Fraction(Decimal(m.group(2).replace(",", ".")))
            if den != 0:
                return _fmt_fraction(num / den)
        m = NUM_RE.search(s)
        if m:
            return _fmt_decimal(Decimal(m.group(0).replace(",", ".")))
    except (InvalidOperation, ValueError, ZeroDivisionError):
        return None
    return None


def extract_answer(text: str) -> str | None:
    """Answer of the last 'Відповідь:' line, else the last number."""
    if not text:
        return None
    hits = ANSWER_RE.findall(text)
    if hits:
        ans = normalize(hits[-1].splitlines()[0])
        if ans is not None:
            return ans
    nums = FRAC_RE.findall(_clean(text)) or NUM_RE.findall(_clean(text))
    if nums:
        last = nums[-1]
        return normalize("/".join(last) if isinstance(last, tuple) else last)
    return None


def is_correct(pred, gold) -> bool:
    return pred is not None and normalize(pred) == normalize(gold)


def majority_vote(answers, prefer=None) -> tuple[str | None, float]:
    """Most common normalized answer (ties go to `prefer`) and its share."""
    votes = [a for a in (normalize(x) for x in answers) if a is not None]
    if not votes:
        return None, 0.0
    counts = Counter(votes)  # first-seen order
    top = max(counts.values())
    tied = [a for a, c in counts.items() if c == top]
    preferred = normalize(prefer) if prefer is not None else None
    answer = preferred if preferred in tied else tied[0]
    return answer, top / len(answers)


def parse_list(cell) -> list[str]:
    """Parse a cell that holds several answers, e.g. typical_errors."""
    if cell is None or (isinstance(cell, float) and cell != cell):
        return []
    if isinstance(cell, (list, tuple)):
        items = cell
    else:
        s = str(cell).strip()
        try:
            items = json.loads(s)
            items = items if isinstance(items, list) else [items]
        except (json.JSONDecodeError, TypeError):
            items = re.split(r"[;|\n]", s)
    out = []
    for x in items:
        if isinstance(x, dict):
            key = next((k for k in ("answer", "wrong_answer", "value", "відповідь") if k in x), None)
            x = x.get(key) if key else next(iter(x.values()), None)
        n = normalize(x)
        if n is not None:
            out.append(n)
    return out
