"""Teacher data (Step 3): Qwen3 prompts, verification of its solutions, selection of SFT examples, statistics.

Shared by colab/03_teacher_colab.ipynb (generation on a Colab T4) and scripts/teacher_report.py (local re-check),
so both apply the same checks. Qwen3 only writes training data; it never answers test problems.

The teacher gets exactly the student's tool_cot prompt (prompting.TOOL_COT_UK_V1 with the statement's answer form),
so the student learns its own inference format. Pass 2 (problems with no verified pass-1 sample) appends the train
row's hints to the teacher's copy of the prompt only; the SFT example keeps the plain prompt.
"""
from __future__ import annotations

import ast
import json
import re
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

import pandas as pd

from answer_format import statement_form
from answer_utils import extract_answer, is_correct, normalize
from prompting import build_messages
from tool_exec import extract_code_blocks, run_code

PROMPT_ID = "tool_cot_uk_v1"
MAX_SOLUTION_TOKENS = 700
HINTS_HEADER = "Підказки (лише для тебе, не згадуй їх у розв'язанні):"
# every check a kept solution must pass, in the order rejections are attributed (first failure = main reason)
CHECKS = ("format", "reasoning", "exec", "answer", "answer_line", "steps", "language", "length", "no_round",
          "no_needless_rounding", "from_statement", "no_hint_mention")

THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
TEXT_NUM_RE = re.compile(r"-?\d+(?:[.,]\d+)?(?:\s*/\s*\d+)?")
RUSSIAN_ONLY_RE = re.compile(r"[ыэъёЫЭЪЁ]")
CJK_RE = re.compile(r"[぀-ヿ㐀-鿿가-힯]")
ROUND_CALL_RE = re.compile(r"(?<![\w.])round\s*\(")
QUANTIZE_RE = re.compile(r"\.quantize\s*\(")
ROUNDING_WORDS = ("округл", "заокругл")
STATEMENT_NUM_RE = re.compile(r"\d+(?:[ \u00a0]\d{3})*(?:,\d+)?")  # 17,7 · 12 500
CODE_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")
BOLD_ANSWER_RE = re.compile(r"^[ \t]*\**[ \t]*Відповідь[ \t]*:[ \t]*\**[ \t]*(.*?)[ \t]*\**[ \t]*$", re.MULTILINE)


def student_messages(statement: str) -> list[dict]:
    """The student's tool_cot prompt for this statement (the one used at inference)."""
    return build_messages(statement, PROMPT_ID, form=statement_form(statement))


def json_list(cell) -> list:
    """A JSON list cell of train.csv (steps, hints); [] when empty or missing."""
    if isinstance(cell, (list, tuple)):
        return list(cell)
    if not isinstance(cell, str) or not cell.strip():
        return []
    items = json.loads(cell)
    return items if isinstance(items, list) else [items]


def teacher_messages(statement: str, hints=None) -> list[dict]:
    """The student's prompt, plus the row's hints (pass 2) in the teacher's copy only."""
    messages = student_messages(statement)
    hints = [str(h).strip() for h in json_list(hints) if str(h).strip()]
    if hints:
        messages[-1]["content"] += "\n\n" + HINTS_HEADER + "\n" + "\n".join(f"- {h}" for h in hints)
    return messages


def clean_output(text: str) -> str:
    """Drop an (empty) <think> block that Qwen3 may emit with thinking disabled, markdown bold around the answer
    line (**Відповідь:** 600 -> Відповідь: 600) and outer whitespace. Formatting only: no value is changed."""
    text = THINK_RE.sub("", text or "").strip()
    return BOLD_ANSWER_RE.sub(lambda m: f"Відповідь: {m.group(1).strip()}", text)


def _value(text) -> Fraction | None:
    canonical = normalize(text)
    try:
        return Fraction(canonical) if canonical is not None else None
    except (ValueError, ZeroDivisionError):
        return None


def _prose(text: str) -> str:
    """The solution without its code blocks (fenced blocks, closed or not)."""
    return re.sub(r"```.*?(```|$)", " ", text, flags=re.DOTALL)


def is_ukrainian(text: str) -> bool:
    """Prose in Ukrainian: mostly Cyrillic letters, no Russian-only letters, no CJK characters."""
    prose = _prose(text)
    letters = [ch for ch in prose if ch.isalpha()]
    cyrillic = sum("Ѐ" <= ch <= "ӿ" for ch in letters)
    return (bool(letters) and cyrillic / len(letters) >= 0.7 and not RUSSIAN_ONLY_RE.search(prose)
            and not CJK_RE.search(text))


def steps_present(steps, text: str, values=()) -> bool:
    """Every intermediate value of the train row (`steps`) appears in the prose or among the program's values."""
    wanted = [v for v in (_value(str(s)) for s in json_list(steps)) if v is not None]
    if not wanted:
        return True
    seen = {_value(m.group()) for m in TEXT_NUM_RE.finditer(text)} | {_value(v) for v in values}
    return all(v in seen for v in wanted)


def statement_numbers(statement: str) -> set[str]:
    """Canonical values of the numbers written in a statement (comma decimals, space-grouped thousands)."""
    out = set()
    for match in STATEMENT_NUM_RE.findall(statement):
        for text in {match, re.sub(r"[ \u00a0]", "", match)}:
            value = normalize(text.replace(",", "."))
            if value is not None:
                out.add(value)
    return out


def _literals(node: ast.AST) -> set[str]:
    """Canonical values of a numeric literal: 17.7, Decimal("17.7"), Fraction("18/27") -> {18, 27, 2/3}."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return {normalize(str(node.value))} - {None}
    if isinstance(node, ast.Constant) and isinstance(node.value, str) and \
            re.fullmatch(r"\s*-?\d+(?:\.\d+)?(?:\s*/\s*\d+)?\s*", node.value):
        return {normalize(node.value.strip())} | {normalize(x) for x in CODE_NUM_RE.findall(node.value)} - {None}
    return set()


def answer_from_statement(code: str, statement: str) -> bool | None:
    """Does the program's answer depend on a number of the statement? None if the code does not parse.

    Dataflow over the program in source order: a name depends on the statement if its value uses a statement number
    or a dependent name, or if it is assigned inside a loop or condition that does (loop targets included). The
    answer is the last value assigned to `answer`, else the last print(). False means the result is a hand-written
    literal, e.g. `answer = Decimal("107")` after the arithmetic was done in comments.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    numbers, dep, state = statement_numbers(statement), set(), {"answer": None, "printed": None}

    def depends(expr) -> bool:
        return any(_literals(n) & numbers or (isinstance(n, ast.Name) and n.id in dep) for n in ast.walk(expr))

    def assign(targets, d: bool) -> None:
        for name in (n.id for t in targets for n in ast.walk(t) if isinstance(n, ast.Name)):
            (dep.add if d else dep.discard)(name)
            if name == "answer":
                state["answer"] = d

    def flow(stmts, ctx: bool) -> None:
        for s in stmts:
            if isinstance(s, ast.Assign):
                assign(s.targets, ctx or depends(s.value))
            elif isinstance(s, ast.AnnAssign) and s.value is not None:
                assign([s.target], ctx or depends(s.value))
            elif isinstance(s, ast.AugAssign):
                assign([s.target], ctx or depends(s.value) or depends(s.target))
            elif isinstance(s, ast.For):
                d = ctx or depends(s.iter)
                for _ in range(2):  # loop-carried values
                    assign([s.target], d)
                    flow(s.body, d)
                flow(s.orelse, ctx)
            elif isinstance(s, (ast.While, ast.If)):
                d = ctx or depends(s.test)
                for _ in range(2 if isinstance(s, ast.While) else 1):
                    flow(s.body, d)
                flow(s.orelse, d)
            elif isinstance(s, (ast.With, ast.Try)):
                flow(s.body, ctx)
                for handler in getattr(s, "handlers", []):
                    flow(handler.body, ctx)
            elif isinstance(s, ast.Expr) and isinstance(s.value, ast.Call) and \
                    getattr(s.value.func, "id", "") == "print":
                state["printed"] = ctx or any(depends(a) for a in s.value.args)

    flow(tree.body, False)
    return bool(state["answer"] if state["answer"] is not None else state["printed"])


def verify(text: str, gold: str, steps, n_tokens: int, max_tokens: int = MAX_SOLUTION_TOKENS,
           statement: str | None = None) -> dict:
    """Run every check on one teacher solution: {"ok", "reasons" (failed checks, CHECKS order), answers, error}."""
    text = clean_output(text)
    blocks = extract_code_blocks(text)
    lines = [line for line in text.splitlines() if line.strip()]
    failed = set()
    if len(blocks) != 1 or not lines or not lines[-1].strip().startswith("Відповідь:"):
        failed.add("format")
    before_code = text.split("```", 1)[0]
    if sum("Ѐ" <= ch <= "ӿ" for ch in before_code) < 20:
        failed.add("reasoning")
    run = run_code(blocks[0]) if len(blocks) == 1 else None
    if run is None or not run.ok or run.answer is None:
        failed.add("exec")
    exec_answer = run.answer if run is not None else None
    if not is_correct(exec_answer, gold):
        failed.add("answer")
    line_answer = extract_answer(text)
    if not is_correct(line_answer, gold):
        failed.add("answer_line")
    if not steps_present(steps, text, run.values if run is not None else ()):
        failed.add("steps")
    if not is_ukrainian(text):
        failed.add("language")
    if n_tokens is None or n_tokens >= max_tokens:
        failed.add("length")
    if any(ROUND_CALL_RE.search(b) for b in blocks):
        failed.add("no_round")
    # the prompt's rounding example is copied into problems that ask for no rounding (02 error analysis: 220 of 384
    # MamayLM tool programs); a right answer can still teach the habit, so such solutions are not kept
    if statement is not None and not any(w in statement.lower() for w in ROUNDING_WORDS) \
            and any(QUANTIZE_RE.search(b) for b in blocks):
        failed.add("no_needless_rounding")
    # the answer must be computed from the statement's numbers, not typed in (applied in the local re-check)
    if statement is not None and len(blocks) == 1 and answer_from_statement(blocks[0], statement) is False:
        failed.add("from_statement")
    if "підказ" in text.lower():
        failed.add("no_hint_mention")
    reasons = [c for c in CHECKS if c in failed]
    return {"ok": not reasons, "reasons": reasons, "exec_answer": exec_answer,
            "exec_correct": is_correct(exec_answer, gold), "line_answer": line_answer,
            "exec_error": run.error if run is not None else "no single code block"}


def verify_many(items: list[dict], workers: int = 4) -> list[dict]:
    """verify() for dicts with text, gold, steps, n_tokens (programs run in parallel processes)."""
    def one(item):
        return verify(item["text"], item["gold"], item["steps"], item["n_tokens"], statement=item.get("statement"))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(one, items))


def read_jsonl(path) -> pd.DataFrame:
    """Records of a JSONL file; a truncated last line (a disconnect while writing) is skipped."""
    rows = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    except FileNotFoundError:
        pass
    return pd.DataFrame(rows)


SFT_FALLBACK = ("steps",)  # checks a fallback sample may fail (user decision 2026-12-11, see select_sft)


def select_sft(raw: pd.DataFrame, rows: pd.DataFrame, keep: int = 2, fallback: tuple[str, ...] = ()) -> pd.DataFrame:
    """Up to `keep` distinct verified solutions per problem, in (pass, sample) order.

    raw: teacher_raw records (id, pass, sample, text, ok, reasons); rows: the train part (id, skill, statement, answer).
    fallback: for problems with no verified sample, also take samples whose only failed checks are in `fallback`
    (source suffix "_nosteps" for ("steps",)). The `steps` of arithmetic skills are column-arithmetic digits that a
    correct program never prints, so without it those skills get almost no examples.
    """
    cols = ["id", "skill", "statement", "solution", "answer", "source"]
    strict = _pick(raw[raw["ok"].astype(bool)], rows, keep, "")
    if not fallback or raw.empty:
        return strict if len(strict) else pd.DataFrame(columns=cols)
    near = raw["reasons"].map(lambda r: bool(r) and set(r) <= set(fallback))
    extra = _pick(raw[near & ~raw["id"].isin(strict["id"])], rows, keep, "_no" + "_".join(fallback))
    out = pd.concat([strict, extra], ignore_index=True)
    return out if len(out) else pd.DataFrame(columns=cols)


def _pick(raw: pd.DataFrame, rows: pd.DataFrame, keep: int, suffix: str) -> pd.DataFrame:
    """Up to `keep` distinct texts per problem of `raw`, in (pass, sample) order."""
    cols = ["id", "skill", "statement", "solution", "answer", "source"]
    info = rows.set_index("id")
    out = []
    for problem_id, group in raw.sort_values(["pass", "sample"]).groupby("id", sort=False):
        seen = set()
        for r in group.to_dict("records"):
            solution = clean_output(r["text"])
            key = " ".join(solution.split())
            if key in seen:
                continue
            seen.add(key)
            row = info.loc[problem_id]
            source = ("teacher" if r["pass"] == 1 else "teacher+hint") + suffix
            out.append({"id": problem_id, "skill": row["skill"], "statement": row["statement"], "solution": solution,
                        "answer": row["answer"], "source": source})
            if len(seen) == keep:
                break
    return pd.DataFrame(out, columns=cols)


def stats_markdown(raw: pd.DataFrame, sft: pd.DataFrame, rows: pd.DataFrame, timings: dict | None = None) -> str:
    """results/teacher_stats.md: generated, kept, rejected by reason, coverage per skill, first-sample accuracy."""
    n_problems = rows["id"].nunique()
    lines = ["# Teacher data (Qwen3-4B, tool_cot format)", ""]
    gen = raw.groupby("pass").agg(problems=("id", "nunique"), samples=("id", "size"),
                                  verified=("ok", "sum"))
    gen["verified %"] = (100 * gen["verified"] / gen["samples"]).round(1)
    solved = raw[raw["ok"].astype(bool)].groupby("pass")["id"].nunique()
    gen["problems with a verified sample"] = solved.reindex(gen.index).fillna(0).astype(int)
    lines += ["## Generated", "", f"Train-part problems: {n_problems}.", "", _md(gen.reset_index()), ""]
    first = raw[(raw["pass"] == 1) & (raw["sample"] == 0)]
    lines += ["## Teacher first-sample accuracy (pass 1, sample 0)", "",
              f"- executed answer = gold: {100 * first['exec_correct'].mean():.1f}% of {len(first)} problems",
              f"- all checks passed: {100 * first['ok'].mean():.1f}%", ""]
    by_source = sft.groupby("source").agg(examples=("id", "size"), problems=("id", "nunique"))
    lines += ["## Kept (teacher_sft.jsonl)", "",
              f"{len(sft)} examples for {sft['id'].nunique()} of {n_problems} problems "
              f"({100 * sft['id'].nunique() / n_problems:.1f}%), up to 2 distinct verified solutions per problem. "
              "Problems with no verified sample get up to 2 samples that fail only the `steps` check (source "
              "`*_nosteps`: executed answer and answer line = gold, every other check passed).", "",
              _md(by_source.reset_index()), ""]
    rejected = raw[~raw["ok"].astype(bool)]
    main = rejected["reasons"].map(lambda r: r[0]).value_counts()
    every = pd.Series([c for r in rejected["reasons"] for c in r], dtype=object).value_counts()
    lines += ["## Rejected samples by reason", "",
              f"{len(rejected)} of {len(raw)} samples rejected. First failed check (checks in this order) and every "
              "failed check:", "",
              _md(pd.DataFrame({"first failed": main, "failed (any)": every}).reindex(list(CHECKS)).fillna(0)
                  .astype(int).rename_axis("check").reset_index()), "", _CHECK_HELP, ""]
    cov = rows.groupby("skill").agg(problems=("id", "nunique"))
    cov["covered"] = sft.groupby("skill")["id"].nunique().reindex(cov.index).fillna(0).astype(int)
    cov["examples"] = sft.groupby("skill").size().reindex(cov.index).fillna(0).astype(int)
    cov["coverage %"] = (100 * cov["covered"] / cov["problems"]).round(1)
    cov["first-sample acc %"] = (100 * first.groupby("skill")["exec_correct"].mean()).round(1).reindex(cov.index)
    lines += ["## Coverage per skill", "", _md(cov.sort_values("coverage %").reset_index()), ""]
    if timings:
        lines += ["## Timings", "", "\n".join(f"- {k}: {v}" for k, v in timings.items()), ""]
    return "\n".join(lines)


_CHECK_HELP = ("format: exactly one ```python block and a last line `Відповідь: ...`; reasoning: some Ukrainian "
               "text before the code; exec: the program runs in the sandbox and sets/prints an answer; answer: "
               "executed answer = gold; answer_line: the `Відповідь:` line = gold; steps: every train `steps` value "
               "appears in the text or among the program's values; language: Ukrainian prose (no Russian-only "
               "letters, no CJK); length: < 700 tokens; no_round: no round() (banker's rounding); "
               "no_needless_rounding: no quantize() unless the problem asks to round (added after the 02 tool "
               "error analysis, so applied in the local re-check); from_statement: the program's answer is computed "
               "from the statement's numbers, not typed in as a literal (applied in the local re-check); "
               "no_hint_mention: does not mention the hints.")


def _md(df: pd.DataFrame) -> str:
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)
