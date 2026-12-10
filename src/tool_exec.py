"""Sandboxed execution of model-written Python (program-of-thought / tool use).

The model writes the program; this module only runs it and reads the number it produced. Layers:
  1. static check (ast): imports only from math / fractions / decimal; no dunder or frame attributes; no
     eval/exec/open/getattr-style builtins;
  2. a separate `python -I -S` process with an empty environment and an empty temporary working directory,
     killed after `timeout` seconds (5 s by default);
  3. inside it: whitelisted builtins, copies of math/fractions/decimal without their internal submodules,
     CPU/memory/file-size limits, and an audit hook that blocks every file open, socket, subprocess, os.* call
     and new import. So no network and no file access, even if the static check were bypassed.

The answer is the value of a variable named `answer` (or `result`) if the program defines one, otherwise the last
non-empty line it printed; it is normalized with answer_utils.normalize.
"""
from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from decimal import Decimal

from answer_utils import normalize

ALLOWED_MODULES = ("math", "fractions", "decimal")
TIMEOUT_S = 5.0
MAX_CODE_CHARS = 20_000
MAX_OUTPUT_CHARS = 10_000

# Builtins that can reach outside the sandbox or around the checks (only whitelisted builtins exist at run time).
FORBIDDEN_NAMES = {"eval", "exec", "compile", "open", "input", "globals", "locals", "vars", "getattr", "setattr",
                   "delattr", "breakpoint", "help", "exit", "quit", "memoryview", "type", "object", "super"}
# Attributes that lead from ordinary objects to frames, globals or code objects.
FORBIDDEN_ATTRS = {"gi_frame", "gi_code", "cr_frame", "cr_code", "ag_frame", "ag_code", "f_back", "f_globals",
                   "f_locals", "f_builtins", "f_code", "tb_frame", "tb_next", "co_code", "func_globals", "mro"}

CODE_BLOCK_RE = re.compile(r"```[ \t]*(?:python3?|py)?[ \t]*\n(.*?)```", re.DOTALL | re.IGNORECASE)
LONG_FLOAT_RE = re.compile(r"-?\d+\.\d{10,}")
SCI_RE = re.compile(r"-?\d+(?:\.\d+)?[eE][+-]?\d+")


class UnsafeCodeError(ValueError):
    """The program uses something outside the sandbox's whitelist."""


@dataclass
class ExecResult:
    ok: bool                # ran to the end without an exception
    answer: str | None      # canonical answer (normalize) or None
    stdout: str
    error: str | None = None
    code: str = ""
    values: tuple = ()      # numbers held by the program's variables at the end (checked against train `steps`)


# ---------------- extracting the program from a model output ----------------
def extract_code_blocks(text: str) -> list[str]:
    """Contents of closed ```python / ```py / ``` fenced blocks, in order (unclosed or other-language blocks skipped)."""
    return [block.strip("\n") for block in CODE_BLOCK_RE.findall(text or "") if block.strip()]


# ---------------- static check ----------------
def check_code(code: str) -> None:
    """Raise SyntaxError or UnsafeCodeError if the program may not run in the sandbox."""
    if len(code) > MAX_CODE_CHARS:
        raise UnsafeCodeError(f"program longer than {MAX_CODE_CHARS} characters")
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, ast.Import):
            bad = [a.name for a in node.names if a.name not in ALLOWED_MODULES]
            if bad:
                raise UnsafeCodeError(f"import of {bad} is not allowed")
        elif isinstance(node, ast.ImportFrom):
            if node.level or node.module not in ALLOWED_MODULES:
                raise UnsafeCodeError(f"import from {node.module!r} is not allowed")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_") or node.attr in FORBIDDEN_ATTRS:
                raise UnsafeCodeError(f"attribute .{node.attr} is not allowed")
        elif isinstance(node, ast.Name):
            if node.id.startswith("__") or node.id in FORBIDDEN_NAMES:
                raise UnsafeCodeError(f"name {node.id!r} is not allowed")
        elif isinstance(node, ast.ClassDef):
            raise UnsafeCodeError("class definitions are not allowed")


# ---------------- the program that runs in the child process ----------------
_RUNNER = r'''
import builtins, decimal, fractions, json, math, sys, types
try:
    import resource
    for limit, value in ((resource.RLIMIT_CPU, %(timeout)d), (resource.RLIMIT_FSIZE, 0),
                         (resource.RLIMIT_AS, 1024 * 1024 * 1024)):
        try:
            resource.setrlimit(limit, (value, value))
        except (ValueError, OSError):
            pass  # e.g. RLIMIT_AS is not enforceable on macOS
except ImportError:
    pass

def _public(module):
    clean = types.ModuleType(module.__name__)
    for key, value in vars(module).items():
        if not key.startswith("_") and not isinstance(value, types.ModuleType):
            setattr(clean, key, value)
    return clean

MODULES = {name: _public(sys.modules[name]) for name in %(allowed)r}

def _import(name, globals=None, locals=None, fromlist=(), level=0):
    if level == 0 and name in MODULES:
        return MODULES[name]
    raise ImportError(f"import of {name!r} is not allowed")

OUT = []
SIZE = [0]
def _print(*args, sep=" ", end="\n", **kwargs):
    text = str(sep).join(map(str, args)) + str(end)
    SIZE[0] += len(text)
    if SIZE[0] > %(max_out)d:
        raise RuntimeError("output too long")
    OUT.append(text)

SAFE = {name: getattr(builtins, name) for name in (
    "abs", "all", "any", "bin", "bool", "chr", "dict", "divmod", "enumerate", "filter", "float", "format",
    "frozenset", "hex", "int", "isinstance", "iter", "len", "list", "map", "max", "min", "next", "oct", "ord",
    "pow", "range", "repr", "reversed", "round", "set", "slice", "sorted", "str", "sum", "tuple", "zip",
    "ArithmeticError", "AssertionError", "Exception", "IndexError", "KeyError", "OverflowError",
    "StopIteration", "TypeError", "ValueError", "ZeroDivisionError")}
SAFE.update(print=_print, __import__=_import)

BLOCKED_PREFIXES = ("socket.", "subprocess.", "os.", "shutil.", "ctypes.", "urllib.", "http.", "pty.",
                    "webbrowser.", "sys._getframe", "sys.settrace", "sys.setprofile")

def _audit(event, args):
    if event in ("open", "import") or event.startswith(BLOCKED_PREFIXES):
        raise PermissionError(f"blocked: {event}")

program = compile(sys.stdin.read(), "<model>", "exec")
sys.addaudithook(_audit)  # from here on: no files, sockets, processes or new imports
scope = {"__builtins__": SAFE, "__name__": "__main__"}
report = {"ok": True, "error": None, "answer": None}
try:
    exec(program, scope)
except BaseException as e:
    report.update(ok=False, error=f"{type(e).__name__}: {e}"[:300])

def _text(value):
    if isinstance(value, float) and math.isfinite(value):
        return f"{value:.9f}"
    if isinstance(value, decimal.Decimal) and value.is_finite():
        return format(value, "f")  # plain notation: quantize can give 4.6E+3
    if isinstance(value, (int, fractions.Fraction, decimal.Decimal, str)) and not isinstance(value, bool):
        return str(value)
    return None

report["answer"] = _text(scope.get("answer", scope.get("result")))
NUMBERS = (int, float, fractions.Fraction, decimal.Decimal)
values = []
for key, value in list(scope.items()):
    items = value if isinstance(value, (list, tuple, set)) else [value]
    for item in list(items)[:50]:
        if isinstance(item, NUMBERS) and not isinstance(item, bool) and not key.startswith("_"):
            text = _text(item)
            if text is not None and len(values) < 200:
                values.append(text)
report["values"] = values
report["stdout"] = "".join(OUT)
sys.__stdout__.write(json.dumps(report, ensure_ascii=False))
'''


def _runner_source(timeout_s: float) -> str:
    return _RUNNER % {"timeout": max(1, int(timeout_s) + 1), "allowed": ALLOWED_MODULES,
                      "max_out": MAX_OUTPUT_CHARS}


def _plain_numbers(text: str) -> str:
    """Printed numbers in plain notation: 4.6E+3 -> 4600 (Decimal.quantize), and binary float noise cut:
    17.700000000000003 -> 17.700000000 (noise from the program, not from the model's reasoning)."""
    text = SCI_RE.sub(lambda m: format(Decimal(m.group()), "f"), text)
    return LONG_FLOAT_RE.sub(lambda m: f"{float(m.group()):.9f}", text)


def _last_line(stdout: str) -> str | None:
    lines = [line for line in stdout.splitlines() if line.strip()]
    return lines[-1] if lines else None


# ---------------- running ----------------
def run_code(code: str, timeout_s: float = TIMEOUT_S) -> ExecResult:
    """Check and run one program in the sandbox; read its answer."""
    try:
        check_code(code)
    except SyntaxError as e:
        return ExecResult(False, None, "", f"SyntaxError: {e.msg}", code)
    except UnsafeCodeError as e:
        return ExecResult(False, None, "", f"unsafe: {e}", code)
    with tempfile.TemporaryDirectory() as workdir:
        try:
            proc = subprocess.run([sys.executable, "-I", "-S", "-c", _runner_source(timeout_s)], input=code,
                                  capture_output=True, text=True, encoding="utf-8", timeout=timeout_s,
                                  cwd=workdir, env={})
        except subprocess.TimeoutExpired:
            return ExecResult(False, None, "", f"timeout after {timeout_s:g} s", code)
    try:
        report = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return ExecResult(False, None, "", f"sandbox failed (exit {proc.returncode}): {proc.stderr[-300:]}", code)
    if not report["ok"]:
        return ExecResult(False, None, report["stdout"], report["error"], code)
    raw = report["answer"] if report["answer"] is not None else _last_line(report["stdout"])
    answer = normalize(_plain_numbers(raw)) if raw else None
    values = tuple(normalize(_plain_numbers(v)) for v in report.get("values", ()))
    return ExecResult(True, answer, report["stdout"], None if answer else "no answer printed", code,
                      tuple(v for v in values if v is not None))


def execute_model_code(text: str, timeout_s: float = TIMEOUT_S) -> ExecResult:
    """Run the program in a model output: all code blocks together, falling back to the last block alone."""
    blocks = extract_code_blocks(text)
    if not blocks:
        return ExecResult(False, None, "", "no code block")
    result = run_code("\n\n".join(blocks), timeout_s)
    if result.answer is None and len(blocks) > 1:
        last = run_code(blocks[-1], timeout_s)
        if last.answer is not None:
            return last
    return result


def execute_many(texts: list[str], timeout_s: float = TIMEOUT_S, workers: int = 4) -> list[ExecResult]:
    """execute_model_code for many outputs in parallel (each program in its own process)."""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda t: execute_model_code(t, timeout_s), texts))
