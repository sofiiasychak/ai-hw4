"""Dry-run a Kaggle inference notebook locally (CPU only) with a fake vLLM, before pushing it to a GPU.

    python scripts/dry_run_notebook.py notebooks/02_prompting.ipynb [--set RUN_TEST=False]

The fake model is not a solver: it copies the gold train answer for 60% of the problems and writes 12345 otherwise,
sometimes in the other answer form, and for tool prompts it writes a tiny program (some that crash), so every code path
of the notebook runs: parsing, sandboxed execution and fallback, voting, normalization, logging, submission. Kaggle-only
cells (inputs under /kaggle/input, pip install) are skipped; outputs go to a temporary folder.
"""
import argparse
import ast
import hashlib
import json
import os
import sys
import tempfile
import time
import types
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))
WRONG = "12345"


def fake_output(prompt: str, gold: str, salt: str) -> str:
    h = int(hashlib.md5(f"{prompt}|{salt}".encode()).hexdigest(), 16)
    ans = gold if h % 10 < 6 else WRONG
    if h % 5 == 0 and "/" in ans:  # the right value in the other form (0.926 for 463/500) when exact
        value = Fraction(ans)
        if all(p in (2, 5) for p in _prime_factors(value.denominator)):
            ans = str(Decimal(value.numerator) / Decimal(value.denominator))
    if "програми на Python" in prompt:
        if h % 7 == 0:
            return f"```python\nanswer = 1 / 0\n```\nВідповідь: {ans}"
        literal = f"Fraction('{ans}')" if "/" in ans else f"Decimal('{ans}')" if "." in ans else ans
        return (f"Короткий план.\n```python\nfrom decimal import Decimal\nfrom fractions import Fraction\n"
                f"answer = {literal}\nprint(answer)\n```\nВідповідь: {ans}")
    return f"Міркування крок за кроком.\nВідповідь: {ans}"


def _prime_factors(n: int) -> set[int]:
    out, p = set(), 2
    while n > 1 and p * p <= n:
        while n % p == 0:
            out.add(p)
            n //= p
        p += 1
    return out | ({n} if n > 1 else set())


def fake_vllm_module(gold: dict[str, str], fail_fewshot_once: bool = False) -> types.ModuleType:
    """A fake `vllm` module (LLM, SamplingParams) whose model copies gold train answers part of the time."""
    failures = {"left": int(fail_fewshot_once)}

    class SamplingParams:
        def __init__(self, n=1, temperature=1.0, top_p=1.0, max_tokens=16, seed=None):
            self.n, self.temperature, self.top_p, self.max_tokens, self.seed = n, temperature, top_p, max_tokens, seed

    class LLM:
        def __init__(self, model, dtype, **kwargs):
            if dtype == "float16":  # what vLLM 0.35 does for Gemma 3
                raise ValueError("The model type 'gemma3' does not support float16. Reason: Numerical instability.")
            if kwargs.get("max_num_seqs", 0) > 512:  # --set MAX_NUM_SEQS=999 tests the "did not load" path
                raise RuntimeError("CUDA out of memory (fake)")

        def chat(self, conversations, params, use_tqdm=False):
            if failures["left"] and len(conversations[0]) > 1:  # few-shot: like the Dynamo recompile-limit crash
                failures["left"] -= 1
                raise RuntimeError("EngineCore encountered an issue (fake)")
            outs = []
            for conv in conversations:
                prompt = conv[-1]["content"]
                question = prompt.rsplit("Задача: ", 1)[-1]
                texts = [fake_output(prompt, gold.get(question, "1"), f"{params.temperature}|{i}")
                         for i in range(params.n)]
                outs.append(types.SimpleNamespace(outputs=[types.SimpleNamespace(text=t) for t in texts]))
            return outs

    vllm = types.ModuleType("vllm")
    vllm.__version__, vllm.LLM, vllm.SamplingParams = "fake", LLM, SamplingParams
    return vllm


def train_gold() -> dict[str, str]:
    train = pd.read_csv(ROOT / "data" / "train.csv", dtype={"id": str, "answer": str})
    return dict(zip(train["statement"], train["answer"]))


def install_fake_vllm(gold: dict[str, str], fail_fewshot_once: bool = False) -> None:
    vllm = fake_vllm_module(gold, fail_fewshot_once)
    torch = types.ModuleType("torch")
    torch.__version__, torch.cuda = "fake", types.SimpleNamespace(device_count=lambda: 2, empty_cache=lambda: None)
    sys.modules.update(vllm=vllm, torch=torch)


def dry_run(notebook: Path, overrides: dict, out_dir: Path, fail_fewshot_once: bool = False) -> None:
    train = pd.read_csv(ROOT / "data" / "train.csv", dtype={"id": str, "answer": str})
    install_fake_vllm(dict(zip(train["statement"], train["answer"])), fail_fewshot_once)
    # what the skipped Kaggle inputs cell defines
    ns = {"os": os, "sys": sys, "time": time, "Path": Path, "T_START": time.time(),
          "SRC_DIR": ROOT / "results", "DATA_DIR": ROOT / "data", "MODEL_PATH": None}
    for cell in json.loads(notebook.read_text())["cells"]:
        src = "".join(cell["source"])
        if cell["cell_type"] != "code" or "find_input_dir" in src or src.startswith("%%capture"):
            continue
        t0 = time.time()
        exec(compile(src, f"{notebook.name}:{cell['id']}", "exec"), ns)
        if "parameters" in cell.get("metadata", {}).get("tags", []):
            ns.update(overrides)
        ns["OUT_DIR"] = str(out_dir)
        print(f"--- {cell['id']} ok ({time.time() - t0:.1f} s)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("notebook", type=Path)
    parser.add_argument("--set", nargs="*", default=[], metavar="NAME=VALUE",
                        help="override parameters (Python literals), e.g. RUN_TEST=False")
    parser.add_argument("--fail-fewshot-once", action="store_true",
                        help="the fake engine dies on the first few-shot batch (tests the restart path)")
    args = parser.parse_args()
    overrides = {k: ast.literal_eval(v) for k, v in (s.split("=", 1) for s in args.set)}
    out_dir = Path(tempfile.mkdtemp(prefix="dry_run_"))
    dry_run(args.notebook, overrides, out_dir, args.fail_fewshot_once)
    print("outputs in", out_dir, ":", sorted(p.name for p in out_dir.iterdir()))


if __name__ == "__main__":
    main()
