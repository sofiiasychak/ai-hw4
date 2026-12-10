"""Dry-run colab/03_teacher_colab.ipynb locally (CPU only) with a fake Qwen3 and a fake Google Drive.

    python scripts/dry_run_colab.py [--limit 5] [--attention-fails]

The fake teacher is not a solver: it copies the gold train answer and the row's `steps` into a tiny program, and
for some problems writes a wrong answer, Russian text or round(), so every check, pass 2 (hints), the SFT selection
and the resume path run. The notebook runs twice on the same fake Drive (the second run must generate nothing new),
then scripts/teacher_report.py re-verifies the outputs. Shell and magic lines (!, %) are skipped.
"""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))
sys.path.append(str(ROOT / "scripts"))
from make_colab_bundle import build  # noqa: E402
from teacher import HINTS_HEADER  # noqa: E402

NOTEBOOK = ROOT / "colab" / "03_teacher_colab.ipynb"


def _literal(ans: str) -> str:
    return f"Fraction('{ans}')" if "/" in ans else f"Decimal('{ans}')" if "." in ans else ans


def fake_solution(question: str, gold: str, steps: list, sample: int, hinted: bool) -> str:
    hard = int(hashlib.md5(question.encode()).hexdigest(), 16) % 2 == 0  # needs the hints (pass 2)
    ans = "12345" if hard and not hinted else gold
    values = ", ".join(_literal(str(s)) for s in steps)
    prose = "Спочатку знайдемо проміжні значення, а потім обчислимо відповідь за умовою задачі."
    if sample == 1:
        prose = "Розв'яжемо задачу програмою: запишемо всі числа точно і порахуємо результат."
    if sample == 2 and not hinted:
        prose = "Сначала найдём промежуточные значения, это легко."
    code = f"from decimal import Decimal\nfrom fractions import Fraction\nsteps = [{values}]\nanswer = {_literal(ans)}"
    if sample == 3:
        code += "\nanswer = round(answer)" if "." not in ans and "/" not in ans else ""
    return f"<think>\n\n</think>\n\n{prose}\n```python\n{code}\nprint(answer)\n```\n**Відповідь:** {ans}"


def install_fakes(train: pd.DataFrame, attention_fails: bool) -> None:
    by_question = {r.statement: (r.answer, json.loads(r.steps or "[]")) for r in train.itertuples()}
    calls = {"llm": 0}

    class SamplingParams:
        def __init__(self, n=1, temperature=1.0, top_p=1.0, max_tokens=16, seed=None):
            self.n, self.temperature, self.max_tokens = n, temperature, max_tokens

    class Tokenizer:
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=True):
            think = "<think>\n\n</think>\n\n" if not enable_thinking else ""
            return "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages) + \
                "<|im_start|>assistant\n" + think

    class LLM:
        def __init__(self, model, dtype, **kwargs):
            calls["llm"] += 1
            assert model == "Qwen/Qwen3-4B" and dtype == "float16"
            if attention_fails and "attention_config" not in kwargs:
                raise RuntimeError("fake: default attention kernel needs more shared memory than sm75 has")

        def get_tokenizer(self):
            return Tokenizer()

        def chat(self, conversations, params, use_tqdm=False, chat_template_kwargs=None):
            assert chat_template_kwargs == {"enable_thinking": False}
            outs = []
            for conv in conversations:
                content = conv[-1]["content"]
                hinted = HINTS_HEADER in content
                question = content.split("\n\n" + HINTS_HEADER)[0].rsplit("Задача: ", 1)[-1]
                gold, steps = by_question[question]
                texts = [fake_solution(question, gold, steps, i, hinted) for i in range(params.n)]
                outs.append(types.SimpleNamespace(outputs=[
                    types.SimpleNamespace(text=t, token_ids=list(range(len(t) // 3)), finish_reason="stop")
                    for t in texts]))
            return outs

    vllm = types.ModuleType("vllm")
    vllm.__version__, vllm.LLM, vllm.SamplingParams = "fake", LLM, SamplingParams
    torch = types.ModuleType("torch")
    torch.__version__ = "fake"
    torch.cuda = types.SimpleNamespace(is_available=lambda: True, get_device_name=lambda i: "fake T4")
    colab = types.ModuleType("google.colab")
    colab.drive = types.SimpleNamespace(mount=lambda path: print(f"(fake) mounted {path}"))
    colab.files = types.SimpleNamespace(upload=lambda: (_ for _ in ()).throw(RuntimeError("upload not expected")))
    google = types.ModuleType("google")
    google.colab = colab
    sys.modules.update({"vllm": vllm, "torch": torch, "google": google, "google.colab": colab})


def run_notebook(overrides: dict) -> dict:
    ns = {}
    for cell in json.loads(NOTEBOOK.read_text())["cells"]:
        if cell["cell_type"] != "code":
            continue
        src = "\n".join(line for line in "".join(cell["source"]).splitlines() if not line.lstrip().startswith(("!", "%")))
        t0 = time.time()
        exec(compile(src, f"{NOTEBOOK.name}:{cell['id']}", "exec"), ns)
        if "parameters" in cell.get("metadata", {}).get("tags", []):
            ns.update(overrides)
        print(f"--- {cell['id']} ok ({time.time() - t0:.1f} s)")
    return ns


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--attention-fails", action="store_true", help="make the default attention fail to load")
    args = parser.parse_args()
    tmp = Path(tempfile.mkdtemp(prefix="dry_colab_"))
    drive_dir = tmp / "drive" / "hw4-teacher"
    drive_dir.mkdir(parents=True)
    build(drive_dir / "bundle.zip")  # as if uploaded to Drive beforehand
    train = pd.read_csv(ROOT / "data" / "train.csv", dtype={"id": str, "answer": str}, keep_default_na=False)
    install_fakes(train, args.attention_fails)
    overrides = {"LIMIT": args.limit, "DRIVE_DIR": str(drive_dir), "WORK_DIR": str(tmp / "work"), "CHUNK": 2}

    run_notebook(overrides)
    n_raw = len((drive_dir / "teacher_raw.jsonl").read_text().splitlines())
    print(f"\n=== rerun on the same Drive (resume): no new samples expected ({n_raw} so far)")
    run_notebook(overrides)
    assert len((drive_dir / "teacher_raw.jsonl").read_text().splitlines()) == n_raw, "the rerun generated again"

    print("\n=== local re-verification (scripts/teacher_report.py)")
    data = tmp / "data"
    data.mkdir()
    shutil.copy(ROOT / "data" / "train.csv", data / "train.csv")
    for name in ("teacher_raw.jsonl", "teacher_sft.jsonl", "teacher_log.json"):
        shutil.copy(drive_dir / name, data / name)
    subprocess.run([sys.executable, str(ROOT / "scripts" / "teacher_report.py"), "--data-dir", str(data),
                    "--results-dir", str(tmp / "results"), "--train-data-dir", str(tmp / "train_data")], check=True)
    print("outputs in", tmp)


if __name__ == "__main__":
    main()
