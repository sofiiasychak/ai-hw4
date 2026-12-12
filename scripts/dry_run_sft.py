"""Dry-run notebooks/04_sft.ipynb locally (CPU only): fake Unsloth/TRL/datasets/torch, and a fake vLLM in the
evaluation subprocess.

    python scripts/dry_run_sft.py [--examples 60] [--params kaggle/hw4-04-sft-b-mamay/params.json]

Nothing is trained: the fake trainer writes a made-up loss curve. The point is that every cell, the data checks, the
saving, the evaluation subprocess (src/evaluate.py with the fake vLLM of dry_run_notebook.py), the results lines and
the submission run end to end. The SFT examples are fake teacher solutions for the first train-part rows.
"""
import argparse
import json
import math
import os
import shutil
import sys
import tempfile
import time
import types
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))
sys.path.append(str(ROOT / "scripts"))
from dry_run_colab import fake_solution  # noqa: E402
from hw4_data import split_val  # noqa: E402

NOTEBOOK = ROOT / "notebooks" / "04_sft.ipynb"
FAKE_VLLM_PACKAGE = '''import sys
sys.path.insert(0, {scripts!r})
from dry_run_notebook import fake_vllm_module, train_gold
_fake = fake_vllm_module(train_gold())
LLM, SamplingParams, __version__ = _fake.LLM, _fake.SamplingParams, _fake.__version__
'''


class Tokenizer:
    """Gemma-3-like chat formatting; one 'token' per 3 characters; labels are character codes."""

    def apply_chat_template(self, messages, tokenize=False):
        turns = "".join(f"<start_of_turn>{'model' if m['role'] == 'assistant' else m['role']}\n{m['content']}"
                        "<end_of_turn>\n" for m in messages)
        return "<bos>" + turns

    def __call__(self, text):
        return {"input_ids": list(range(len(text) // 3))}

    def decode(self, ids):
        return "".join(map(chr, ids))

    def save_pretrained(self, path):
        Path(path).mkdir(parents=True, exist_ok=True)
        Path(path, "tokenizer_config.json").write_text("{}")


class Model:
    MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

    def named_parameters(self):
        return [(f"model.language_model.layers.0.{m}.lora_A.default.weight",
                 types.SimpleNamespace(numel=lambda: 1000, requires_grad=True)) for m in self.MODULES]

    def parameters(self):
        return [p for _, p in self.named_parameters()]

    def save_pretrained(self, path):
        Path(path).mkdir(parents=True, exist_ok=True)
        Path(path, "adapter_config.json").write_text(json.dumps({"r": 16}))

    def save_pretrained_merged(self, path, tokenizer, save_method):
        assert save_method == "merged_16bit"
        Path(path).mkdir(parents=True, exist_ok=True)
        Path(path, "config.json").write_text("{}")


class Dataset(list):
    @classmethod
    def from_dict(cls, columns):
        keys = list(columns)
        return cls(dict(zip(keys, values)) for values in zip(*columns.values()))


class SFTTrainer:
    def __init__(self, model, tokenizer, train_dataset, eval_dataset, args):
        self.args, self.train_dataset, self.eval_dataset = args, train_dataset, eval_dataset
        self.state = types.SimpleNamespace(log_history=[])

    def train(self):
        a = self.args
        steps = math.ceil(len(self.train_dataset) / (a.per_device_train_batch_size * a.gradient_accumulation_steps))
        steps *= a.num_train_epochs
        for step in range(1, steps + 1):
            if step % a.logging_steps == 0:
                self.state.log_history.append({"loss": 0.3 + math.exp(-step / 10), "step": step})
            if step % a.eval_steps == 0:
                self.state.log_history.append({"eval_loss": 0.35 + math.exp(-step / 12), "step": step})
        return types.SimpleNamespace(training_loss=0.4)


def train_on_responses_only(trainer, instruction_part, response_part):
    for row in trainer.train_dataset:
        prompt, response = row["text"].split(response_part, 1)
        row["labels"] = [-100] * (len(prompt) // 3) + [ord(c) for c in response]
    return trainer


def install_fakes() -> None:
    unsloth = types.ModuleType("unsloth")
    unsloth.FastModel = types.SimpleNamespace(from_pretrained=lambda **kw: (Model(), Tokenizer()),
                                              get_peft_model=lambda model, **kw: model)
    templates = types.ModuleType("unsloth.chat_templates")
    templates.get_chat_template = lambda tokenizer, name: tokenizer
    templates.train_on_responses_only = train_on_responses_only
    datasets = types.ModuleType("datasets")
    datasets.Dataset = Dataset
    trl = types.ModuleType("trl")
    trl.SFTConfig, trl.SFTTrainer = (lambda **kw: types.SimpleNamespace(**kw)), SFTTrainer
    torch = types.ModuleType("torch")
    torch.__version__ = "fake"
    torch.cuda = types.SimpleNamespace(get_device_name=lambda i: "fake T4", empty_cache=lambda: None,
                                       memory_allocated=lambda i: 0)
    sys.modules.update({"unsloth": unsloth, "unsloth.chat_templates": templates, "datasets": datasets, "trl": trl,
                        "torch": torch})


def fake_dataset_dir(tmp: Path, n_examples: int, sft_file: str = "teacher_sft.jsonl") -> Path:
    """A flat copy of what the hw4-src dataset holds: src/*.py, val_ids.json and a fake SFT file `sft_file`."""
    src = tmp / "hw4-src"
    src.mkdir()
    for f in (ROOT / "src").glob("*.py"):
        shutil.copy(f, src)
    shutil.copy(ROOT / "results" / "val_ids.json", src)
    train = pd.read_csv(ROOT / "data" / "train.csv", dtype={"id": str, "answer": str}, keep_default_na=False)
    tr_df, _ = split_val(train, ROOT / "results" / "val_ids.json")
    rows = []
    for r in tr_df.head(n_examples // 2).itertuples():
        for k in range(2):  # two distinct solutions per problem, as in the real file
            rows.append({"id": r.id, "skill": r.skill, "statement": r.statement, "answer": r.answer,
                         "solution": fake_solution(r.statement, r.answer, json.loads(r.steps or "[]"), k, True)
                         .split("</think>\n\n", 1)[-1].replace("**Відповідь:**", "Відповідь:"),
                         "source": "teacher"})
    (src / sft_file).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows))
    return src


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--examples", type=int, default=60)
    parser.add_argument("--params", type=Path, default=None,
                        help="a kernel's params.json (e.g. kaggle/hw4-04-sft-b-mamay/params.json), applied as overrides")
    args = parser.parse_args()
    params = json.loads(args.params.read_text()) if args.params else {}
    tmp = Path(tempfile.mkdtemp(prefix="dry_sft_"))
    out_dir = tmp / "working"
    out_dir.mkdir()
    src_dir = fake_dataset_dir(tmp, args.examples, params.get("SFT_FILE", "teacher_sft.jsonl"))
    fakes = tmp / "fakes" / "vllm"
    fakes.mkdir(parents=True)
    (fakes / "__init__.py").write_text(FAKE_VLLM_PACKAGE.format(scripts=str(ROOT / "scripts")))
    os.environ["PYTHONPATH"] = str(tmp / "fakes")  # the evaluation subprocess imports the fake vllm
    install_fakes()

    ns = {"os": os, "sys": sys, "time": time, "Path": Path, "T_START": time.time(), "SRC_DIR": src_dir,
          "DATA_DIR": ROOT / "data"}
    sys.path.append(str(src_dir))
    overrides = {**params, "INSTALL_EVAL_ENV": False, "TMP_DIR": str(tmp / "kaggle_tmp")}
    for cell in json.loads(NOTEBOOK.read_text())["cells"]:
        src = "".join(cell["source"])
        if cell["cell_type"] != "code" or "find_input_dir" in src or src.startswith("%%capture"):
            continue
        t0 = time.time()
        exec(compile(src, f"{NOTEBOOK.name}:{cell['id']}", "exec"), ns)
        if "parameters" in cell.get("metadata", {}).get("tags", []):
            ns.update(overrides)
        ns["OUT_DIR"] = str(out_dir)
        print(f"--- {cell['id']} ok ({time.time() - t0:.1f} s)")
    print("outputs in", out_dir, ":", sorted(p.name for p in out_dir.iterdir()))


if __name__ == "__main__":
    main()
