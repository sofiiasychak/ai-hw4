"""Dry-run notebooks/04b_sft_eval.ipynb locally (CPU only): fake torch/transformers/peft for the LoRA merge and a fake
vLLM in the evaluation subprocess.

    python scripts/dry_run_sft_eval.py [--adapter-dir outputs/hw4-04-sft-mamay/adapter]
        [--params kaggle/hw4-04-sft-eval-b-mamay/params.json]   # a kernel's parameters, as `push` injects them

Nothing is merged or generated: the fake PEFT model reports loaded LoRA weights and writes a config file. The point is
that every cell, the merge call and its check, the evaluation subprocess (src/evaluate.py with the fake vLLM of
dry_run_notebook.py), the results lines, the submission checks and the model card update run end to end. The adapter
folder only needs adapter_config.json and README.md (a fake one is written when none is given).
"""
import argparse
import json
import os
import shutil
import sys
import tempfile
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "scripts"))
from dry_run_sft import FAKE_VLLM_PACKAGE, fake_dataset_dir  # noqa: E402

NOTEBOOK = ROOT / "notebooks" / "04b_sft_eval.ipynb"


class Param:
    def __init__(self, value):
        self.value = value

    def detach(self):
        return self

    def abs(self):
        return Param(abs(self.value))

    def sum(self):
        return self.value


class Saved:
    def save_pretrained(self, path, **kwargs):
        Path(path).mkdir(parents=True, exist_ok=True)
        Path(path, f"{type(self).__name__.lower()}.json").write_text("{}")


class Model(Saved):
    pass


class Processor(Saved):
    pass


class Peft(Saved):
    def __init__(self, loaded: bool):
        self.loaded = loaded

    def named_parameters(self):
        return [(f"base_model.model.model.language_model.layers.{i}.mlp.down_proj.lora_B.default.weight",
                 Param(1.0 if self.loaded else 0.0)) for i in range(3)]

    def merge_and_unload(self):
        return Model()


def install_fakes(lora_loaded: bool = True) -> None:
    torch = types.ModuleType("torch")
    torch.__version__, torch.float16 = "fake", "float16"
    transformers = types.ModuleType("transformers")
    transformers.AutoModelForImageTextToText = types.SimpleNamespace(from_pretrained=lambda base, **kw: Model())
    transformers.AutoProcessor = types.SimpleNamespace(from_pretrained=lambda base, **kw: Processor())
    peft = types.ModuleType("peft")
    peft.PeftModel = types.SimpleNamespace(from_pretrained=lambda model, path: Peft(lora_loaded))
    sys.modules.update(torch=torch, transformers=transformers, peft=peft)


def fake_adapter_input(tmp: Path, adapter_dir: Path | None, loss_file: str = "sft_A_loss.csv") -> Path:
    """What the 04 kernel output holds: adapter/ (config, model card draft) and its loss CSV."""
    out = tmp / "hw4-04-sft-mamay"
    if adapter_dir:
        (out / "adapter").mkdir(parents=True)
        for name in ("adapter_config.json", "README.md"):
            shutil.copy(adapter_dir / name, out / "adapter" / name)
    else:
        (out / "adapter").mkdir(parents=True)
        (out / "adapter" / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 16}))
        (out / "adapter" / "README.md").write_text("# card\n\n## Validation\n\n(draft: added after evaluation)\n")
    (out / loss_file).write_text("loss,step,eval_loss,train_runtime\n0.5,5,,\n0.11,235,,\n,238,0.14,\n"
                                        ",238,,5189.4\n")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--adapter-dir", type=Path, default=None)
    parser.add_argument("--lora-not-loaded", action="store_true", help="the merge check must fail")
    parser.add_argument("--params", type=Path, default=None, help="a kernel's params.json, applied as overrides")
    args = parser.parse_args()
    params = json.loads(args.params.read_text()) if args.params else {}
    loss_file = params.get("LOSS_FILE", "sft_A_loss.csv")
    tmp = Path(tempfile.mkdtemp(prefix="dry_sft_eval_"))
    out_dir = tmp / "working"
    out_dir.mkdir()
    src_dir = fake_dataset_dir(tmp, 20)
    adapter_input = fake_adapter_input(tmp, args.adapter_dir, loss_file)
    fakes = tmp / "fakes" / "vllm"
    fakes.mkdir(parents=True)
    (fakes / "__init__.py").write_text(FAKE_VLLM_PACKAGE.format(scripts=str(ROOT / "scripts")))
    os.environ["PYTHONPATH"] = str(tmp / "fakes")  # the evaluation subprocess imports the fake vllm
    install_fakes(lora_loaded=not args.lora_not_loaded)

    ns = {"os": os, "sys": sys, "time": time, "Path": Path, "T_START": time.time(), "SRC_DIR": src_dir,
          "DATA_DIR": ROOT / "data", "ADAPTER_DIR": adapter_input / "adapter",
          "LOSS_CSV": adapter_input / loss_file, "MODEL_PATH": None}
    sys.path.append(str(src_dir))
    overrides = {**params, "TMP_DIR": str(tmp / "kaggle_tmp")}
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
    print("model card validation section:", (out_dir / "adapter" / "README.md").read_text().split("## Validation")[-1])


if __name__ == "__main__":
    main()
