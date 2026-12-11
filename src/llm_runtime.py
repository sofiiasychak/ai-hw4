"""vLLM setup for Gemma 3 4B models on Kaggle GPU T4 x2, shared by every inference notebook.

Why these settings (found on Kaggle, vLLM 0.35):
  * vLLM refuses float16 for Gemma 3 (activation overflow), and T4 has no bfloat16, so the model runs in
    float32 with tensor parallel 2 (~8 GiB of weights per GPU).
  * The default Triton attention needs 80 KB shared memory per block for head_dim 256 in float32; T4 has 64 KB.
    FlexAttention with 16x16 tiles needs ~48 KB.
  * With vLLM's defaults (256 sequences, 4096 tokens) warm-up buffers and CUDA graphs left 0.04 GiB for the KV
    cache, so ENGINE_ARGS caps the batch and the sequence length.
  * vLLM's FlexAttention backend compiles its kernel per actual sequence length and sets torch's Dynamo
    recompile_limit to 16 when imported; the long few-shot prompts exceeded it ("Dynamo recompile limit exceeded",
    engine dead). load_llm imports that module and raises the limit before the engine starts; vLLM forks its
    processes by default, so they inherit it.

vllm is imported inside load_llm, so this module also imports locally (tests) without vllm installed.
"""
from __future__ import annotations

import gc
import os
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Callable

RECOMPILE_LIMIT = 1024
FP32_ATTENTION = {"backend": "FLEX_ATTENTION", "flex_attn_block_m": 16, "flex_attn_block_n": 16}
ENGINE_ARGS = {
    "max_model_len": 3072,            # prompt (<= ~2000 tokens) + 1024 generated tokens
    "max_num_seqs": 32,               # sampler warm-up and CUDA graphs scale with this
    "max_num_batched_tokens": 2048,   # prefill chunk; longer prompts are chunked
    "gpu_memory_utilization": 0.95,
    "limit_mm_per_prompt": {"image": 0},  # text only: no vision memory
}


def load_hf_token() -> bool:
    """Put the Kaggle secret HF_TOKEN into the environment (needed for the gated Gemma)."""
    try:
        from kaggle_secrets import UserSecretsClient
        os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
        return True
    except Exception as e:  # not on Kaggle, secret not attached, or the secrets service unreachable
        print("HF_TOKEN secret not loaded:", type(e).__name__, str(e)[:160])  # message only, no token
        return False


def find_local_model(model_id: str, root="/kaggle/input") -> Path | None:
    """Folder of a Kaggle Models copy of `model_id` attached as a model source (e.g. .../gemma-3-4b-it/1), if any.

    Kaggle's copy of a gated model needs no HF token: the license is accepted once on the Kaggle model page.
    """
    root, name = Path(root), model_id.split("/")[-1].lower()
    if not root.exists():
        return None
    for config in sorted(root.rglob("config.json")):
        folder = config.parent
        if name in str(folder).lower() and (folder / "tokenizer_config.json").exists():
            return folder
    return None


def check_model_access(model_id: str) -> None:
    """Raise HTTPError 401/403 now (before installing vLLM) if the model is gated and HF_TOKEN has no access."""
    req = urllib.request.Request(f"https://huggingface.co/{model_id}/resolve/main/config.json", method="HEAD")
    if os.environ.get("HF_TOKEN"):
        req.add_header("Authorization", f"Bearer {os.environ['HF_TOKEN']}")
    urllib.request.urlopen(req, timeout=30)


def attention_for(dtype: str) -> str:
    return FP32_ATTENTION["backend"] if dtype == "float32" else "auto"


def raise_flex_recompile_limit(limit: int = RECOMPILE_LIMIT) -> bool:
    """Import vLLM's FlexAttention backend (it sets torch._dynamo recompile_limit = 16) and raise the limit.

    Must run in the notebook process before the engine starts: vLLM forks its engine and worker processes, which
    inherit the setting. Returns False if vLLM or the backend is not available (e.g. local tests).
    """
    try:
        import torch._dynamo
        import vllm.v1.attention.backends.flex_attention  # noqa: F401  (import sets the limit to 16)
    except ImportError:
        return False
    torch._dynamo.config.recompile_limit = limit
    torch._dynamo.config.accumulated_recompile_limit = max(limit, torch._dynamo.config.accumulated_recompile_limit)
    if os.environ.get("VLLM_WORKER_MULTIPROC_METHOD", "fork") != "fork":
        print("warning: vLLM does not fork its workers; they will not inherit the recompile limit")
    return True


def load_llm(model_id: str, dtype: str, n_gpus: int, seed: int, **overrides):
    """A vLLM engine with ENGINE_ARGS (overridable) and, in float32, FlexAttention."""
    from vllm import LLM

    args = {**ENGINE_ARGS, **overrides}
    if dtype == "float32":
        args.setdefault("attention_config", FP32_ATTENTION)
    if args.get("attention_config", {}).get("backend") == "FLEX_ATTENTION":
        raise_flex_recompile_limit()
    return LLM(model=model_id, dtype=dtype, tensor_parallel_size=n_gpus, seed=seed, **args)


def _try(load: Callable[[str], object], dtype: str):
    """load(dtype), or None when vLLM refuses float16 for this model (a config check, before GPU memory is used)."""
    try:
        return load(dtype)
    except ValueError as e:
        if dtype != "float16" or "float16" not in str(e):
            raise
        print("vLLM refused float16:", str(e).strip().splitlines()[-1][:200])
        return None


def load_with_fallback(load: Callable[[str], object], dtype: str):
    """(engine, dtype, note): try `dtype`; if vLLM refuses float16, load float32 instead.

    The float32 engine is created outside the except block, so its errors are not chained to the refusal.
    """
    llm = _try(load, dtype)
    if llm is not None:
        return llm, dtype, ""
    return load("float32"), "float32", f"fp16 refused by vLLM -> float32, {attention_for('float32')}"


def kv_cache_tokens(llm) -> int | None:
    """Tokens that fit in the KV cache (None if this vLLM version does not expose it)."""
    try:
        cache = llm.llm_engine.vllm_config.cache_config
        return int(cache.num_gpu_blocks * cache.block_size)
    except (AttributeError, TypeError):
        return None


def looks_garbled(text: str) -> bool:
    """fp16 overflow in Gemma 3 shows up as empty output, pad/unk tokens or text without Ukrainian words."""
    if len(text.strip()) < 20 or "<pad>" in text or "<unk>" in text:
        return True
    letters = [ch for ch in text if ch.isalpha()]
    cyrillic = sum("Ѐ" <= ch <= "ӿ" for ch in letters)
    return "Відповідь" not in text and (not letters or cyrillic / len(letters) < 0.3)


def chat(llm, conversations: list, params) -> tuple[list[list[str]], float]:
    """Batched chat generation: (n sampled texts per conversation, seconds)."""
    t0 = time.time()
    outs = llm.chat(conversations, params, use_tqdm=False)
    return [[c.text for c in o.outputs] for o in outs], time.time() - t0


def shutdown(llm) -> None:
    """Stop an engine's worker processes so another engine can load in this session (drop your references too)."""
    core = getattr(getattr(llm, "llm_engine", None), "engine_core", None)
    if core is not None and hasattr(core, "shutdown"):
        core.shutdown()
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except (ImportError, AttributeError, RuntimeError):
        pass


def gpu_memory_used_mib() -> list[int]:
    """Memory in use per GPU, from nvidia-smi (creates no CUDA context in this process); [] without a GPU."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return [int(x) for x in out.split()]


def wait_gpus_free(max_used_mib: int = 1024, timeout_s: float = 180) -> list[int]:
    """Wait until every GPU uses at most `max_used_mib` (worker processes of a stopped engine exit asynchronously)."""
    t0 = time.time()
    while True:
        used = gpu_memory_used_mib()
        if all(u <= max_used_mib for u in used) or time.time() - t0 > timeout_s:
            return used
        time.sleep(5)


def merge_lora(base: str, adapter_dir, out_dir) -> tuple[Path, int]:
    """Merge a PEFT LoRA adapter (e.g. the 04 SFT output) into its base model and save it for vLLM.

    The base loads in float16 on the CPU (the GPUs stay free for vLLM); the processor (tokenizer, chat template) is
    the base's. Raises if no adapter weight was loaded (all lora_B zero: module names did not match the base).
    Returns (out_dir, number of LoRA modules with weights).
    """
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    model = AutoModelForImageTextToText.from_pretrained(base, torch_dtype=torch.float16, low_cpu_mem_usage=True)
    model = PeftModel.from_pretrained(model, str(adapter_dir))
    n_loaded = sum(1 for name, p in model.named_parameters() if "lora_B" in name and bool(p.detach().abs().sum() > 0))
    if n_loaded == 0:
        raise RuntimeError(f"no LoRA weight of {adapter_dir} was loaded into {base}")
    model.merge_and_unload().save_pretrained(str(out_dir), safe_serialization=True)
    AutoProcessor.from_pretrained(base).save_pretrained(str(out_dir))
    del model
    gc.collect()
    return Path(out_dir), n_loaded
