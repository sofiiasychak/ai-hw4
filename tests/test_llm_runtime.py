import pytest

from llm_runtime import ENGINE_ARGS, attention_for, kv_cache_tokens, load_with_fallback, looks_garbled


def _loader(refuse_fp16=True, error=None):
    calls = []

    def load(dtype):
        calls.append(dtype)
        if error is not None:
            raise error
        if refuse_fp16 and dtype == "float16":
            raise ValueError("The model type 'gemma3' does not support float16. Reason: Numerical instability.")
        return f"engine-{dtype}"

    return load, calls


def test_fallback_to_float32_when_vllm_refuses_float16():
    load, calls = _loader()
    llm, dtype, note = load_with_fallback(load, "float16")
    assert (llm, dtype, calls) == ("engine-float32", "float32", ["float16", "float32"])
    assert "FLEX_ATTENTION" in note


def test_no_fallback_when_float16_is_accepted():
    load, calls = _loader(refuse_fp16=False)
    assert load_with_fallback(load, "float16") == ("engine-float16", "float16", "")
    assert calls == ["float16"]


@pytest.mark.parametrize("error", [ValueError("not enough KV cache memory"), RuntimeError("float16 kernels")])
def test_other_errors_are_not_swallowed(error):
    load, _ = _loader(error=error)
    with pytest.raises(type(error)):
        load_with_fallback(load, "float16")


def test_float32_failure_is_not_chained_to_the_fp16_refusal():
    def load(dtype):
        if dtype == "float16":
            raise ValueError("float16 is not supported for gemma3")
        raise RuntimeError("engine init failed")

    with pytest.raises(RuntimeError) as info:
        load_with_fallback(load, "float16")
    assert info.value.__context__ is None


def test_attention_and_engine_settings():
    assert attention_for("float32") == "FLEX_ATTENTION" and attention_for("float16") == "auto"
    assert ENGINE_ARGS["max_model_len"] >= 2048 + 1024
    assert ENGINE_ARGS["max_num_batched_tokens"] <= ENGINE_ARGS["max_model_len"]


def test_kv_cache_tokens_tolerates_missing_attributes():
    assert kv_cache_tokens(object()) is None


@pytest.mark.parametrize("text, bad", [
    ("", True),
    ("<pad><pad><pad><pad><pad><pad><pad>", True),
    ("lorem ipsum dolor sit amet consectetur adipiscing", True),
    ("Додамо числа: 12 + 5 = 17.\nВідповідь: 17", False),
    ("Спочатку знайдемо суму двох чисел і перевіримо результат.", False),
])
def test_looks_garbled(text, bad):
    assert looks_garbled(text) is bad


def test_load_hf_token_outside_kaggle_returns_false(monkeypatch, capsys):
    from llm_runtime import load_hf_token
    monkeypatch.delenv("HF_TOKEN", raising=False)
    assert load_hf_token() is False
    assert "HF_TOKEN secret not loaded" in capsys.readouterr().out


def test_find_local_model(tmp_path):
    from llm_runtime import find_local_model
    model_dir = tmp_path / "gemma-3" / "transformers" / "gemma-3-4b-it" / "1"
    model_dir.mkdir(parents=True)
    (model_dir / "config.json").write_text("{}")
    assert find_local_model("google/gemma-3-4b-it", tmp_path) is None     # no tokenizer: not a model folder
    (model_dir / "tokenizer_config.json").write_text("{}")
    assert find_local_model("google/gemma-3-4b-it", tmp_path) == model_dir
    assert find_local_model("INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0", tmp_path) is None
    assert find_local_model("google/gemma-3-4b-it", tmp_path / "missing") is None


def test_shutdown_stops_the_engine_core():
    import types

    from llm_runtime import shutdown

    stopped = []
    llm = types.SimpleNamespace(llm_engine=types.SimpleNamespace(
        engine_core=types.SimpleNamespace(shutdown=lambda: stopped.append(True))))
    shutdown(llm)
    shutdown(object())  # an engine without engine_core: nothing to stop
    assert stopped == [True]


def test_gpu_memory_without_nvidia_smi(monkeypatch):
    import llm_runtime

    monkeypatch.setenv("PATH", "")
    assert llm_runtime.gpu_memory_used_mib() == []
    assert llm_runtime.wait_gpus_free(timeout_s=0) == []


def test_raise_flex_recompile_limit_without_vllm():
    import importlib.util

    from llm_runtime import raise_flex_recompile_limit

    if importlib.util.find_spec("vllm") is None:
        assert raise_flex_recompile_limit() is False
