"""Tests for the pure parts of src/kaggle_utils.py (no Kaggle CLI calls)."""
import json
import shutil

import pytest

import kaggle_utils
from kaggle_utils import KAGGLE_DIR, check_model_sources, ignore_large_files, render_notebook, stage_kernel


def _nb(*cells):
    return {"cells": list(cells), "metadata": {}, "nbformat": 4, "nbformat_minor": 5}


def _code(source, tags=()):
    return {"cell_type": "code", "metadata": {"tags": list(tags)} if tags else {}, "source": source,
            "outputs": [], "execution_count": None}


def test_render_injects_params_after_parameters_cell():
    nb = _nb(_code("import os"), _code('MODEL_ID = "a"', ["parameters"]), _code("print(MODEL_ID)"))
    out = render_notebook(nb, {"MODEL_ID": "org/model", "MAX_TOKENS": 512}, "k1")
    sources = ["".join(c["source"]) for c in out["cells"]]
    assert len(sources) == 4 and sources[0] == "import os" and sources[3] == "print(MODEL_ID)"
    namespace = {}
    exec(sources[1] + "\n" + sources[2], namespace)
    assert namespace["KERNEL"] == "k1" and namespace["MODEL_ID"] == "org/model" and namespace["MAX_TOKENS"] == 512
    assert len(nb["cells"]) == 3  # input notebook is not modified


def test_render_replaces_previous_injection():
    nb = _nb(_code("X = 1", ["parameters"]))
    twice = render_notebook(render_notebook(nb, {"X": 2}, "k1"), {"X": 3}, "k2")
    injected = [c for c in twice["cells"] if "injected-parameters" in c["metadata"].get("tags", [])]
    assert len(injected) == 1 and "X = 3" in injected[0]["source"] and "'k2'" in injected[0]["source"]


def test_render_requires_parameters_cell():
    with pytest.raises(ValueError):
        render_notebook(_nb(_code("X = 1")), {"X": 2}, "k")


@pytest.mark.parametrize("kernel", sorted(p.parent.name for p in KAGGLE_DIR.glob("*/kernel-metadata.json")))
def test_every_kernel_stages_to_a_pushable_folder(kernel):
    stage = stage_kernel(kernel)
    try:
        meta = json.loads((stage / "kernel-metadata.json").read_text())
        notebook = json.loads((stage / meta["code_file"]).read_text(encoding="utf-8"))
    finally:
        shutil.rmtree(stage)
    assert meta["id"].endswith("/" + meta["title"])  # title must slugify to the id
    assert meta["enable_gpu"] and meta["enable_internet"] and meta["is_private"]
    assert meta["machine_shape"] == "NvidiaTeslaT4"
    assert "ukrainian-school-math-slm-hw4-ucu-ai-2026" in meta["competition_sources"]
    assert any(src.endswith("/hw4-src") for src in meta["dataset_sources"])
    assert any(c["metadata"].get("tags") == ["injected-parameters"] for c in notebook["cells"])


def test_ignore_large_files_lists_each_big_file_once(tmp_path):
    (tmp_path / "small.csv").write_text("x" * 10)
    (tmp_path / "big.csv").write_text("x" * 100)
    assert ignore_large_files(tmp_path, max_bytes=50) == ["big.csv"]
    assert ignore_large_files(tmp_path, max_bytes=50) == []
    assert (tmp_path / ".gitignore").read_text() == "big.csv\n"


def _fake_cli(monkeypatch, error=None):
    calls = []

    def fake(*args):
        calls.append(args)
        if error:
            raise RuntimeError(f"kaggle {' '.join(args)} failed:\n{error}")
        return "name size\n"
    monkeypatch.setattr(kaggle_utils, "kaggle", fake)
    return calls


def test_check_model_sources_lists_each_model_source(monkeypatch):
    calls = _fake_cli(monkeypatch)
    check_model_sources("hw4-02-prompting-gemma")
    assert calls == [("models", "instances", "versions", "files", "google/gemma-3/transformers/gemma-3-4b-it/1")]
    calls.clear()
    check_model_sources("hw4-02-prompting-mamay")  # no model source: no CLI call
    assert calls == []


def test_check_model_sources_explains_a_forbidden_model(monkeypatch):
    _fake_cli(monkeypatch, error="403 Client Error: Forbidden")
    with pytest.raises(RuntimeError, match="accept its license at https://www.kaggle.com/models/google/gemma-3"):
        check_model_sources("hw4-02-prompting-gemma")


def test_check_model_sources_reraises_other_errors(monkeypatch):
    _fake_cli(monkeypatch, error="500 Server Error")
    with pytest.raises(RuntimeError, match="500"):
        check_model_sources("hw4-02-prompting-gemma")
