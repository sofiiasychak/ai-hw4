"""Tests for the pure parts of src/kaggle_utils.py (no Kaggle CLI calls)."""
import json
import shutil

import pytest

from kaggle_utils import (KAGGLE_DIR, append_new_lines, ignore_large_files, ingest_folder, render_notebook,
                          stage_kernel)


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


def _line(**fields):
    base = {"kernel": "hw4-02-prompting-gemma", "strategy": "cot", "normalization": "off", "time": "2026-12-11 13:43"}
    return json.dumps({**base, **fields})


def test_append_new_lines_skips_evaluations_already_logged(tmp_path):
    dst, src = tmp_path / "results.jsonl", tmp_path / "new.jsonl"
    dst.write_text(_line(val_acc=0.84) + "\n")
    src.write_text("\n".join([
        _line(val_acc=0.84, notes="same evaluation, other fields"),  # duplicate: same kernel, strategy, norm, time
        _line(normalization="statement"),                             # the same run, other normalization: new
        _line(time="2026-12-11 14:00"),                               # a later run: new
        _line(time="2026-12-11 14:00"),                               # repeated inside src: once
    ]) + "\n")
    assert append_new_lines(src, dst) == 2
    assert append_new_lines(src, dst) == 0
    assert len(dst.read_text().splitlines()) == 3


def test_ingest_folder_files_outputs_and_removes_the_folder(tmp_path, monkeypatch):
    import kaggle_utils
    results, outputs, run = tmp_path / "results", tmp_path / "outputs", tmp_path / "results-run"
    monkeypatch.setattr(kaggle_utils, "RESULTS_DIR", results)
    monkeypatch.setattr(kaggle_utils, "OUTPUTS_DIR", outputs)
    monkeypatch.setattr(kaggle_utils.file_outputs, "__defaults__", (results, outputs))
    run.mkdir()
    for name in ("val_m_cot.csv", "test_raw_m_cot.csv", "submission_m.csv", "executed_k.ipynb",
                 "__huggingface_repos__.json"):
        (run / name).write_text("x")
    (run / "results.jsonl").write_text(_line() + "\n")
    copied = ingest_folder(run)
    assert copied == {"raw": 2, "raw_gitignored": 0, "submissions": 1, "log_lines": 1}
    assert sorted(f.name for f in (results / "raw").iterdir()) == ["test_raw_m_cot.csv", "val_m_cot.csv"]
    assert (results / "submissions" / "submission_m.csv").exists() and (outputs / "executed_k.ipynb").exists()
    assert not run.exists()
