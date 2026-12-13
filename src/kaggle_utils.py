"""Kaggle CLI helpers: push notebooks, collect outputs, version the dataset."""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import tempfile
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KAGGLE_DIR = ROOT / "kaggle"
RESULTS_DIR = ROOT / "results"
OUTPUTS_DIR = ROOT / "outputs"
DATASET_META_DIR = KAGGLE_DIR / "hw4-src"
TRAIN_DATA_DIR = ROOT / "train_data"

COMPETITION = "ukrainian-school-math-slm-hw4-ucu-ai-2026"
ACCELERATOR = "NvidiaTeslaT4"  # GPU T4 x2
FINISHED = {"complete", "error", "cancel_acknowledged"}
MAX_COMMITTED_BYTES = 5 * 2**20  # 5 MB


def kaggle(*args: str) -> str:
    """Run a Kaggle CLI command and return its stdout."""
    proc = subprocess.run(["kaggle", *args], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"kaggle {' '.join(args)} failed:\n{proc.stdout}{proc.stderr}")
    return proc.stdout


# ---------------- competition data ----------------
def download_competition_data(dest: Path = ROOT / "data") -> list[Path]:
    """Download and unzip the competition files into `dest`."""
    dest.mkdir(parents=True, exist_ok=True)
    kaggle("competitions", "download", COMPETITION, "-p", str(dest), "-q")
    archive = dest / f"{COMPETITION}.zip"
    with zipfile.ZipFile(archive) as zf:
        names = zf.namelist()
        zf.extractall(dest)
    archive.unlink()
    return [dest / n for n in names]


# ---------------- shared dataset <user>/hw4-src ----------------
def dataset_files() -> list[Path]:
    """All files of the dataset: src/*.py, val_ids.json and train_data/*."""
    files = sorted((ROOT / "src").glob("*.py")) + [RESULTS_DIR / "val_ids.json"]
    if TRAIN_DATA_DIR.exists():
        files += sorted(p for p in TRAIN_DATA_DIR.iterdir() if p.is_file() and not p.name.startswith("."))
    names = [f.name for f in files]
    duplicates = {n for n in names if names.count(n) > 1}
    if duplicates:
        raise ValueError(f"dataset file names must be unique (flat layout): {sorted(duplicates)}")
    return files


def stage_dataset() -> Path:
    """Copy the dataset files and metadata into a temporary folder."""
    stage = Path(tempfile.mkdtemp(prefix="hw4-src-"))
    for f in [*dataset_files(), DATASET_META_DIR / "dataset-metadata.json"]:
        shutil.copy2(f, stage / f.name)
    return stage


def _upload_dataset(*cli_args: str) -> str:
    stage = stage_dataset()
    try:
        return kaggle("datasets", *cli_args, "-p", str(stage))
    finally:
        shutil.rmtree(stage)


def create_dataset() -> str:
    """First upload of the dataset (private by default)."""
    return _upload_dataset("create")


def version_dataset(message: str) -> str:
    """Upload a new version of the dataset."""
    return _upload_dataset("version", "-m", message)


# ---------------- kernels ----------------
def kernel_metadata(name: str) -> dict:
    return json.loads((KAGGLE_DIR / name / "kernel-metadata.json").read_text())


def kernel_id(name: str) -> str:
    """'<user>/<slug>' from kaggle/<name>/kernel-metadata.json."""
    return kernel_metadata(name)["id"]


def _has_tag(cell: dict, tag: str) -> bool:
    return tag in cell.get("metadata", {}).get("tags", [])


def render_notebook(nb: dict, params: dict, kernel: str) -> dict:
    """Copy of `nb` with KERNEL and `params` injected after the parameters cell."""
    cells = [c for c in nb["cells"] if not _has_tag(c, "injected-parameters")]
    idx = next((i for i, c in enumerate(cells) if _has_tag(c, "parameters")), None)
    if idx is None:
        raise ValueError('notebook has no cell tagged "parameters"')
    lines = [f"# Parameters injected by kaggle_utils for kernel {kernel}", f"KERNEL = {kernel!r}"]
    lines += [f"{key} = {value!r}" for key, value in params.items()]
    injected = {"cell_type": "code", "id": "injected-parameters", "metadata": {"tags": ["injected-parameters"]},
                "execution_count": None, "outputs": [], "source": "\n".join(lines)}
    return {**nb, "cells": cells[:idx + 1] + [injected] + cells[idx + 1:]}


def stage_kernel(name: str) -> Path:
    """Temporary push folder: the rendered notebook and its metadata."""
    meta = kernel_metadata(name)
    params_file = KAGGLE_DIR / name / "params.json"
    params = json.loads(params_file.read_text()) if params_file.exists() else {}
    notebook = json.loads((KAGGLE_DIR / name / meta["code_file"]).read_text(encoding="utf-8"))
    stage = Path(tempfile.mkdtemp(prefix=f"{name}-"))
    (stage / f"{name}.ipynb").write_text(
        json.dumps(render_notebook(notebook, params, name), ensure_ascii=False), encoding="utf-8")
    (stage / "kernel-metadata.json").write_text(json.dumps({**meta, "code_file": f"{name}.ipynb"}, indent=2))
    return stage


def push_notebook(name: str, accelerator: str = ACCELERATOR, timeout_s: int | None = None,
                  no_run: bool = False) -> str:
    """Push kernel `name` as a new version and run it."""
    args = ["kernels", "push", "--accelerator", accelerator]
    if timeout_s:
        args += ["--timeout", str(timeout_s)]
    if no_run:
        args.append("--no-run")
    stage = stage_kernel(name)
    try:
        return kaggle(*args, "-p", str(stage))
    finally:
        shutil.rmtree(stage)


def kernel_status(name: str) -> str:
    """Status of the latest run: queued, running, complete, error, ..."""
    out = kaggle("kernels", "status", kernel_id(name))
    match = re.search(r'has status "(?:KernelWorkerStatus\.)?(\w+)"', out)
    if not match:
        raise RuntimeError(f"unexpected status output: {out.strip()}")
    return match.group(1).lower()


def wait_for_kernel(name: str, poll_s: int = 120, max_wait_s: int = 12 * 3600) -> str:
    """Poll until the latest run finishes; return its final status."""
    start = time.time()
    while (status := kernel_status(name)) not in FINISHED:
        if time.time() - start > max_wait_s:
            raise TimeoutError(f"{name} still {status} after {max_wait_s} s")
        time.sleep(poll_s)
    return status


def download_output(name: str, dest: Path | None = None, pattern: str | None = None) -> Path:
    """Download the latest run's output files (and log) into outputs/<name>/."""
    dest = dest or OUTPUTS_DIR / name
    dest.mkdir(parents=True, exist_ok=True)
    args = ["kernels", "output", kernel_id(name), "-p", str(dest), "-o", "-q"]
    if pattern:
        args += ["--file-pattern", pattern]
    kaggle(*args)
    return dest


LOG_KEY = ("kernel", "run", "strategy", "normalization", "time")


def log_key(line: str) -> tuple:
    """Identity of a results.jsonl line."""
    record = json.loads(line)
    record.setdefault("strategy", record.get("prompt"))
    return tuple(record.get(k) for k in LOG_KEY)


def append_new_lines(src: Path, dst: Path) -> int:
    """Append the lines of `src` that `dst` does not have yet."""
    existing = {log_key(line) for line in dst.read_text(encoding="utf-8").splitlines() if line.strip()} \
        if dst.exists() else set()
    new = []
    for line in src.read_text(encoding="utf-8").splitlines():
        if line.strip() and log_key(line) not in existing:
            existing.add(log_key(line))
            new.append(line)
    with dst.open("a", encoding="utf-8") as f:
        f.writelines(line + "\n" for line in new)
    return len(new)


def ignore_large_files(folder: Path, max_bytes: int = MAX_COMMITTED_BYTES) -> list[str]:
    """Add files above max_bytes to folder/.gitignore; return the new names."""
    gitignore = folder / ".gitignore"
    ignored = set(gitignore.read_text().split()) if gitignore.exists() else set()
    new = sorted(f.name for f in folder.iterdir()
                 if f.is_file() and f.stat().st_size > max_bytes and f.name not in ignored)
    if new:
        with gitignore.open("a") as fh:
            fh.writelines(f"{n}\n" for n in new)
    return new


def file_outputs(out: Path, results_dir: Path = RESULTS_DIR, outputs_dir: Path = OUTPUTS_DIR) -> dict[str, int]:
    """File a run's outputs into results/ and outputs/."""
    raw_dir, sub_dir = results_dir / "raw", results_dir / "submissions"
    for folder in (raw_dir, sub_dir, outputs_dir):
        folder.mkdir(parents=True, exist_ok=True)
    copied = {"raw": 0, "raw_gitignored": 0, "submissions": 0, "log_lines": 0}
    for f in [*out.glob("val_*.csv"), *out.glob("test_raw_*.csv")]:
        shutil.copy2(f, raw_dir / f.name)
        copied["raw"] += 1
    copied["raw_gitignored"] = len(ignore_large_files(raw_dir))
    for f in out.glob("executed_*.ipynb"):
        shutil.copy2(f, outputs_dir / f.name)
    for f in out.glob("submission_*.csv"):
        shutil.copy2(f, sub_dir / f.name)
        copied["submissions"] += 1
    if (out / "results.jsonl").exists():
        copied["log_lines"] = append_new_lines(out / "results.jsonl", results_dir / "results.jsonl")
    return copied


def collect_run(name: str) -> dict[str, int]:
    """Download a finished run into outputs/<name>/ and file it (file_outputs)."""
    return file_outputs(download_output(name))


def ingest_folder(folder: Path) -> dict[str, int]:
    """File outputs downloaded by hand, then delete the folder."""
    copied = file_outputs(folder)
    shutil.rmtree(folder)
    return copied


# ---------------- command line ----------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Kaggle helpers for HW4 (see module docstring).")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("download-data", help="download competition data into data/")
    sub.add_parser("dataset-create", help="create the private dataset <user>/hw4-src")
    version = sub.add_parser("dataset-version", help="upload a new dataset version")
    version.add_argument("-m", "--message", required=True)
    push = sub.add_parser("push", help="push a notebook and run it on GPU T4 x2")
    push.add_argument("name")
    push.add_argument("--timeout", type=int, default=None, help="run time limit, seconds")
    push.add_argument("--no-run", action="store_true", help="save a version without running it")
    for cmd in ("status", "wait", "collect"):
        sub.add_parser(cmd).add_argument("name")
    sub.add_parser("ingest", help="file a run's outputs downloaded by hand into a folder, then delete it"
                   ).add_argument("folder", type=Path)
    args = parser.parse_args()

    if args.cmd == "download-data":
        print("\n".join(str(p) for p in download_competition_data()))
    elif args.cmd == "dataset-create":
        print(create_dataset())
    elif args.cmd == "dataset-version":
        print(version_dataset(args.message))
    elif args.cmd == "push":
        print(push_notebook(args.name, timeout_s=args.timeout, no_run=args.no_run))
    elif args.cmd == "status":
        print(kernel_status(args.name))
    elif args.cmd == "wait":
        print(wait_for_kernel(args.name))
    elif args.cmd == "collect":
        print(collect_run(args.name))
    elif args.cmd == "ingest":
        print(ingest_folder(args.folder))


if __name__ == "__main__":
    main()
