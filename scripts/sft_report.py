"""SFT report (CPU only): the SFT model's val accuracy against the best prompting configurations, paired.

    python scripts/sft_report.py [--run sft_A_teacher] [--results-dir results]
    python scripts/sft_report.py --ablation sft_B_teacher_verified   # SFT B vs SFT A vs MamayLM -> sft_ablation.md

Reads the per-row val tables in results/raw/ (statement normalization, the default post-processing) and writes
results/sft_table.md: accuracy, McNemar tests of the SFT model against the references, and per-skill accuracy on the
five arithmetic skills that the strict teacher check left without examples (filled by the steps-only fallback).
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))

from error_analysis import compare_runs, load_val_outputs, per_skill  # noqa: E402

MAMAY, GEMMA = "MamayLM-Gemma-3-4B-IT-v1.0", "gemma-3-4b-it"
NORM = "statement"
FALLBACK_SKILLS = ["N-ADD-MULTI", "N-SUB-MULTI", "N-DIV-MULTI", "D-ADD", "D-SUB"]
PUBLISHED = {"sft_A_teacher": "https://huggingface.co/ssychak/mamaylm-4b-ukr-math5-lora"}  # public LoRA adapters


def references(raw: Path) -> dict[str, Path]:
    """Label -> val table of the prompting runs the SFT model is compared with."""
    return {"MamayLM cot SC n=8": raw / f"val_{MAMAY}_sc8_cot.csv",
            "Gemma tool_cot greedy": raw / f"val_{GEMMA}_tool_cot.csv",
            "MamayLM tool_cot greedy (before SFT)": raw / f"val_{MAMAY}_tool_cot.csv",
            "MamayLM cot greedy (before SFT)": raw / f"val_{MAMAY}_cot.csv"}


def md_table(df: pd.DataFrame) -> str:
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(map(str, row)) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def pct(x: float) -> str:
    return f"{100 * x:.1f}"


def p_str(p: float) -> str:
    """McNemar p for a table: 4 decimals, '<0.0001' below that (not a rounded 0.0)."""
    return "<0.0001" if p < 1e-4 else f"{p:.4f}"


def ablation(raw: Path, run_a: str, run_b: str) -> str:
    """results/sft_ablation.md: SFT B (no steps-only fallback) vs SFT A vs MamayLM before SFT, all tool_cot greedy."""
    runs = {"SFT B (verified only)": load_val_outputs(raw / f"val_{MAMAY}__{run_b}_tool_cot.csv", NORM),
            "SFT A (verified + fallback)": load_val_outputs(raw / f"val_{MAMAY}__{run_a}_tool_cot.csv", NORM),
            "MamayLM (before SFT)": load_val_outputs(raw / f"val_{MAMAY}_tool_cot.csv", NORM)}
    names = list(runs)
    acc = [{"model (tool_cot, greedy)": n, "val %": pct(r["correct"].mean())} for n, r in runs.items()]
    tests = []
    for a, b in [(names[0], names[1]), (names[0], names[2]), (names[1], names[2])]:
        c = compare_runs(runs[a], runs[b])
        tests.append({"A": a, "B": b, "A %": pct(c["acc_a"]), "B %": pct(c["acc_b"]), "only A right": c["only_a"],
                      "only B right": c["only_b"], "McNemar p": p_str(c["mcnemar_p"])})
    skills = pd.DataFrame({"n": per_skill(runs[names[0]])["n"].reindex(FALLBACK_SKILLS)})
    for n, r in runs.items():
        skills[n] = per_skill(r)["acc"].reindex(FALLBACK_SKILLS)
    skills["Δ B − A"] = skills[names[0]] - skills[names[1]]
    skills["Δ B − before SFT"] = skills[names[0]] - skills[names[2]]
    shown = skills.apply(lambda c: c if c.name == "n" else c.map(
        lambda v: f"{100 * v:+.1f}" if c.name.startswith("Δ") else pct(v)))
    rest = {n: r[~r["skill"].isin(FALLBACK_SKILLS)]["correct"].mean() for n, r in runs.items()}
    return "\n".join([
        f"# SFT ablation: the steps-only fallback ({run_b} vs {run_a})", "",
        "Same notebook and hyperparameters; SFT B trains on SFT A's file without the 554 `*_nosteps` examples "
        "(1449 teacher-verified examples, 792 problems, vs 2003 / 1074). Validation, 400 rows, statement "
        "normalization.", "", md_table(pd.DataFrame(acc)), "", "## Paired comparisons (McNemar)", "",
        md_table(pd.DataFrame(tests)), "",
        "## The five arithmetic skills that only the fallback covers (accuracy %, 14–16 rows each: noisy)", "",
        md_table(shown.rename_axis("skill").reset_index()), "",
        "Other 24 skills (pooled): " + ", ".join(f"{n} {pct(v)}%" for n, v in rest.items()) + ".", ""])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", default="sft_A_teacher")
    parser.add_argument("--ablation", default=None, help="run name of SFT B: write results/sft_ablation.md only")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    raw = args.results_dir / "raw"
    if args.ablation:
        md = ablation(raw, args.run, args.ablation)
        (args.results_dir / "sft_ablation.md").write_text(md)
        print(md)
        return
    sft = {s: load_val_outputs(raw / f"val_{MAMAY}__{args.run}_{s}.csv", NORM) for s in ("tool_cot", "cot")}
    refs = {label: load_val_outputs(path, NORM) for label, path in references(raw).items()}

    acc = [{"configuration": f"SFT {args.run} · {s} greedy", "val %": pct(r["correct"].mean())} for s, r in sft.items()]
    acc += [{"configuration": label, "val %": pct(r["correct"].mean())} for label, r in refs.items()]

    pairs = [("tool_cot", label) for label in refs] + [("cot", "MamayLM cot greedy (before SFT)"),
                                                       ("cot", "MamayLM cot SC n=8")]
    tests = []
    for strategy, label in pairs:
        c = compare_runs(sft[strategy], refs[label])
        tests.append({"SFT": f"{strategy} greedy", "vs": label, "SFT %": pct(c["acc_a"]), "other %": pct(c["acc_b"]),
                      "only SFT right": c["only_a"], "only other right": c["only_b"], "McNemar p": p_str(c["mcnemar_p"])})

    skills = pd.DataFrame({"n": per_skill(sft["tool_cot"])["n"].reindex(FALLBACK_SKILLS)})
    for name, r in [("SFT tool_cot", sft["tool_cot"]), ("SFT cot", sft["cot"]), *refs.items()]:
        skills[name] = per_skill(r)["acc"].reindex(FALLBACK_SKILLS)
    base = skills["MamayLM tool_cot greedy (before SFT)"]
    skills["Δ SFT tool_cot vs MamayLM tool_cot"] = skills["SFT tool_cot"] - base
    skills["Δ SFT tool_cot vs MamayLM SC n=8"] = skills["SFT tool_cot"] - skills["MamayLM cot SC n=8"]
    shown = skills.apply(lambda c: c if c.name == "n" else c.map(lambda v: f"{100 * v:+.1f}" if c.name.startswith("Δ")
                                                                 else pct(v)))

    md = [f"# SFT {args.run}: validation (400 rows, statement normalization)", "",
          *([f"LoRA adapter on Hugging Face (public): {PUBLISHED[args.run]}", ""] if args.run in PUBLISHED else []),
          md_table(pd.DataFrame(acc)), "", "## Paired comparisons (McNemar, same 400 rows)", "",
          md_table(pd.DataFrame(tests)), "",
          "## The five arithmetic skills covered only by the steps-only fallback (accuracy %, 14–16 rows each: noisy)",
          "", md_table(shown.rename_axis("skill").reset_index()), ""]
    out = args.results_dir / "sft_table.md"
    out.write_text("\n".join(md))
    print("\n".join(md))
    print("wrote", out)


if __name__ == "__main__":
    main()
