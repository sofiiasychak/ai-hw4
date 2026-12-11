"""SFT report (CPU only): the SFT model's val accuracy against the best prompting configurations, paired.

    python scripts/sft_report.py [--run sft_A_teacher] [--results-dir results]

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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", default="sft_A_teacher")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    raw = args.results_dir / "raw"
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
                      "only SFT right": c["only_a"], "only other right": c["only_b"], "McNemar p": c["mcnemar_p"]})

    skills = pd.DataFrame({"n": per_skill(sft["tool_cot"])["n"].reindex(FALLBACK_SKILLS)})
    for name, r in [("SFT tool_cot", sft["tool_cot"]), ("SFT cot", sft["cot"]), *refs.items()]:
        skills[name] = per_skill(r)["acc"].reindex(FALLBACK_SKILLS)
    base = skills["MamayLM tool_cot greedy (before SFT)"]
    skills["Δ SFT tool_cot vs MamayLM tool_cot"] = skills["SFT tool_cot"] - base
    skills["Δ SFT tool_cot vs MamayLM SC n=8"] = skills["SFT tool_cot"] - skills["MamayLM cot SC n=8"]
    shown = skills.apply(lambda c: c if c.name == "n" else c.map(lambda v: f"{100 * v:+.1f}" if c.name.startswith("Δ")
                                                                 else pct(v)))

    md = [f"# SFT {args.run}: validation (400 rows, statement normalization)", "",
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
