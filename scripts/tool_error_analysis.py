"""Why the tool strategies lose to CoT (CPU only): wrong tool / tool_cot answers by cause, per-skill accuracy, examples.

    python scripts/tool_error_analysis.py [--model MamayLM-Gemma-3-4B-IT-v1.0] [--results-dir results]

Reads results/raw/val_<model>_{cot,tool,tool_cot}.csv (statement normalization, the default post-processing) and the
01 baseline line of results/results.jsonl; writes results/tool_error_analysis.md.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))
sys.path.append(str(ROOT / "scripts"))
from error_analysis import (TOOL_ERROR_CATEGORIES, _code, compare_runs, load_val_outputs,  # noqa: E402
                            number_construction_issue, per_skill, tool_error_category)
from prompting_report import md_table, pct  # noqa: E402

TOOLS = ("tool", "tool_cot")
NORM = "statement"


def load(results_dir: Path, model: str, strategy: str) -> pd.DataFrame:
    path = results_dir / "raw" / f"val_{model}_{strategy}.csv"
    res = load_val_outputs(path, NORM)
    if strategy in TOOLS:
        res["category"] = res.apply(tool_error_category, axis=1)
        res["code"] = res["raw"].map(_code)
    return res


def exec_error_kind(error) -> str:
    if not isinstance(error, str) or not error:
        return "ran, no answer printed"
    if error.startswith("timeout"):
        return "timeout"
    if error.startswith("unsafe"):
        return "unsafe code (sandbox)"
    if error in ("no code block", "no answer printed"):
        return error
    return error.split(":")[0]  # exception type: SyntaxError, NameError, TypeError, ...


def baseline_worst(results_dir: Path, model: str, k: int = 5) -> list[str]:
    lines = [json.loads(x) for x in (results_dir / "results.jsonl").read_text().splitlines() if x.strip()]
    base = [r for r in lines if r.get("notebook") == "01_baseline" and r["model"].endswith(model)]
    return list(pd.Series(base[-1]["per_skill"]).nsmallest(k, keep="all").index)


def example(res_cot: pd.DataFrame, res_tool: pd.DataFrame, strategy: str, category: str) -> list[str] | None:
    """One val row that CoT solved and `strategy` got wrong for `category`, as markdown."""
    both = res_tool.merge(res_cot[["id", "pred", "correct"]], on="id", suffixes=("", "_cot"))
    hits = both[(both["category"] == category) & both["correct_cot"]]
    if hits.empty:
        return None
    r = hits.iloc[0]
    issue = number_construction_issue(r["code"], r["statement"]) if category == "number construction" else None
    code = r["code"] if len(r["code"]) <= 700 else r["code"][:700] + "\n# ..."
    return [f"### {r['skill']} · `{strategy}` · {category}" + (f" ({issue})" if issue else ""), "",
            f"**Problem:** {r['statement']}", "",
            f"Gold `{r['answer']}` · CoT `{r['pred_cot']}` (right) · {strategy} `{r['pred']}` "
            f"(answer from: {r['source']}{'; ' + str(r['exec_error']) if r['source'] != 'code' else ''})", "",
            "````python", code, "````", ""]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="MamayLM-Gemma-3-4B-IT-v1.0")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    runs = {s: load(args.results_dir, args.model, s) for s in ("cot", *TOOLS)}
    cot = runs["cot"]

    md = [f"# Tool use vs CoT: error analysis ({args.model}, val, statement normalization)", "",
          "| strategy | val acc % | paired with cot: only cot right | only this right | McNemar p |",
          "|---|---|---|---|---|"]
    for s, r in runs.items():
        if s == "cot":
            md.append(f"| cot | {pct(r['correct'].mean())} | | | |")
        else:
            c = compare_runs(cot, r)
            md.append(f"| {s} | {pct(r['correct'].mean())} | {c['only_a']} | {c['only_b']} | {c['mcnemar_p']} |")

    cats = pd.DataFrame({s: runs[s]["category"].value_counts() for s in TOOLS}).reindex(
        list(TOOL_ERROR_CATEGORIES)).fillna(0).astype(int)
    lost = pd.DataFrame({s: runs[s].merge(cot[["id", "correct"]], on="id", suffixes=("", "_cot"))
                        .query("correct_cot and not correct")["category"].value_counts() for s in TOOLS}).reindex(
        list(TOOL_ERROR_CATEGORIES)).fillna(0).astype(int)
    md += ["", "## Wrong answers by cause", "",
           "Checked in this order: program error/timeout (no answer from the program, fallback line wrong) → answer "
           "form (right value, other form) → rounding (a rounding problem, or rounding code in a problem that "
           "asks for none) → number construction (Decimal from a "
           "float, `17,7` read as two numbers, float arithmetic for decimals) → reasoning/setup (the rest: the "
           "program ran and computed the wrong thing). Heuristic, for error analysis.", "",
           md_table(cats.add_prefix("wrong: ").join(lost.add_prefix("lost vs cot: ")).rename_axis("cause")), ""]
    split = []
    for s in TOOLS:
        r = runs[s]
        asks = r["statement"].str.lower().str.contains("округл")
        calls = r["code"].str.contains(r"\.quantize\(|(?<![\w.])round\s*\(", regex=True)
        wrong_round = r["category"] == "rounding"
        split.append({"strategy": s, "rounding errors in rounding problems": int((wrong_round & asks).sum()),
                      "rounding code where none is asked (wrong)": int((wrong_round & ~asks).sum()),
                      "programs with rounding code, no rounding asked": f"{int((calls & ~asks).sum())} of "
                                                                         f"{int((~asks).sum())}",
                      "of those right": int((calls & ~asks & r["correct"]).sum())})
    md += ["Rounding errors split:", "", md_table(pd.DataFrame(split), index=False), ""]

    errs =pd.DataFrame({s: runs[s].loc[runs[s]["category"] == "program error/timeout", "exec_error"]
                        .map(exec_error_kind).value_counts() for s in TOOLS}).fillna(0).astype(int)
    if len(errs):
        md += ["Program errors by kind:", "", md_table(errs.rename_axis("error")), ""]

    worst = baseline_worst(args.results_dir, args.model)
    table = pd.DataFrame({s: per_skill(r)["acc"] for s, r in runs.items()}).reindex(worst)
    table.insert(0, "n", per_skill(cot)["n"].reindex(worst))
    md += ["## The 5 worst skills of the 01 baseline", "",
           md_table(table.apply(lambda col: col if col.name == "n" else col.map(pct)).rename_axis("skill")), ""]
    all_skills = pd.DataFrame({s: per_skill(r)["acc"] for s, r in runs.items()})
    all_skills["tool_cot - cot"] = all_skills["tool_cot"] - all_skills["cot"]
    drop = all_skills.sort_values("tool_cot - cot").head(5)
    md += ["Skills where tool_cot lost most against cot (≈14 rows each: noisy):", "",
           md_table(drop.apply(lambda col: col.map(pct)).rename_axis("skill")), ""]

    md += ["## Examples (CoT right, tool strategy wrong)", ""]
    shown = 0
    for category in ("number construction", "rounding", "reasoning/setup", "program error/timeout", "answer form"):
        for s in ("tool_cot", "tool"):
            block = example(cot, runs[s], s, category)
            if block and shown < 3:
                md += block
                shown += 1
                break
    out = args.results_dir / "tool_error_analysis.md"
    out.write_text("\n".join(md))
    print(f"wrote {out}")
    print(md_table(cats.add_prefix("wrong: ").join(lost.add_prefix("lost vs cot: ")).rename_axis("cause")))


if __name__ == "__main__":
    main()
