"""Step 2 report from the prompting runs (CPU only): tables, error analysis, per-skill figure, error examples.

    python scripts/prompting_report.py [--results-dir results] [--images-dir images]

Reads the 02_prompting lines of results/results.jsonl and the per-row tables results/raw/val_<model>_<strategy>.csv.
Writes results/prompting_table.md (with a paired Gemma vs MamayLM comparison on the shared strategies),
results/error_examples.md and images/per_skill.png.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))

from error_analysis import (ARITHMETIC_SKILLS, add_categories, compare_runs, load_val_outputs,  # noqa: E402
                            matched_typical_error, per_skill, top_misconceptions)

NOTEBOOK = "02_prompting"
MODEL_NAMES = {"google/gemma-3-4b-it": "Gemma", "INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0": "MamayLM"}
BASE_ORDER = ["direct", "cot", "fewshot", "tool", "tool_cot"]
NORMS = ["off", "statement"]
SELECT = "statement"  # default post-processing: the best configuration is chosen with it
CATEGORIES = ["no_answer", "format", "typical_error", "other"]
# chart colors: categorical slots 1-2 of the dataviz reference palette (validated pair), text and chrome inks
CHART = {"cot": "#257de0", "best": "#f47230", "ink": "#191919", "ink2": "#666666", "grid": "#e7e7e7"}


def model_name(model_id: str) -> str:
    return MODEL_NAMES.get(model_id, model_id.split("/")[-1])


def load_lines(results_dir: Path, trials: bool = False) -> pd.DataFrame:
    """02_prompting lines of results.jsonl; for a repeated (model, strategy, normalization) the latest line wins.
    trials=True keeps the max_num_seqs trial runs (strategy cot_seqs<n>)."""
    rows = [json.loads(line) for line in (results_dir / "results.jsonl").read_text().splitlines() if line.strip()]
    df = pd.DataFrame([r for r in rows if r.get("notebook") == NOTEBOOK])
    if df.empty:
        raise SystemExit(f"no {NOTEBOOK} lines in {results_dir / 'results.jsonl'}")
    df["name"] = df["model"].map(model_name)
    if not trials:
        df = df[~df["strategy"].str.contains("_seqs")]  # a max_num_seqs trial that was reverted (seqs_check)
    return df.drop_duplicates(["model", "strategy", "normalization"], keep="last")


def baseline_per_skill(results_dir: Path, df: pd.DataFrame) -> dict[str, tuple[str, pd.Series]]:
    """model -> (label, per-skill val accuracy of its baseline): the 01 run, or, for a model without one (Gemma),
    the 02 `cot` strategy, which uses the same prompt and greedy decoding."""
    rows = [json.loads(line) for line in (results_dir / "results.jsonl").read_text().splitlines() if line.strip()]
    out = {r["model"]: ("01 baseline", pd.Series(r["per_skill"])) for r in rows if r.get("notebook") == "01_baseline"}
    cot = df[(df["strategy"] == "cot") & (df["normalization"] == "off")]
    for r in cot.to_dict("records"):
        out.setdefault(r["model"], ("baseline (02 cot)", pd.Series(r["per_skill"])))
    return out


def seqs_notes(df: pd.DataFrame) -> list[str]:
    """One line per model: the max_num_seqs check result."""
    out = []
    for model, runs in df.groupby("model"):
        check = next((c for c in runs.get("seqs_check", pd.Series(dtype=object)) if isinstance(c, dict)), None)
        if check:
            verdict = "kept" if check["kept"] else f"reverted to {check['ref_max_num_seqs']}"
            out.append(f"- {model_name(model)}: max_num_seqs {check['tried']} on `cot`: val {pct(check['acc'])}% in "
                       f"{check['gen_s']} s vs the 01 baseline {pct(check['ref_acc'])}% in {check['ref_gen_s']} s "
                       f"(max_num_seqs {check['ref_max_num_seqs']}) -> {verdict}.")
        else:
            out.append(f"- {model_name(model)}: max_num_seqs {int(runs['max_num_seqs'].iloc[-1])}, no check.")
    return out


def strategy_order(strategies) -> list[str]:
    sc = sorted((s for s in strategies if s.startswith("sc")), key=lambda s: int(s[2:].split("_")[0]))
    return [s for s in BASE_ORDER if s in set(strategies)] + sc


def md_table(df: pd.DataFrame, index: bool = True) -> str:
    """A pandas table as markdown (no tabulate dependency)."""
    df = df.reset_index() if index else df
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(map(str, row)) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def pct(x) -> str:
    return "" if pd.isna(x) else f"{100 * x:.1f}"


def accuracy_table(df: pd.DataFrame) -> str:
    """strategy x (model, normalization) val accuracy, %."""
    acc = df.pivot_table(index="strategy", columns=["name", "normalization"], values="val_acc")
    acc = acc.reindex(strategy_order(acc.index)).reindex(columns=NORMS, level=1)
    header = "| strategy | " + " | ".join(f"{m} {'' if n == 'off' else '+' + n}".strip() for m, n in acc.columns) + " |"
    lines = [header, "|" + "---|" * (len(acc.columns) + 1)]
    best = {m: acc[m].max().max() for m in acc.columns.get_level_values(0).unique()}
    for strategy, row in acc.iterrows():
        cells = [f"**{pct(v)}**" if v == best[m] else pct(v) for (m, _), v in row.items()]
        lines.append(f"| {strategy} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def rates_table(df: pd.DataFrame) -> str:
    """Per (model, strategy), normalization off: parse failures, code/fallback rates, format errors, time."""
    off = df[df["normalization"] == "off"].set_index(["name", "strategy"])
    fixed = df.pivot_table(index=["name", "strategy"], columns="normalization", values="format_fixed")
    lines = ["| model | strategy | unparsed | no 'Відповідь' line | code answers | fallback | format errors "
             "| fixed by statement rule | generation, min |", "|" + "---|" * 9]
    for name in off.index.get_level_values(0).unique():
        for strategy in strategy_order(off.loc[name].index):
            r = off.loc[(name, strategy)]
            fx = fixed.loc[(name, strategy)] if (name, strategy) in fixed.index else {}
            fx_text = str(int(fx[SELECT])) if SELECT in fx and pd.notna(fx[SELECT]) else "–"
            lines.append(f"| {name} | {strategy} | {pct(r['unparsed_rate'])} | {pct(r['no_answer_rate'])} | "
                         f"{pct(r.get('code_rate'))} | {pct(r.get('fallback_rate'))} | {int(r['format_errors'])} | "
                         f"{fx_text} | {r['gen_s'] / 60:.1f} |")
    return "\n".join(lines)


def raw_path(results_dir: Path, model: str, strategy: str) -> Path:
    return results_dir / "raw" / f"val_{model.split('/')[-1]}_{strategy}.csv"


def per_skill_figure(cot: pd.DataFrame, best: pd.DataFrame, title: str, path: Path) -> None:
    """Dot plot: per-skill val accuracy of CoT and the best configuration, sorted by the best's accuracy."""
    table = pd.DataFrame({"cot": per_skill(cot)["acc"], "best": per_skill(best)["acc"],
                          "n": per_skill(best)["n"]}).sort_values(["best", "cot"])
    fig, ax = plt.subplots(figsize=(6.4, 7.2), dpi=110)
    y = range(len(table))
    for yi, (_, r) in zip(y, table.iterrows()):
        ax.plot([r["cot"], r["best"]], [yi, yi], color=CHART["grid"], lw=2, zorder=1)
    ax.scatter(table["cot"], y, s=36, color=CHART["cot"], marker="o", label="CoT (b)", zorder=2,
               edgecolors="white", linewidths=1)
    ax.scatter(table["best"], y, s=44, color=CHART["best"], marker="D", label=title.split(" · ")[0], zorder=3,
               edgecolors="white", linewidths=1)
    ax.set_yticks(list(y), [f"{s} ({n})" for s, n in zip(table.index, table["n"])], fontsize=8, color=CHART["ink"])
    ax.set_xlim(-0.02, 1.02)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.tick_params(axis="x", labelsize=8, colors=CHART["ink2"])
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=CHART["grid"], lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#c2c2c2")
    ax.set_title(f"Validation accuracy per skill: CoT vs {title}", fontsize=10, color=CHART["ink"], loc="left", pad=22)
    ax.text(0, -0.07, "Skill (val rows). About 14 rows per skill: differences under ~15 points are noise.",
            transform=ax.transAxes, fontsize=7.5, color=CHART["ink2"])
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=8, frameon=False, labelcolor=CHART["ink2"], borderaxespad=0.2)  # above the plot: never covers a point
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def model_comparison(results_dir: Path, sel: pd.DataFrame, norm: str = SELECT) -> str:
    """Paired comparison of two models on every greedy strategy both ran (same val rows): McNemar per strategy."""
    models = sorted(sel["model"].unique(), key=model_name)
    if len(models) != 2:
        return ""
    a, b = models
    shared = [s for s in BASE_ORDER if all(raw_path(results_dir, m, s).exists() for m in models)
              and set(models) <= set(sel.loc[sel["strategy"] == s, "model"])]
    na, nb = model_name(a), model_name(b)
    lines = [f"| strategy | {na} | {nb} | only {na} right | only {nb} right | McNemar p |", "|" + "---|" * 6]
    for strategy in shared:
        cmp = compare_runs(load_val_outputs(raw_path(results_dir, a, strategy), norm),
                           load_val_outputs(raw_path(results_dir, b, strategy), norm))
        lines.append(f"| {strategy} | {pct(cmp['acc_a'])} | {pct(cmp['acc_b'])} | {cmp['only_a']} | "
                     f"{cmp['only_b']} | {cmp['mcnemar_p']} |")
    return "\n".join(lines)


def error_examples(res: pd.DataFrame, label: str, k: int = 5) -> str:
    """Up to k wrong rows, one per kind: typical error, arithmetic 'other', word-problem 'other', format, no answer."""
    wrong = add_categories(res)
    wrong = wrong[wrong["category"] != "correct"].sort_values("id")
    arith = wrong["skill"].isin(ARITHMETIC_SKILLS)
    picks = [wrong[wrong["category"] == "typical_error"], wrong[(wrong["category"] == "other") & arith],
             wrong[(wrong["category"] == "other") & ~arith], wrong[wrong["category"] == "format"],
             wrong[wrong["category"] == "no_answer"]]
    rows = [p.iloc[0] for p in picks if len(p)][:k]
    out = [f"# Error examples ({label})", "",
           "Wrong validation answers, one per kind of error (first by id). Model outputs are truncated.", ""]
    for i, r in enumerate(rows, 1):
        m = matched_typical_error(r["pred"], r["typical_errors"])
        out += [f"## {i}. {r['skill']} · {r['category']}", "",
                f"**Problem:** {r['statement']}", "",
                f"**Gold:** `{r['answer']}` · **model:** `{r['pred']}`"
                + (f" · **matches typical error** `{m['id']}`: {m.get('explanation', '')}" if m else ""), "",
                "````text", str(r["raw"])[-900:].strip(), "````", ""]  # 4 backticks: outputs contain ```
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--images-dir", type=Path, default=ROOT / "images")
    args = parser.parse_args()
    df = load_lines(args.results_dir)
    sel = df[df["normalization"] == SELECT]

    md = ["# Prompting strategies (02_prompting)", "",
          "Validation accuracy (%, 400 rows of the fixed split). `+statement`: with answer-form normalization by the "
          "statement's notation (rule fitted on the train part; normalization, not solving), the default "
          "post-processing. Best per model in bold. A per-skill normalization rule was also tried (on the 01 "
          "baseline): it changed no answer, so it is not used.", "",
          accuracy_table(df), "", "## Answers, fallbacks and time (normalization off)", "", rates_table(df), "",
          "Batch size (vLLM `max_num_seqs`):", "", *seqs_notes(load_lines(args.results_dir, trials=True)), ""]

    comparison = model_comparison(args.results_dir, sel)
    if comparison:
        md += ["## Gemma vs MamayLM, same strategy (paired, statement normalization)", "",
               "Both models on the same 400 val rows with the same prompts and greedy decoding (max_num_seqs 32). "
               "McNemar test on the rows where exactly one model is right.", "", comparison, ""]

    overall = sel.loc[sel["val_acc"].idxmax()]
    md += [f"**Best configuration:** {overall['name']} · `{overall['strategy']}` + statement normalization · "
           f"val accuracy {pct(overall['val_acc'])}%.", "",
           "## Error analysis (best vs CoT, per model, with statement normalization)", ""]
    base_skills = baseline_per_skill(args.results_dir, df)
    for model, runs in sel.groupby("model"):
        name = model_name(model)
        best_strategy = runs.loc[runs["val_acc"].idxmax(), "strategy"]
        cot = load_val_outputs(raw_path(args.results_dir, model, "cot"), SELECT)
        best = load_val_outputs(raw_path(args.results_dir, model, best_strategy), SELECT)
        cats = pd.DataFrame({s: add_categories(r)["category"].value_counts() for s, r in
                             [("cot", cot), (best_strategy, best)]}).reindex(CATEGORIES).fillna(0).astype(int)
        cmp = compare_runs(cot, best)
        md += [f"### {name}: `{best_strategy}` vs `cot`", "",
               f"McNemar (paired, n={cmp['n']}): only CoT right {cmp['only_a']}, only `{best_strategy}` right "
               f"{cmp['only_b']}, p = {cmp['mcnemar_p']}.", "",
               "Wrong answers by reason:", "", md_table(cats.T.rename_axis("strategy")), ""]
        top = top_misconceptions(best, k=5)
        if len(top):
            md += ["Most frequent typical errors matched (best):", "",
                   md_table(top.assign(explanation=top["explanation"].str[:110])), ""]
        if model in base_skills:
            label, base = base_skills[model]
            worst = base.nsmallest(5, keep="all").index
            table = pd.DataFrame({label: base[worst]})
            for strategy in strategy_order(runs["strategy"]):
                r = load_val_outputs(raw_path(args.results_dir, model, strategy), SELECT)
                table[strategy] = per_skill(r)["acc"].reindex(worst)
            table.insert(0, "n", per_skill(cot)["n"].reindex(worst))
            md += [f"The 5 worst skills of the {label}, accuracy % by strategy (4–16 rows each: noisy, for error "
                   "analysis only):", "",
                   md_table(table.apply(lambda c: c if c.name == "n" else c.map(pct)).rename_axis("skill")), ""]
        arith_rows = []
        for strategy in ("cot", "tool", "tool_cot"):
            path = raw_path(args.results_dir, model, strategy)
            if path.exists():
                r = load_val_outputs(path, SELECT)
                a = r[r["skill"].isin(ARITHMETIC_SKILLS)]
                arith_rows.append({"strategy": strategy, "arithmetic skills acc": pct(a["correct"].mean()),
                                   "n": len(a), "other skills acc": pct(r[~r.index.isin(a.index)]["correct"].mean())})
        md += ["Arithmetic skills (" + ", ".join(ARITHMETIC_SKILLS) + "), pooled:", "",
               md_table(pd.DataFrame(arith_rows), index=False), ""]

    best_model = overall["model"]
    cot = load_val_outputs(raw_path(args.results_dir, best_model, "cot"), SELECT)
    best = load_val_outputs(raw_path(args.results_dir, best_model, overall["strategy"]), SELECT)
    per_skill_figure(cot, best, f"{overall['strategy']} · {overall['name']}", args.images_dir / "per_skill.png")
    md += ["![Per-skill accuracy, CoT vs best](../images/per_skill.png)", ""]
    (args.results_dir / "prompting_table.md").write_text("\n".join(md))

    greedy = sel[(sel["model"] == best_model) & ~sel["strategy"].str.startswith("sc")]
    example_strategy = greedy.loc[greedy["val_acc"].idxmax(), "strategy"]  # SC rows keep only one sample's text
    examples = load_val_outputs(raw_path(args.results_dir, best_model, example_strategy), SELECT)
    (args.results_dir / "error_examples.md").write_text(
        error_examples(examples, f"{overall['name']} · {example_strategy}, the best greedy configuration"))
    print("wrote", args.results_dir / "prompting_table.md", args.results_dir / "error_examples.md",
          args.images_dir / "per_skill.png")


if __name__ == "__main__":
    main()
