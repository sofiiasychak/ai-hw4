"""Greedy validation (and test) evaluation of a model with the shared vLLM runtime, as a script in its own process.

    python evaluate.py --model-path /kaggle/tmp/merged --model-id INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0 \
        --run sft_A_teacher --strategies tool_cot,cot --test-strategy tool_cot --submission submission_sft_A.csv \
        --data-dir ... --src-dir ... --out-dir /kaggle/working

A fresh process gets the GPUs after training in the same kernel. Writes val_<model>__<run>_<strategy>.csv, one
results.jsonl line per (strategy, normalization off / statement), and for --test-strategy test_raw_<run>.csv and the
submission (statement normalization on). Every strategy is zero-shot (no few-shot examples).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

from answer_format import apply_form_rules, evaluate_form_rules, form_rules, statement_form
from answer_utils import is_correct
from error_analysis import add_categories, per_skill, summarize
from hw4_data import check_submission, load_data, make_submission, split_val
from llm_runtime import ENGINE_ARGS, attention_for, chat, kv_cache_tokens, load_llm, looks_garbled
from predict import predict, source_rates
from prompting import STRATEGIES, build_messages

NORM = "statement"  # the default post-processing: answer form by the statement's notation, fitted on the train part


def conversations(df: pd.DataFrame, strategy: str) -> list:
    cfg = STRATEGIES[strategy]
    assert not cfg["shots"], "evaluate.py runs zero-shot strategies only"
    return [build_messages(q, cfg["prompt"], form=f) for q, f in zip(df["statement"], df["statement_form"])]


def score(df: pd.DataFrame, pred: pd.DataFrame, raw: list, rules: dict) -> pd.DataFrame:
    """Per-row table: prediction, correctness, and the statement-normalized prediction."""
    out = df[["id", "skill", "statement_form", "statement", "answer", "typical_errors"]].reset_index(drop=True)
    out = pd.concat([out, pred.reset_index(drop=True)], axis=1).assign(raw=raw)
    out["correct"] = [is_correct(p, g) for p, g in zip(out["pred"], out["answer"])]
    out[f"pred_{NORM}"] = pd.Series(apply_form_rules(out["pred"], out["statement_form"], rules), dtype=object)
    out[f"correct_{NORM}"] = [is_correct(p, g) for p, g in zip(out[f"pred_{NORM}"], out["answer"])]
    return out


def records(res: pd.DataFrame, rules: dict, base: dict) -> list[dict]:
    """results.jsonl lines for normalization off and statement."""
    out = []
    for norm in ("off", NORM):
        v = res if norm == "off" else res.assign(pred=res[f"pred_{NORM}"], correct=res[f"correct_{NORM}"])
        fix = evaluate_form_rules(res, rules, key="statement_form") if norm != "off" else {}
        out.append({**base, "normalization": norm, **summarize(v),
                    "format_errors": int((add_categories(v)["category"] == "format").sum()),
                    "format_fixed": fix.get("format_errors_fixed"), "correct_broken": fix.get("correct_broken"),
                    "per_skill": per_skill(v)["acc"].round(3).to_dict()})
    return out


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model-path", required=True, help="merged weights folder (or a model id)")
    p.add_argument("--model-id", required=True, help="base model id, for the logs")
    p.add_argument("--run", required=True, help="run name, e.g. sft_A_teacher")
    p.add_argument("--strategies", default="tool_cot,cot")
    p.add_argument("--test-strategy", default=None)
    p.add_argument("--submission", default=None, help="submission file name, e.g. submission_sft_A.csv")
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--src-dir", type=Path, required=True, help="folder with val_ids.json")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--n-gpus", type=int, default=2)
    p.add_argument("--max-num-seqs", type=int, default=ENGINE_ARGS["max_num_seqs"])
    p.add_argument("--gpu-memory-utilization", type=float, default=ENGINE_ARGS["gpu_memory_utilization"])
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--notebook", default="04_sft")
    p.add_argument("--kernel", default="local")
    p.add_argument("--notes", default="")
    p.add_argument("--extra", type=Path, default=None, help="JSON file whose fields are added to every results line")
    return p.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    from vllm import SamplingParams
    import vllm

    t_start = time.time()
    train, test, sample_sub = load_data(args.data_dir)
    tr_df, val_df = split_val(train, args.src_dir / "val_ids.json")
    for df in (tr_df, val_df, test):
        df["statement_form"] = df["statement"].map(statement_form)
    rules = form_rules(tr_df, ignore_integers=True, key="statement_form")
    extra = json.loads(args.extra.read_text()) if args.extra else {}
    tag = f"{args.model_id.split('/')[-1]}__{args.run}"

    # NCCL instead of vLLM's custom all-reduce: in the 04 kernel the custom kernel failed while capturing CUDA graphs
    # ("custom_all_reduce.cuh:166 'invalid argument'") and the engine did not start
    engine = {**ENGINE_ARGS, "max_num_seqs": args.max_num_seqs, "gpu_memory_utilization": args.gpu_memory_utilization,
              "disable_custom_all_reduce": True}
    t0 = time.time()
    llm = load_llm(args.model_path, "float32", args.n_gpus, args.seed, max_num_seqs=args.max_num_seqs,
                   gpu_memory_utilization=args.gpu_memory_utilization, disable_custom_all_reduce=True)
    load_s = time.time() - t0
    params = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
    strategies = [s for s in args.strategies.split(",") if s]
    smoke, _ = chat(llm, conversations(val_df.head(4), strategies[0]), params)
    if sum(looks_garbled(s[0]) for s in smoke):
        raise RuntimeError("smoke test: empty or garbled outputs")
    print(f"[evaluate] model loaded in {load_s:.0f} s | KV cache tokens: {kv_cache_tokens(llm)} | smoke test ok",
          flush=True)

    for strategy in strategies:
        texts, gen_s = chat(llm, conversations(val_df, strategy), params)
        raw = [t[0] for t in texts]
        t0 = time.time()
        pred = predict(raw, STRATEGIES[strategy]["tool"])
        exec_s = time.time() - t0
        res = score(val_df, pred, raw, rules)
        res.to_csv(args.out_dir / f"val_{tag}_{strategy}.csv", index=False)
        base = {"time": time.strftime("%Y-%m-%d %H:%M"), "notebook": args.notebook, "kernel": args.kernel,
                "run": args.run, "model": args.model_id, "model_path": str(args.model_path), "strategy": strategy,
                "prompt": STRATEGIES[strategy]["prompt"], "dtype": "float32", "tensor_parallel": args.n_gpus,
                "attention": attention_for("float32"), "engine": engine, "max_num_seqs": args.max_num_seqs,
                "decoding": {"temperature": 0.0, "max_tokens": args.max_tokens, "n": 1}, **source_rates(pred),
                "gen_s": round(gen_s), "exec_s": round(exec_s, 1), "vllm": vllm.__version__, "notes": args.notes,
                **extra}
        with open(args.out_dir / "results.jsonl", "a") as f:
            for record in records(res, rules, base):
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"[evaluate] {args.run} {strategy:9s} val {res['correct'].mean():.4f} | +{NORM} "
              f"{res[f'correct_{NORM}'].mean():.4f} | {source_rates(pred)} | {gen_s / 60:.1f} min", flush=True)

    if args.test_strategy:
        texts, gen_s = chat(llm, conversations(test, args.test_strategy), params)
        raw = [t[0] for t in texts]
        pred = predict(raw, STRATEGIES[args.test_strategy]["tool"])
        answers = apply_form_rules(pred["pred"].tolist(), test["statement_form"], rules)
        pd.DataFrame({"id": test["id"], "raw": raw, "pred": pred["pred"], "source": pred["source"]}).to_csv(
            args.out_dir / f"test_raw_{tag}_{args.test_strategy}.csv", index=False)
        sub, n_missing = make_submission(sample_sub, test["id"], answers)
        checks = check_submission(sub, sample_sub)
        sub.to_csv(args.out_dir / (args.submission or f"submission_{tag}.csv"), index=False)
        print(f"[evaluate] submission checks: {checks}", flush=True)
        print(f"[evaluate] test {args.test_strategy}: {gen_s / 60:.1f} min | missing answers -> '0': {n_missing} | "
              f"{source_rates(pred)}", flush=True)
    print(f"[evaluate] done in {(time.time() - t_start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    sys.exit(main())
