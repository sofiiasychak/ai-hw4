"""SFT B data (ablation): SFT A's training file without the steps-only fallback examples.

    python scripts/make_sft_ablation.py [--commit e082412]

SFT A (kernel hw4-04-sft-mamay) trained on train_data/teacher_sft.jsonl as committed in `--commit` (2003 examples:
1449 teacher-verified + 554 `*_nosteps`). SFT B keeps exactly the verified rows of that file, so the two runs differ
only by the fallback examples. Writes train_data/teacher_sft_B.jsonl (shipped in the hw4-src dataset).
"""
import argparse
import io
import subprocess
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SFT_A_COMMIT = "e082412"  # "Teacher data (Qwen3-4B on Colab): 2003 SFT examples ..." = the file SFT A trained on


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--commit", default=SFT_A_COMMIT)
    parser.add_argument("--out", type=Path, default=ROOT / "train_data" / "teacher_sft_B.jsonl")
    args = parser.parse_args()
    text = subprocess.run(["git", "show", f"{args.commit}:train_data/teacher_sft.jsonl"], cwd=ROOT, check=True,
                          capture_output=True, text=True).stdout
    sft_a = pd.read_json(io.StringIO(text), lines=True, dtype={"id": str, "answer": str})
    sft_b = sft_a[~sft_a["source"].str.endswith("_nosteps")]
    assert len(sft_a) == 2003 or args.commit != SFT_A_COMMIT, "not SFT A's training file"
    sft_b.to_json(args.out, orient="records", lines=True, force_ascii=False)
    print(f"SFT A: {len(sft_a)} examples, {sft_a['id'].nunique()} problems -> SFT B: {len(sft_b)} examples, "
          f"{sft_b['id'].nunique()} problems | sources {sft_b['source'].value_counts().to_dict()} | wrote {args.out}")


if __name__ == "__main__":
    main()
