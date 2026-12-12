# CLAUDE.md — UCU AI 2026 · Homework 4

Make a 4B LLM solve Ukrainian grade-5 math problems. Kaggle competition
`ukrainian-school-math-slm-hw4-ucu-ai-2026`. The report is `report.md`, published as a site by the course template.

## Protected template files

Never modify `index.html`, `assets/`, `.github/`, `.nojekyll` or `README.md`: changing them annuls the grade.
Only `report.md`, `images/` and new folders may change (plus the root files `CLAUDE.md` and `.gitignore`).

## Task rules

- Answers to test problems come only from `google/gemma-3-4b-it` or `INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0`,
  base or fine-tuned by us.
- Qwen3 may ONLY be a teacher that generates training data. It never answers test problems.
- The model must solve the problem. Executing model-written Python/expressions is allowed. Hand-written solvers,
  regexes or templates that compute answers without the model are forbidden. (`answer_utils.py` only extracts and
  formats the answer the model wrote.)
- No proprietary LLMs for data or labels. This includes Claude: never write training examples, solutions, few-shot
  demonstrations or labels yourself. Data comes from `train.csv` (non-val rows) or from Qwen3 / the allowed models
  running on Kaggle (or, for the Step 3 teacher data, on Google Colab).
- No external copies of the Kmit Math 5 dataset or its generators.
- No use of test answers in any form.

## Data

- `train.csv`, 1526 rows: `id, skill, skill_title, statement, answer, steps, hints, typical_errors`
  (`typical_errors` is a JSON list of `{id, value, explanation}`).
- `test.csv`, 3561 rows: `id, skill, skill_title, statement`. 29 skills, the same set in train and test.
- Statements use comma decimals (`17,7`) and `×` for multiplication.
- Local copy in `data/` (gitignored): `python src/kaggle_utils.py download-data`.
  Read CSVs with `dtype={"id": str}`.

## Answers and submissions

- Canonical answer: integer `1220`; decimal with a dot and no trailing zeros `17.7`; fraction `a/b` in lowest terms `9/10`.
- Always normalize with `src/answer_utils.py` (`extract_answer`, `normalize`, `is_correct`, `parse_list`). Never
  re-implement it in a notebook. To change it, edit `src/`, add a test, run pytest and version the dataset.
- Submission: `id,answer` with all 3561 rows in `sample_submission.csv` order. Keep submitted files in
  `results/submissions/`.
- Kaggle allows 5 submissions per day.
- Answer-form normalization (`src/answer_format.py`) may rewrite the model's value in its skill's form (terminating
  fraction -> decimal in decimal skills, decimal -> fraction in fraction skills). Rules are fitted on non-val train
  answers only. Report it as normalization, not solving, with val accuracy with and without it.

## Validation

- The fixed split `results/val_ids.json` (400 train rows, stratified by skill, seed 42, made by
  `scripts/make_val_split.py`; never regenerate it) is used for EVERY comparison.
- Val rows are never used for few-shot examples, teacher data, synthetic-data seeds or training. Only the other
  1126 train rows may be used for those.
- Per-skill val accuracy is noisy (4–16 rows per skill, ~14 on average): compare methods on overall accuracy and
  use per-skill numbers only for error analysis.
- Gemma has no 01 baseline run (slow Kaggle T4 queue, decided 2026-12-10): its baseline is the `cot` strategy of
  `hw4-02-prompting-gemma`, the same prompt (`cot_uk_v1`) and greedy decoding as 01, with max_num_seqs 32 (no
  64-vs-32 check, since there is no Gemma 01 reference).

## Scope decisions (user, 2026-12-11)

- The synthetic-problem step (old Step 4: new problems generated from train seeds) is dropped for time. The bonus
  part of the homework is the distillation from Qwen3-4B: teacher solutions (Colab, Step 3) -> SFT of MamayLM (04).
- SFT data (`teacher.select_sft`): verified teacher solutions; problems with none get up to 2 solutions that fail only
  the `steps` check (`*_nosteps`): the train `steps` of column-arithmetic skills are digits a program never prints.
  Every kept program computes its answer from the statement's numbers (`from_statement` check).
- The safety submission is `05_final_inference` (MamayLM, cot, SC n=8 on all test rows). Ask the user before
  submitting any file.

## Compute

- All GPU work runs on Kaggle. Never run models or anything heavy locally. Exception (user decision, 2026-12-10):
  the Step 3 teacher data (Qwen3-4B, float16, one T4) is generated on Google Colab with
  `colab/03_teacher_colab.ipynb`, in parallel with Kaggle runs. It never touches the Kaggle queue.
- Kaggle T4 x2: 16 GB each, no bfloat16, so use float16. Gemma 3 can overflow in fp16: always smoke-test that
  outputs are not empty or garbled, and fall back to float32 with tensor parallel 2.
- Budget: 30 GPU hours per week, 12 hours per session.
- Inference: vLLM with batched prompts. One model per kernel run.
- One GPU run at a time: push the next kernel only after the previous run has finished and been collected.

## Repo layout

```
src/answer_utils.py                    answer extraction, normalization, scoring, majority vote (tested)
src/answer_format.py                   answer-form normalization rules fitted on train (by skill or statement form)
src/hw4_data.py                        data loading, the fixed val split, submission files
src/llm_runtime.py                     vLLM setup for Gemma 3 on T4 x2 (float32 + FlexAttention, memory limits)
src/prompting.py                       prompts of every strategy, few-shot examples rendered from train `steps`
src/predict.py                         outputs -> answers (text or executed code with fallback), SC votes over
                                       statement-form-normalized answers (sc_answers)
src/tool_exec.py                       sandboxed execution of model-written Python
src/error_analysis.py                  metrics, error categories, misconceptions, McNemar
src/kaggle_utils.py                    local Kaggle CLI helpers (push, status, wait, collect, ingest, dataset, data)
src/teacher.py                         teacher prompts (= student tool_cot prompt), verification, SFT selection, stats
src/sft.py                             SFT examples from verified teacher solutions, hold-out split, coverage, model card
src/evaluate.py                        greedy val/test evaluation script (own process, e.g. after training)
src/hw4_data.py check_submission        rows, unique ids, sample order, canonical answers (before any submission file)
tests/                                 pytest for src/
notebooks/NN_name.ipynb                one Kaggle notebook per step
notebooks/05_final_inference.ipynb     final test run: SC on all test rows, checkpoints, MODEL/ADAPTER/PROMPT/N params
kaggle/<kernel>/kernel-metadata.json   one folder per Kaggle kernel; code_file = ../../notebooks/NN_name.ipynb
kaggle/<kernel>/params.json            values injected after the notebook's "parameters" cell (e.g. MODEL_ID)
kaggle/hw4-src/dataset-metadata.json   the private dataset <kaggle-username>/hw4-src
scripts/                               local scripts (make_val_split, analyze_run, dry_run_notebook, prompting_report,
                                       make_colab_bundle, dry_run_colab, teacher_report, tool_error_analysis,
                                       dry_run_sft)
colab/03_teacher_colab.ipynb           Step 3 teacher generation on Colab; colab/bundle.zip is gitignored (train data)
results/results.jsonl                  experiment log, one JSON line per evaluation
results/val_ids.json                   fixed validation split
results/raw/                           raw val/test outputs per run (CSV; files > 5 MB are gitignored)
results/submissions/                   submission CSVs
train_data/                            generated training data shipped in the dataset (create when needed)
data/, outputs/                        gitignored: competition data, downloaded kernel outputs
```

## Kaggle workflow

- Shared code reaches Kaggle only through the private dataset `hw4-src`: a flat copy of `src/*.py`,
  `results/val_ids.json` and the files in `train_data/`. Every notebook attaches it in `kernel-metadata.json` and
  imports from it with `sys.path.append` (the `find_input_dir` cell of `01_baseline`). No copy-pasted utils, no
  `%%writefile`.
- Each dataset version replaces the whole file set. `kaggle_utils.dataset_files()` defines it; keep it complete.
- One notebook can back several kernels (one model per kernel): the notebook has a cell tagged `parameters`, and
  `push` injects `KERNEL` plus `kaggle/<kernel>/params.json` right after it. Kernels: `hw4-NN-step-model`
  (e.g. `hw4-01-baseline-gemma`, `hw4-01-baseline-mamay`).
- New kernel: copy a `kaggle/<kernel>/` folder and change `id`, `title` (it must slugify to the id), `code_file` and
  `params.json`. Keep the competition and dataset sources, `enable_gpu`, `enable_internet`, `is_private` and
  `machine_shape: NvidiaTeslaT4` (GPU T4 x2; `push` also passes `--accelerator NvidiaTeslaT4`).
  `tests/test_kaggle_utils.py` checks every kernel folder.
- Kaggle secrets (e.g. `HF_TOKEN`) do NOT reach CLI-pushed runs: `UserSecretsClient` fails with "Connection error
  trying to communicate with service" even when the secret is attached. So `google/gemma-3-4b-it` (gated on Hugging
  Face) comes from its Kaggle Models copy: Gemma kernels list `google/gemma-3/transformers/gemma-3-4b-it/1` in
  `model_sources` (the user accepted the Gemma license on kaggle.com/models/google/gemma-3), and
  `llm_runtime.find_local_model` loads the mounted folder. MamayLM is not gated and downloads from Hugging Face.
- Hugging Face publishing (Step 5) runs from the user's machine, not from Kaggle: the training kernel saves the LoRA
  adapter + model card to its output, we download it with `kaggle kernels output`, and upload it with `hf upload`
  after the user has run `hf auth login` locally. Never put an HF token into a notebook, dataset or the repo.
- SFT A is public on Hugging Face (uploaded by the user, 2026-12-12):
  https://huggingface.co/ssychak/mamaylm-4b-ukr-math5-lora. SFT B is not published unless it beats SFT A.

```bash
python -m pytest -q                                   # before every dataset version and commit
python scripts/dry_run_notebook.py notebooks/NN.ipynb  # fake-model run of every cell before a push
python src/kaggle_utils.py dataset-version -m "..."   # only after src/, val_ids.json or train_data/ changed
python src/kaggle_utils.py push hw4-01-baseline-mamay      # render + push + run on GPU T4 x2
python src/kaggle_utils.py wait hw4-01-baseline-mamay
python src/kaggle_utils.py collect hw4-01-baseline-mamay   # outputs/<kernel>/ -> results/raw, submissions, log
python src/kaggle_utils.py ingest results-run/             # outputs downloaded by hand: same filing, folder deleted
```

## Logging

- Every evaluation appends one JSON line to `results/results.jsonl` with `time, notebook, model, prompt/strategy,
  decoding params, val_acc, n_val, per_skill, typical_error_share, notes`.
- Save raw validation outputs as CSV (`val_<tag>.csv`, filed into `results/raw/` by `collect`).
- Report tables come from `results.jsonl`.

## Code quality (graded)

- Structured code: functions, with shared code in `src/`; no copy-paste between notebooks.
- No long unfiltered printouts in notebooks: print at most a few truncated examples.
- No runtime errors left in committed notebooks.

## Commits

- Small commits with descriptive messages.
- Commit as the user only (their git `user.name` / `user.email`). Never add Claude as an author or co-author: no
  `Co-Authored-By: Claude` trailer and no "Generated with Claude Code" line in commits or PRs.

## Deadlines (Kyiv time)

- Kaggle final submission selection: 2026-12-12 23:59.
- Repo and report: 2026-12-13 23:59. Any push after that makes the whole homework late, so never push after it.
