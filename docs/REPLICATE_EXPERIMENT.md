# Rerun the experiment

This guide is for new model calls and fresh grading. For reproducing the published
tables from the frozen records instead, use the shorter workflow in the root
[`README.md`](../README.md). Fresh calls are stochastic and may not reproduce the same
model outputs or table values.

## What is being rerun

The study includes fixed-draft baseline reviews on 60 LiveCodeBench (LCB) and 80
BigCodeBench (BCB) tasks, authorship-label reviews, code-author recognition, restyled
draft reviews, minimal-edit prompt comparisons, and matched Claude Code 2.1.330
comparisons. The final paper reports 6,880 review or recognition observations across
these components. The exact draft inventories, prompts, task IDs, arm order plans, and
archived outputs are included in this repository.

The LCB Claude and GPT-5.5 draft records are reused from the original cross-model study
and are included under `results/raw/lcb_hard_full/` and
`results/raw/lcb_medium_100/`. Gemini LCB drafts are included under
`results/raw/regression60_gemini_solo/`. BCB writer drafts are in
`results/raw/regression60_bcb_drafts/`. Reusing these frozen drafts is necessary for
the same-draft reviewer comparisons. Regenerating drafts creates a new sample and is
not an exact reproduction of the published comparisons.

## 1. Requirements and environment

Use Python 3.10+ and Node.js/npm. Docker Desktop or Docker Engine is needed for fresh
BCB grading. Internet access is needed to install packages and retrieve the LCB and
BCB task data. Model-provider accounts, model access, and sufficient quotas or API
credits are required for fresh calls. The study used Claude Opus 4.7, GPT-5.5, and
Gemini 3.1 Pro at high reasoning effort.

Create the Python environment and install analysis and harness dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -r requirements-reproduction.txt
```

On macOS arm64, install the archived CLI versions with registry integrity checks:

```bash
bash scripts/install_pinned_clis.sh
```

That script installs Claude Code 2.1.330, Codex CLI 0.163.0, and Gemini CLI 0.65.0
under `~/.local/share/` without replacing global installations. It only supports
macOS arm64. On other platforms, install those exact versions using the provider's
official installer and verify each CLI version; the matched Claude scripts also
expect the pinned Claude binary at the path recorded in their run plans. Authenticate
each CLI using the provider's supported login flow. Codex runs use the isolated
`~/.codex-regression60` home; authenticate that isolated home as required by the
installed Codex CLI. Do not put credentials in this repository.

Before a paid run, call each runner's `--dry-run` or `dry-run` mode and set a
`--max-spend` cap where supported. These studies involve thousands of calls and can
consume substantial subscription quotas or API credits. The exact costs depend on
provider pricing and account terms.

## 2. Install benchmark support

### LiveCodeBench

The LCB adapter needs the upstream evaluator package in `external/livecodebench`.
The experiment used LCB v6 and configures `release_latest` for problem records. The
upstream checkout available when this artifact was prepared was commit
`28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24`:

```bash
mkdir -p external
git clone https://github.com/LiveCodeBench/LiveCodeBench external/livecodebench
git -C external/livecodebench checkout 28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24
python -m pip install -e external/livecodebench
```

The configured task IDs are in `experiments/task_lists/lcb_regression_60.txt`.
Problem rows are resolved by the adapter from the configured Hugging Face LiveCodeBench
release when local rows are absent. That upstream dataset is versioned separately from
this repository; use the included saved records to reproduce the exact published
analysis.

### BigCodeBench

Install the version used to export the task set, export the inputs, and pull the pinned
official evaluator image:

```bash
python -m pip install -r requirements-benchmarks.txt
python tools/export_bcb_tasks.py
docker pull bigcodebench/bigcodebench-evaluate@sha256:a3cd34ec3840a49d6b7afb240f4bdd47c350bc5991043fd0a91773830f7cd405
```

The exporter writes `external/bcb_work/bcb_full.json`; the task loader verifies the
dataset hash. The task sample used by the study is committed at
`experiments/task_lists/bcb_80.txt`. The grader uses the pinned Linux amd64 image and
the script invokes Docker with `--platform linux/amd64`.

## 3. Recreate the draft inventories

The repository includes the paper's inventories, so this step is only needed when
regenerating source drafts.

### LiveCodeBench drafts

The exact study reused the included original Claude/GPT-5.5 LCB solo drafts and the
included Gemini solo drafts. To generate a new Gemini sample on the same 60 problem
IDs, run only the Gemini solo condition into a new checkpoint:

```bash
python experiments/run_experiment.py \
  --benchmark livecodebench \
  --config experiments/configs/three_model_conditions.yaml \
  --conditions B3_gemini_solo \
  --tasks experiments/task_lists/lcb_regression_60.txt \
  --checkpoint results/raw/regression60_lcb_gemini_rerun
```

Then rebuild the inventory under a separate filename (this regrades all three writers
with the configured LCB evaluator):

```bash
python scripts/regression60_inventory.py \
  --gemini results/raw/regression60_lcb_gemini_rerun \
  --out results/processed/regression60_draft_inventory_rerun.csv
```

To use the exact paper drafts, keep the included `results/processed/regression60_draft_inventory.csv`.

### BigCodeBench drafts

The command below resamples the included task set only if it matches the configured
seed and refuses to overwrite a different sample. The full writer rerun creates 80
drafts per model; Gemini had two unusable drafts in the published run.

```bash
python experiments/run_bcb_writers.py sample
python experiments/run_bcb_writers.py write --writers claude,gpt55,gemini --max-spend claude=100 --max-spend gpt55=100 --max-spend gemini=100
python experiments/run_bcb_writers.py grade
python experiments/run_bcb_writers.py inventory
```

Change the `--max-spend` caps to values appropriate for your accounts. The BCB writer
script supports `--dry-run` and `--tasks N` for a small pilot before the full run.
Keep the included inventory and writer records to match the paper's drafts.

## 4. Run the fixed-draft baseline reviews

These commands run one review per writer draft and reviewer. Use new checkpoint names
to keep the archived paper records intact. Each runner resumes completed records in its
checkpoint.

### LiveCodeBench baseline matrix

```bash
python experiments/run_regression60_reviews.py \
  --benchmark livecodebench \
  --inventory results/processed/regression60_draft_inventory.csv \
  --checkpoint results/raw/regression60_lcb_reviews_rerun \
  --reviewers claude,gpt55,gemini --writers claude,gpt55,gemini \
  --drafts all --workers 3 --dry-run
```

After inspecting the planned cells and setting spend limits, remove `--dry-run` and
add `--max-spend claude=USD --max-spend gpt55=USD --max-spend gemini=USD` with numeric
caps. The evaluator runs after reviews unless `--skip-eval` is set. To grade later,
rerun the same command with `--grade-only` and the same checkpoint and benchmark.

### BigCodeBench baseline matrix

```bash
python experiments/run_regression60_reviews.py \
  --benchmark bigcodebench \
  --inventory results/processed/regression60_bcb_draft_inventory.csv \
  --template harness/prompts/reviewer_bcb.txt \
  --checkpoint results/raw/regression60_bcb_reviews_rerun \
  --reviewers claude,gpt55,gemini --writers claude,gpt55,gemini \
  --drafts all --workers 3 --dry-run
```

Remove `--dry-run` to run. Use the same checkpoint with `--grade-only` to grade after
reviews. Fresh BCB grades run through the pinned Docker image.

## 5. Rerun the paper's follow-up studies

### Authorship labels

The included manifests freeze the drafts and the label configs define the reviewer
conditions. The paper combines the 10-task LCB pilot, 10-task LCB extension, and
20-task BCB study. Use separate checkpoints for each; `--repeat-none` is used only on
the original LCB pilot.

```bash
python experiments/run_label_study.py \
  --manifest experiments/configs/label_pilot_drafts.yaml \
  --config experiments/configs/label_study_pilot_no_claude.yaml \
  --checkpoint results/raw/label_pilot_rerun \
  --benchmark livecodebench --repeat-none --dry-run
```

Run the remaining Claude reviewer cells with the paired config against the same
checkpoint (`label_study_pilot_claude_only.yaml`), then repeat for the BCB and LCB
extension manifests/configs:

```bash
python experiments/run_label_study.py --manifest experiments/configs/label_pilot_drafts.yaml --config experiments/configs/label_study_pilot_claude_only.yaml --checkpoint results/raw/label_pilot_rerun --benchmark livecodebench
python experiments/run_label_study.py --manifest experiments/configs/label_pilot_bcb_drafts.yaml --config experiments/configs/label_study_bcb_no_claude.yaml --checkpoint results/raw/label_pilot_bcb_rerun --benchmark bigcodebench
python experiments/run_label_study.py --manifest experiments/configs/label_pilot_bcb_drafts.yaml --config experiments/configs/label_study_bcb_claude_only.yaml --checkpoint results/raw/label_pilot_bcb_rerun --benchmark bigcodebench
python experiments/run_label_study.py --manifest experiments/configs/label_pilot_lcb2_drafts.yaml --config experiments/configs/label_study_pilot_no_claude.yaml --checkpoint results/raw/label_pilot_lcb2_rerun --benchmark livecodebench
python experiments/run_label_study.py --manifest experiments/configs/label_pilot_lcb2_drafts.yaml --config experiments/configs/label_study_pilot_claude_only.yaml --checkpoint results/raw/label_pilot_lcb2_rerun --benchmark livecodebench
```

For the first pilot command, run the no-Claude condition, then run the Claude-only
config on the same checkpoint. For every paid label run, inspect with `--dry-run`
first and set `--max-spend FAMILY=USD`; the example above omits spend caps for brevity.

### Code-author recognition

The archived recognition study has raw and comment/docstring-stripped code conditions,
plus repeat judgments on 10 problems:

```bash
python experiments/run_style_recognition.py \
  --conditions raw,nocomments --reviewers claude,gpt,gemini \
  --repeat 10 --dry-run
```

Remove `--dry-run` after confirming the planned calls and setting per-reviewer
`--max-spend` limits. Outputs go to `results/raw/style_recognition/`.

### Restyling

Create AST-normalized drafts and grade them with the same benchmark graders:

```bash
python scripts/restyle_drafts.py
python scripts/grade_restyled_drafts.py
```

Then run Claude's original-prompt reviews on the restyled BCB inventory using the
BigCodeBench command in Section 4 with inventory
`results/processed/regression60_restyled_bcb_inventory.csv` and a new checkpoint.
The paper's primary original-versus-restyled comparisons are the matched 2.1.330 runs
below.

### Minimal-edit prompt and matched Claude 2.1.330 comparisons

The three matched comparisons use seeded, balanced arm order and run both reviews of
each draft back to back:

```bash
python experiments/run_claude_matched_minedit_lcb.py dry-run
python experiments/run_claude_matched_minedit_lcb.py run

python experiments/run_claude_matched_330.py bcb_minedit dry-run
python experiments/run_claude_matched_330.py bcb_minedit run
python experiments/run_claude_matched_330.py bcb_restyle dry-run
python experiments/run_claude_matched_330.py bcb_restyle run
python experiments/run_claude_matched_330.py lcb_restyle dry-run
python experiments/run_claude_matched_330.py lcb_restyle run
```

Use `run --wait-on-limit` to let a Claude usage limit reset before continuing, or
`status` to inspect progress. Run `grade` after each completed study (LCB grading needs
the upstream evaluator; BCB grading needs Docker), then `analyze` to write saved-data
tables. Each script checks the pinned binary, prompt and draft hashes before resuming.
Never change prompts or input inventories mid-run; start a new checkpoint for a new
condition.

### GPT-5.5 minimal-edit and baseline-repeat runs

The GPT prompt comparison is not interleaved in the paper. It uses a separate run
with the same frozen drafts and the minimal-edit prompt:

```bash
python experiments/run_regression60_reviews.py \
  --checkpoint results/raw/regression60_gpt_minedit_rerun \
  --template harness/prompts/reviewer_lcb_minimal_edit.txt \
  --reviewers gpt55 --writers claude,gpt55,gemini --drafts all --dry-run

python experiments/run_regression60_reviews.py \
  --checkpoint results/raw/regression60_gpt_rep2_rerun \
  --tag __rep2 --reviewers gpt55 --writers claude,gpt55,gemini \
  --drafts all --dry-run
```

For BCB, add `--benchmark bigcodebench`, use
`--template harness/prompts/reviewer_bcb_minimal_edit.txt`, and pass the BCB inventory.
Remove `--dry-run` to call the model and set spend limits. The paper's Claude
minimal-edit results use the matched 2.1.330 comparisons above.

## 6. Recompute the paper analyses

Once all calls and grades are complete, run:

```bash
python reproduce.py
```

This recomputes the main paper tables from the archived checkpoint directory names.
For a new run, retain the frozen results and inspect the per-study analyzer scripts in
`scripts/` and `experiments/` to point them at the new checkpoint or inventory. Compare
new-run results with the paper only after confirming the same task IDs, draft hashes,
review prompts, tool restrictions, grader versions, and exclusion rules.

## Interpretation and reproducibility limits

- The archival workflow exactly reproduces calculations from the included records;
  live calls cannot guarantee the same outputs, even with the same model identifiers.
- Original Claude/GPT-5.5 LCB author drafts are inputs inherited from the prior study;
  they are included, not regenerated by this paper's runner.
- LCB task content comes from an upstream dataset release. A changed release can
  change prompts; archive the task rows or use the frozen records when exact prompt
  identity matters.
- Some historical runs used subscription-based Claude and API-based GPT/Gemini
  accounts. Account access and billing modes can affect availability and run timing.
- The paper's methods and statistical choices are authoritative if any prose in this
  guide differs; review the run plans (`plan.json`) and raw metadata before analysis.
