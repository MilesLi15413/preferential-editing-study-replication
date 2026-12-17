# Replication guide

This guide is the operational companion to [`../paper/main.tex`](../paper/main.tex). It separates reproducing the paper's reported analyses from collecting new model responses. Treat the archived checkpoints and grades in `results/raw/` as the primary record of the published numbers.

## 1. Choose the replication target

| Goal | What it does | Needs model accounts / benchmark execution? |
|---|---|---|
| Reproduce reported tables | Recompute analyses from archived outputs and grades | No |
| Regrade archived code | Run saved drafts/reviews through evaluators | Yes, LiveCodeBench environment and/or Docker |
| Repeat model experiments | Make new model calls using the saved prompts and task lists | Yes, provider access; grading setup for correctness outcomes |

Fresh calls are stochastic and provider model aliases or hosted behavior may change. A rerun is therefore a procedural replication, not a way to recover the identical sampled outputs. Never mix newly generated records into the archived `results/raw/` checkpoints; use a new checkpoint directory and retain its plan, logs, prompts, and model metadata.

For full commands to rebuild drafts, run the baseline and label studies, or launch each
follow-up experiment, use [`REPLICATE_EXPERIMENT.md`](REPLICATE_EXPERIMENT.md). This
guide adds a paper-aligned overview, version inventory, and interpretation notes.

## 2. Reproduce the paper tables from the frozen records

The artifact was exercised with Python 3.14. The analysis dependency lock is `requirements-reproduction.txt` (exact versions). From this repository root:

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-reproduction.txt
python reproduce.py
```

The script rebuilds the saved-data analyses and writes derived files to `results/processed/`. It makes no model calls and does not execute candidate programs. For a compact audit trail, compare the generated CSV/JSON files with the checked-in `results/processed/` files and consult [`REGRESSION60_RUN.md`](REGRESSION60_RUN.md) for checkpoint names. Use `python reproduce.py --help` for supported selection options.

## 3. Runtime and software versions

| Component | Paper / archived run version | Purpose |
|---|---|---|
| Python | 3.14 for artifact reproduction; scripts use Python 3.10+ syntax | Harness, grading orchestration, analysis |
| Claude Code | 2.1.330 | Claude Opus 4.7 calls; pinned matched reruns |
| Codex CLI | 0.163.0 | GPT-5.5 calls |
| Gemini CLI | 0.65.0 | Gemini 3.1 Pro calls |
| BigCodeBench evaluator | `bigcodebench/bigcodebench-evaluate@sha256:a3cd34ec3840a49d6b7afb240f4bdd47c350bc5991043fd0a91773830f7cd405` | BCB task retrieval and grading; evaluator is v0.2.4 |
| BigCodeBench dataset | Hash `acf4f1debe64a10c1a0bf6d4906245b2` | Confirms the evaluator's task set |
| LiveCodeBench | v6, code-generation scenario | LCB benchmark; task release is recorded in config/checkpoints |

On macOS arm64, install the exact recorded CLI packages into isolated locations and verify their package integrity and Claude binary checksum:

```bash
bash scripts/install_pinned_clis.sh
```

The installer expects Node/npm and OpenSSL to be available. Its exact package IDs, install paths, and checksum are embedded in the script. It intentionally supports macOS arm64 only; the archived run metadata and matched-run `plan.json` files provide the reference binary hashes. Do not substitute a newer CLI when attempting a version-matched run.

Install the BigCodeBench evaluator prerequisites by installing and starting Docker. The adapter runs the pinned image with `--platform linux/amd64`; on Apple Silicon this requires Docker's amd64 emulation. Dataset hash, image digest, grader source hash, and call settings are included in the BCB matched-run plan files.

The LCB evaluator checkout used for the artifact is pinned in the detailed run instructions. Install it under `external/livecodebench`; the scripts expect `PYTHONPATH=external/livecodebench` when invoking the evaluator. The sampler's `release_latest` setting is mutable; use the archived task IDs and recorded task metadata for exact task identity. For strict future reruns, freeze a dataset revision locally and record its commit and shard hashes before model calls.

For a fresh full harness environment, the artifact's runbook uses:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt -r requirements-reproduction.txt
python -m pip install -r requirements-benchmarks.txt
```

The frozen analysis-only workflow above needs only `requirements-reproduction.txt`.

## 4. Models and call settings

| Provider / model | Model ID | CLI | Effort | Paper call setup |
|---|---|---|---|---|
| Anthropic Claude Opus 4.7 | `claude-opus-4-7` | Claude Code 2.1.330 | high | JSON/stream output in saved runs; baseline restrictions are described in the paper. Matched 2.1.330 runs explicitly disable tools, MCP servers, slash commands, Chrome, local setting sources and session persistence. |
| OpenAI GPT-5.5 | `gpt-5.5` | Codex CLI 0.163.0 | high | Isolated Codex home; shell and other tools disabled; read-only sandbox. |
| Google Gemini 3.1 Pro | `gemini-3.1-pro-preview` | Gemini CLI 0.65.0 | high | Tools disabled. |

Each call is a fresh one-shot review without test feedback. The common per-call timeout is 30,000 seconds in the experiment runners. Baseline review retries are capped at two attempts for CLI, timeout, or parsing errors; valid saved cells are never resubmitted. Provider credentials and entitlements are external prerequisites. The original GPT-5.5 and Gemini calls used provider API credentials; Claude matched reruns used a subscription login and did not enable paid overage. Never assume the current provider model alias still serves the same model build: record the CLI-reported model/version and date for every rerun.

The exact prompt files are in `harness/prompts/`. Do not edit them when reproducing a named condition. The review prompt asks for a static code review, forbids execution, and returns code in `<solution>` tags. The BCB variant changes the task framing; minimal-edit adds the small-change instruction. For API/CLI auditability, every archived record includes prompt/runtime metadata where available, and the matched-run plans hash the fully rendered prompts and inputs.

## 5. Experiment inventory and exact design

The paper's Study Design section is authoritative for interpretation. This table maps each paper experiment to its frozen data and runner/script entry point.

| Experiment | Frozen design | Main files |
|---|---|---|
| Baseline cross-model review | 60 LCB tasks (180 writer drafts; 540 reviews) and 80 BCB tasks (238 usable drafts; 714 reviews); each usable draft reviewed once by all three models, including its writer | `experiments/run_regression60_reviews.py`; `results/raw/regression60_reviews/`, `results/raw/regression60_bcb_reviews/`; `scripts/paper_saved_reviews.py` |
| Solo drafts | LCB Claude/GPT drafts retained from the upstream study; Gemini LCB drafts and all BCB drafts generated for this work. BCB has 238 usable drafts after 2 Gemini misses | `experiments/run_bcb_writers.py`; `results/raw/regression60_gemini_solo/`, `results/raw/regression60_bcb_drafts/`; task inventories in `results/processed/` |
| Authorship labels | 20 LCB + 20 BCB tasks; 3 reviewers x 3 eligible writers x 4 label conditions = 1,440 reviews, plus 90 no-label repeats; seed `20261101` | `experiments/run_label_study.py`, `experiments/configs/label_study.yaml`, `harness/prompts/*label_study.txt`, `results/raw/label_pilot*` |
| Recognition | 180 LCB drafts; each of 3 models attributes all drafts under raw and comment/docstring-stripped variants (1,080 calls), plus 90 repeats | `experiments/run_style_recognition.py`, `harness/prompts/style_recognition.txt`, `results/raw/style_recognition/` |
| Style classifier reference | Multinomial logistic regression, L2=1, 3,000 steps, learning rate 0.5; features standardized within training fold. Token baselines use multinomial Naive Bayes with add-one smoothing. Hold out all three drafts from each problem together | `scripts/style_recognition_analysis.py`, `scripts/style_recognition_baseline.py` |
| Restyling | Remove comments/docstrings, transform with Python `ast.unparse`, normalize blank-line layout; confirm syntax trees (ignoring docstrings for the transformation check) and pre-review grades match. Matched Claude 2.1.330 pairs on 180 LCB and 238 BCB drafts | `scripts/grade_restyled_drafts.py`; `experiments/run_claude_matched_330.py lcb_restyle` and `bcb_restyle`; checkpoints `regression60_lcb_restyle_claude_matched_330`, `regression60_bcb_restyle_claude_matched_330` |
| Minimal-edit prompt | Baseline prompt plus exact extra instruction in `harness/prompts/*minimal_edit.txt`; GPT-5.5 and Claude on the same 180 LCB / 238 BCB drafts. Primary Claude estimate uses matched 2.1.330 reruns | GPT: `experiments/run_regression60_reviews.py` and GPT minimal-edit checkpoint; Claude matched: `experiments/run_claude_matched_minedit_lcb.py` and `experiments/run_claude_matched_330.py bcb_minedit` |
| GPT baseline repeat | Repeats the original GPT-5.5 LCB baseline reviews to estimate call-to-call variation | `results/raw/regression60_gpt_rep2/` |

### Sampling and grading details

- **LCB:** v6, Python code generation; the paper's seed-2026 sample comprises 60 January–April 2025 problems (26 hard, 34 medium), selected from the original study's 116 complete cases. The task IDs are frozen in `experiments/task_lists/lcb_regression_60.txt`. Existing Claude/GPT solo drafts are from the original study; the paper documents the special Gemini draft-generation path. Eight GPT drafts change from fail to pass when Markdown fences are stripped; use the saved regraded statuses in `results/processed/regression60_paper_regrade_116.csv` and inventory, not a casual regrade.
- **BCB:** BigCodeBench Instruct, 80 tasks after shuffling eligible tasks sorted with seed 2026. Exclude reference-solution failures and tasks requiring network access. Frozen task IDs are in `experiments/task_lists/bcb_80.txt`. Grade with the pinned evaluator image above. Five reference solutions failed both of the repeated checks.
- **Correctness transitions:** evaluate the draft and revision with the same hidden tests. `repair = failing draft -> passing revision`; `regression = passing draft -> failing revision`. These are distinct outcomes. Saved pass/fail grades in each checkpoint are the inputs used by the paper.
- **Matched ordering:** Claude matched pairs run back-to-back on each draft. The plan seeds are LCB minimal-edit `20261206`, BCB minimal-edit `20261207`, BCB restyle `20261208`, and LCB restyle `20261209`. The first arm is shuffled and balanced separately across initially passing and failing drafts. The plans freeze draft/prompt hashes and per-pair order.

## 6. Rerun workflow

### A. Preflight before spending model calls

1. Create a fresh Python environment and install the locked analysis dependencies.
2. Install the pinned CLIs, authenticate separately with each provider, and save the output of each CLI's version command.
3. Confirm model IDs/entitlement, tools settings, system/workspace isolation, timeout behavior, and benchmark availability with one dry-run cell.
4. For BCB, start Docker and confirm the pinned image can be pulled. For LCB, pin the benchmark checkout and verify the evaluator import path.
5. Choose a new checkpoint path. Do not overwrite a frozen checkpoint.

### B. Matched Claude reruns (most completely specified)

The scripts check the CLI version and pinned binary hash, build an immutable plan, validate prompt/draft hashes, use a stripped environment and empty working directory, disable available tools, save checkpoints, and resume without resending valid cells.

```bash
P=.venv/bin/python
S=experiments/run_claude_matched_330.py

# Build and inspect plans; dry-run does not call Claude.
$P $S bcb_minedit dry-run
$P $S bcb_restyle dry-run
$P $S lcb_restyle dry-run
$P experiments/run_claude_matched_minedit_lcb.py dry-run

# Run/resume; use the pinned Claude binary and provider login.
caffeinate -i $P $S bcb_minedit run
caffeinate -i $P $S bcb_restyle run
caffeinate -i $P $S lcb_restyle run
caffeinate -i $P experiments/run_claude_matched_minedit_lcb.py run

# Grade LCB with its evaluator; BCB grading uses the pinned Docker evaluator.
PYTHONPATH=external/livecodebench $P $S lcb_restyle grade
PYTHONPATH=external/livecodebench $P experiments/run_claude_matched_minedit_lcb.py grade

# Generate matched comparison tables from saved checkpoint records.
$P $S bcb_minedit analyze
$P $S bcb_restyle analyze
$P $S lcb_restyle analyze
$P experiments/run_claude_matched_minedit_lcb.py analyze
```

Run `status` before resuming. The scripts' `--wait-on-limit` option waits for provider usage limits to reset; without it, they stop cleanly. Read each script's module help before invoking `run`.

### C. Other fresh runs

The corresponding runners and configs are listed in Section 5. Use `--dry-run` wherever supported and inspect the rendered prompt/config before calling a provider. For the baseline runner, the intended invocation is:

```bash
PYTHONPATH=external/livecodebench .venv/bin/python \
  experiments/run_regression60_reviews.py --help
```

Then pass the desired reviewer list and checkpoint options shown by `--help`; avoid blindly running the default over all conditions. Label and recognition runs are similarly configured through their `experiments/configs/*.yaml` files. Preserve the exact YAML, prompt hashes, CLI version output, task inventory, order seed, and complete raw response for all new runs. Provider pricing/rate limits and task availability can change, so estimate cost with the runner's dry-run/status facilities and use its spend caps where supported.

## 7. Analysis, measures, and interpretation

Run `python reproduce.py` after setting up dependencies to rebuild tables. The analysis scripts in `scripts/` map to paper results; the main mappings are in `README.md` and [`REGRESSION60_RUN.md`](REGRESSION60_RUN.md). The paper defines:

- **Unchanged:** identical code after surrounding whitespace and Markdown fences are removed.
- **Lines edited:** additions plus deletions in a unified line diff (a changed line counts twice).
- **AST preserved:** normalized draft and reviewed output parse to the same Python AST, ignoring source locations; review-time AST includes docstrings.
- **Repair/regression:** pass/fail transition from the draft to its reviewed version using the same tests.
- **Similarity:** `difflib.SequenceMatcher` ratio, at source level and a structure-oriented normalized representation, compared with the reviewer's solution to that task.

Statistical models and contrasts are specified in the relevant sections of `paper/main.tex` and implemented in `scripts/paper_*.py`, `scripts/matched_330_saved_analysis.py`, and associated analysis scripts. For exact random number generation and resampling behavior, use the scripts as executable specification; do not reimplement values from rounded paper text.

## 8. Known boundaries and deviations to report

- Hosted model weights, system prompts, service routing, and CLI behavior are not archived and cannot be frozen by this repository. Record the run date and provider-reported model metadata.
- Some writer drafts (Claude/GPT LCB) were inherited from the source study; they are not regenerated by this artifact. A complete end-to-end re-collection is consequently not identical to the published input set.
- The original baseline Claude command relied partly on prompt-based no-execution instructions. Matched Claude reruns explicitly disable tools, so those matched results have stricter tool isolation than the baseline configuration.
- The LCB config names `release_latest`; that upstream alias can move. Reproduce exact task identity from the saved task IDs and preserve dataset revision/shard hashes for a new collection.
- Some early Claude minimal-edit/restyling runs used a later CLI and separate dates. The paper treats matched Claude Code 2.1.330 runs as primary for those comparisons.
- The paper reports one static review per cell in matched comparisons. Stochastic call-to-call variability remains, and a provider may refuse, time out, or return a different parseable artifact on a fresh run.
- A passing hidden-test grade is evidence only for that benchmark's tests, not proof of general correctness.

When reporting a deviation, include the condition, task IDs, expected and observed CLI/model version, prompt/config hashes, grader image or benchmark revision, count of failed/retried calls, and whether the result uses original or newly generated drafts.
