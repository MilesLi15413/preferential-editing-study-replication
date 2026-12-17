# Preferential Editing in LLM Code Review: Replication Repository

Replication artifact for *Preferential Editing in LLM Code Review: Authorship,
Recognition, and Correctness*. The anonymized manuscript is in [`paper/paper.pdf`](paper/paper.pdf)
and its LaTeX source is in [`paper/main.tex`](paper/main.tex).

This repository includes the analysis code, prompts, frozen raw model outputs, saved
benchmark grades, and paper tables. The default workflow reproduces the analyses from
the included records. It does not call a model, rerun hidden tests, download a dataset,
or require API credentials.

For the full operator runbook—from environment setup and pinned CLIs through task
sampling, model settings, matched reruns, grading, and known deviations—see
[`docs/REPLICATION_GUIDE.md`](docs/REPLICATION_GUIDE.md). That guide distinguishes
reproducing the reported tables from running new model experiments. Command-by-command
fresh run recipes are in [`docs/REPLICATE_EXPERIMENT.md`](docs/REPLICATE_EXPERIMENT.md).

## Reproduce the paper analyses

Use Python 3.14, the version used to exercise the pinned analysis environment. From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-reproduction.txt
python reproduce.py
```

The scripts read the saved records under `results/raw/` and write tables under
`results/processed/`. Outputs can be regenerated at any time. `reproduce.py` is the
single entry point and runs the saved-data analyses in sequence. See
[`docs/REGRESSION60_RUN.md`](docs/REGRESSION60_RUN.md) for the run inventory and
[`paper/main.tex`](paper/main.tex) for methods and the mapping from analyses to claims.

## Rerun model calls or grading

Fresh experiments are separate from table reproduction. They need access to the named
model versions through the relevant CLIs, valid provider accounts or API credentials,
and benchmark-specific setup. BigCodeBench grading uses its Docker evaluator; fresh
LiveCodeBench grading uses the evaluator code described in `harness/benchmarks/`.
Results may vary across calls or if providers change model aliases, system prompts, or
CLI behavior. Read the run plans and scripts in `experiments/` before starting a run.

The frozen outputs are the source for the paper's reported results; fresh runs are
replications of the procedure and are not expected to reproduce each sampled output
exactly.

## Repository map

- `paper/`: manuscript PDF and source.
- `experiments/`: run scripts, configs, and task lists.
- `harness/`: prompts, model CLI wrappers, parsers, and benchmark adapters.
- `analysis/` and `scripts/`: grading, statistical analyses, and saved-data summaries.
- `results/raw/`: frozen run records and checkpoints.
- `results/processed/`: paper tables and item-level analysis outputs.
- `docs/REGRESSION60_RUN.md`: run inventory and interpretation notes.

## Scope

The study covers Claude Opus 4.7, GPT-5.5, and Gemini 3.1 Pro on single-file Python
tasks from LiveCodeBench and BigCodeBench. Reviews are one static pass without test
feedback. The paper discusses limits from the bounded task samples, single review per
cell in matched comparisons, and provider-specific interfaces and settings.

## License and provenance

Code is distributed under the MIT License; see [`LICENSE`](LICENSE). The paper describes
the sources and processing of the included records. The artifact preserves the saved
grades used for analysis and includes raw outputs needed to audit the reported results.

This is a standalone replication repository derived from the research artifact. The
source checkout used to prepare it is separate; all paths and commands here are rooted
at this repository's top level.
