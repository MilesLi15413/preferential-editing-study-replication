"""Summarize saved reviews without model calls or grading."""
import ast
from collections import Counter
import itertools
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from harness.core.parser import normalize_code_artifact
from scripts.label_bcb_analysis import load as load_labels

RUNS = {
    "LCB": ("regression60_reviews", "regression60_claude_minedit", "regression60_gpt_minedit"),
    "BCB": ("regression60_bcb_reviews", "regression60_bcb_claude_minedit", "regression60_bcb_gpt_minedit"),
}
MODELS = ("claude", "gpt55", "gemini")


def load(run):
    records = {}
    for path in sorted((ROOT / "results/raw" / run).glob("R_*/*.json")):
        record = json.loads(path.read_text())
        extra = record["extra"]
        key = (record["task_id"], extra["writer_family"], extra["reviewer_family"])
        if key in records or any(type(record[field]) is not bool for field in ("writer_passed", "passed")):
            raise ValueError(f"Duplicate or ungraded record: {path}")
        records[key] = record
    return records


def edit_kind(record):
    draft, final = (normalize_code_artifact(record[k]) for k in ("writer_artifact", "final_artifact"))
    if draft == final:
        return "exact"
    try:
        before, after = (ast.dump(ast.parse(code), include_attributes=False) for code in (draft, final))
    except (SyntaxError, ValueError):
        return "unparseable_pair"
    return "text_only" if before == after else "structural"


def rates(totals):
    passing, failing, repairs, breaks = totals[..., 0], totals[..., 1], totals[..., 2], totals[..., 3]
    return np.stack((repairs / failing, breaks / passing, (repairs - breaks) / (passing + failing)), axis=-1)


def clustered_label_intervals():
    """Bootstrap paired false-label edits by problem within each benchmark."""
    benchmarks = ("livecodebench", "bigcodebench")
    records = load_labels(benchmarks)
    rng = np.random.default_rng(20261130)
    intervals = {}
    for reviewer in ("claude", "gpt", "gemini"):
        bootstrap_sums = np.zeros((10000, 2))
        for benchmark in benchmarks:
            problems = {}
            for (bench, reader, writer, problem), arms in records.items():
                if bench == benchmark and reader == reviewer and writer != reviewer:
                    pair = (arms["false_self"]["lines"], arms["false_other"]["lines"])
                    problems.setdefault(problem, []).append(pair)
            if len(problems) != 20 or any(len(pairs) != 2 for pairs in problems.values()):
                raise ValueError(f"Incomplete label pairs: {benchmark}, {reviewer}")
            totals = np.array([problems[problem] for problem in sorted(problems)]).sum(axis=1)
            sample = rng.integers(len(totals), size=(len(bootstrap_sums), len(totals)))
            bootstrap_sums += totals[sample].sum(axis=1)
        ratios = bootstrap_sums[:, 0] / bootstrap_sums[:, 1]
        intervals[reviewer] = np.quantile(ratios, [0.05, 0.95]).round(4).tolist()
    return intervals


def summarize():
    preservation, edits, versions, dates = (Counter() for _ in range(4))
    blocks, edit_bins, preservation_blocks, resampled = {}, {}, {}, {}
    rng = np.random.default_rng(2026)
    samples = 10000
    for bench, (base, claude, gpt) in RUNS.items():
        baseline = load(base)
        minimal = load(claude) | load(gpt)
        problems = sorted({task for task, _, _ in baseline})
        indices = {task: index for index, task in enumerate(problems)}
        blocks[bench] = np.zeros((len(problems), 5, 4), dtype=int)
        edit_bins[bench] = np.zeros((len(problems), 4, 2, 2), dtype=int)
        preservation_blocks[bench] = np.zeros((len(problems), 2, 2, 2), dtype=int)
        for (task, writer, reviewer), record in baseline.items():
            before = record["writer_passed"]
            kind = edit_kind(record)
            relation = "own" if writer == reviewer else "other"
            preservation[relation, before, "total"] += 1
            preservation[relation, before, "exact"] += kind == "exact"
            edits[relation, kind] += 1
            index = indices[task]
            lines = record["extra"]["diff_lines"]
            size_bin = sum(lines > edge for edge in (0, 10, 40))
            edit_bins[bench][index, size_bin, int(before)] += (1, before != record["passed"])
            preservation_blocks[bench][index, int(relation == "own"), int(before)] += (1, kind == "exact")
            versions[bench, reviewer, record.get("reviewer_cli_version")] += 1
            dates[bench, (record.get("reviewer_started_at") or "")[:10]] += 1
            arms = [(MODELS.index(reviewer), record)]
            if reviewer in MODELS[:2]:
                rerun = minimal[task, writer, reviewer]
                if rerun["writer_passed"] != before or rerun["writer_artifact"] != record["writer_artifact"]:
                    raise ValueError(f"Mismatched frozen draft: {bench}, {task}, {writer}, {reviewer}")
                arms.append((3 + MODELS.index(reviewer), rerun))
            for arm, row in arms:
                after = row["passed"]
                blocks[bench][indices[task], arm] += (before, not before, not before and after, before and not after)

    point = rates(sum(block.sum(axis=0) for block in blocks.values()))
    for bench, block in blocks.items():
        resampled[bench] = rng.integers(len(block), size=(samples, len(block)))

    def pooled_draws(grouped):
        return sum(block[resampled[bench]].sum(axis=1) for bench, block in grouped.items())

    boot = rates(pooled_draws(blocks))

    def estimate(value, draws):
        return [round(float(n) * 100, 2) for n in (value, *np.quantile(draws, [0.025, 0.975]))]

    def contrasts(value, draws):
        return {name: estimate(value[i], draws[:, i]) for i, name in enumerate(("repair", "regression", "net"))}

    by_bin = sum(block.sum(axis=0) for block in edit_bins.values())
    by_bin_boot = pooled_draws(edit_bins)
    preservation_totals = sum(block.sum(axis=0) for block in preservation_blocks.values())
    preservation_boot = pooled_draws(preservation_blocks)

    def preservation_interaction(totals):
        rates_by_group = totals[..., 1] / totals[..., 0]
        own_gap = rates_by_group[..., 1, :] - rates_by_group[..., 0, :]
        return own_gap[..., 1] - own_gap[..., 0]

    return {
        "false_self_label_problem_clustered_ci90": clustered_label_intervals(),
        "preservation_interaction_passing_minus_failing": estimate(
            preservation_interaction(preservation_totals), preservation_interaction(preservation_boot)
        ),
        "edit_bin_intervals": {
            label: {
                outcome: estimate(by_bin[i, j, 1] / by_bin[i, j, 0],
                                  by_bin_boot[:, i, j, 1] / by_bin_boot[:, i, j, 0])
                for j, outcome in enumerate(("repair", "regression"))
            }
            for i, label in enumerate(("0", "1--10", "11--40", "41+"))
        },
        "preservation": {str(key): count for key, count in preservation.items()},
        "ast": {str(key): count for key, count in edits.items()},
        "baseline_cli_versions": {str(key): count for key, count in versions.items()},
        "baseline_utc_date_ranges": {
            bench: [min(d for b, d in dates if b == bench), max(d for b, d in dates if b == bench)]
            for bench in RUNS
        },
        "baseline": {model: contrasts(point[i], boot[:, i]) for i, model in enumerate(MODELS)},
        "baseline_differences": {
            f"{MODELS[i]} minus {MODELS[j]}": contrasts(point[i] - point[j], boot[:, i] - boot[:, j])
            for i, j in itertools.combinations(range(3), 2)
        },
        "minimal_interaction_claude_minus_gpt": contrasts(
            (point[3] - point[0]) - (point[4] - point[1]),
            (boot[:, 3] - boot[:, 0]) - (boot[:, 4] - boot[:, 1]),
        ),
    }


if __name__ == "__main__":
    print(json.dumps(summarize(), indent=2))
