# Run:  PYTHONPATH=.:external/livecodebench .venv/bin/python scripts/grade_restyled_drafts.py
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from harness.core.tracker import CostTracker

RAW = ROOT / "results/raw/regression60_restyled_drafts"


def main():
    tracker = CostTracker()
    mismatches = []
    for bench in ("lcb", "bcb"):
        for wdir in sorted((RAW / bench).iterdir()):
            recs = tracker.load_all(str(wdir))
            todo = [r for r in recs if r.passed is None]
            if todo and bench == "bcb":
                from harness.benchmarks import bigcodebench as bcb
                bcb.grade_records(todo, f"restyled_{wdir.name}")
            elif todo:
                from analysis.evaluate_writer_artifacts import _score_chunk
                results, errors = _score_chunk([(r, r.final_artifact) for r in todo],
                                               "experiments/configs/three_model_conditions.yaml",
                                               "experiments/configs/livecodebench.yaml",
                                               chunk_timeout_s=1800, record_timeout_s=300, label=wdir.name)
                for r in todo:
                    if r.task_id in results:
                        r.passed = results[r.task_id]
                    else:
                        r.extra["eval_error"] = errors.get(r.task_id, "unscored")
            for r in todo:
                r.writer_passed = r.passed
                tracker.save(r, str(wdir))
            for r in recs:
                orig = r.extra["restyle"]["original_passed"]
                if r.passed != orig:
                    mismatches.append((bench, wdir.name, r.task_id, orig, r.passed, r.extra.get("eval_error", "")))
            print(bench, wdir.name, f"{sum(bool(r.passed) for r in recs)}/{len(recs)} pass,",
                  f"original {sum(r.extra['restyle']['original_passed'] for r in recs)}/{len(recs)}", flush=True)
    print(f"mismatches with the original drafts: {len(mismatches)}")
    for m in mismatches:
        print("  ", m)


if __name__ == "__main__":
    main()
