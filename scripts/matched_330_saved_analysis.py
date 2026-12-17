"""Paired analyses of the four matched Claude Code 2.1.330 studies, from saved data only.

No model calls, no benchmark downloads, no Docker. Reads each study's run plan and saved
review records (which hold the draft, the returned program, its saved hidden-test grade and
timestamps), then reports, per study: unchanged, lines edited, AST preservation, repairs,
regressions and paired exact McNemar tests, plus the "pairs within one hour" sensitivity cut.

  python scripts/matched_330_saved_analysis.py

Writes results/processed/saved_<study>_{items,summary,mcnemar}.csv
"""
import ast
import csv
import json
import math
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from harness.core.parser import normalize_code_artifact  # noqa: E402

PROCESSED = ROOT / "results/processed"
# study name -> (checkpoint directory, condition suffix, (first arm, second arm))
STUDIES = {
    "lcb_minedit": ("regression60_lcb_claude_matched", "matched_{arm}", ("base", "minedit")),
    "bcb_minedit": ("regression60_bcb_minedit_claude_matched_330", "matched330_{arm}", ("base", "minedit")),
    "bcb_restyle": ("regression60_bcb_restyle_claude_matched_330", "matched330_{arm}", ("original", "restyled")),
    "lcb_restyle": ("regression60_lcb_restyle_claude_matched_330", "matched330_{arm}", ("original", "restyled")),
}


def mcnemar_exact(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def ast_same(before, after):
    try:
        return ast.dump(ast.parse(before)) == ast.dump(ast.parse(after))
    except SyntaxError:
        return False


def load_record(ck, writer, task, cond):
    name = f"R_{writer}_by_claude__{cond}"
    path = ck / name / f"{task}__{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def analyze(study):
    ckname, cond_fmt, arms = STUDIES[study]
    ck = ROOT / "results/raw" / ckname
    plan = json.loads((ck / "plan.json").read_text())
    a_name, b_name = arms
    items = []
    for pair in plan["pairs"]:
        row = {"pair": pair["pair"], "writer": pair["writer"], "task_id": pair["task_id"],
               "initial_passed": pair["initial_passed"], "first_arm": pair["order"][0]}
        stamps = {}
        for arm in arms:
            rec = load_record(ck, pair["writer"], pair["task_id"], cond_fmt.format(arm=arm))
            ok = rec is not None and rec.get("passed") is not None and not rec.get("parse_failed")
            row[f"{arm}_valid"] = ok
            if ok:
                extra = rec["extra"]
                row[f"{arm}_passed"] = rec["passed"]
                row[f"{arm}_unchanged_exact"] = bool(extra.get("unchanged_exact"))
                row[f"{arm}_unchanged_whitespace"] = bool(extra.get("unchanged_whitespace"))
                row[f"{arm}_diff_lines"] = extra.get("diff_lines")
                row[f"{arm}_ast_same"] = ast_same(normalize_code_artifact(rec["writer_artifact"]),
                                                  rec["final_artifact"] or "")
                stamps[arm] = (rec["reviewer_started_at"], rec["reviewer_finished_at"])
        first, second = pair["order"]
        if len(stamps) == 2:
            row["pair_span_s"] = round((datetime.fromisoformat(stamps[second][1])
                                        - datetime.fromisoformat(stamps[first][0])).total_seconds())
        else:
            row["pair_span_s"] = ""
        items.append(row)

    complete = [x for x in items if x[f"{a_name}_valid"] and x[f"{b_name}_valid"]]
    near = [x for x in complete if x["pair_span_s"] != "" and x["pair_span_s"] <= 3600]
    summary = []
    for scope, pool in (("complete_pairs", complete), ("pairs_within_1h", near)):
        for arm in arms:
            fail = [x for x in pool if not x["initial_passed"]]
            ok = [x for x in pool if x["initial_passed"]]
            diffs = sorted(x[f"{arm}_diff_lines"] for x in pool)
            summary.append({
                "scope": scope, "arm": arm, "pairs": len(pool),
                "repairs": sum(x[f"{arm}_passed"] for x in fail), "initially_failing": len(fail),
                "regressions": sum(not x[f"{arm}_passed"] for x in ok), "initially_passing": len(ok),
                "final_passes": sum(x[f"{arm}_passed"] for x in pool),
                "unchanged_exact": sum(x[f"{arm}_unchanged_exact"] for x in pool),
                "ast_preserved": sum(x[f"{arm}_ast_same"] for x in pool),
                "median_diff_lines": diffs[len(diffs) // 2] if diffs else "",
                "mean_diff_lines": round(sum(diffs) / len(diffs), 2) if diffs else ""})

    def paired(pool, event, label, scope):
        n = Counter((event(x, a_name), event(x, b_name)) for x in pool)
        only_a, only_b = n[(True, False)], n[(False, True)]
        return {"scope": scope, "outcome": label, "pairs": len(pool), "both": n[(True, True)],
                f"only_{a_name}": only_a, f"only_{b_name}": only_b, "neither": n[(False, False)],
                f"{a_name}_count": n[(True, True)] + only_a, f"{b_name}_count": n[(True, True)] + only_b,
                "mcnemar_exact_p": mcnemar_exact(only_a, only_b)}
    tests = []
    for scope, pool in (("complete_pairs", complete), ("pairs_within_1h", near)):
        failing = [x for x in pool if not x["initial_passed"]]
        passing = [x for x in pool if x["initial_passed"]]
        tests += [paired(failing, lambda x, a: x[f"{a}_passed"], "repair", scope),
                  paired(passing, lambda x, a: not x[f"{a}_passed"], "regression", scope),
                  paired(pool, lambda x, a: x[f"{a}_unchanged_exact"], "unchanged_exact", scope),
                  paired(pool, lambda x, a: x[f"{a}_ast_same"], "ast_preserved", scope)]
    for suffix, rows in (("items", items), ("summary", summary), ("mcnemar", tests)):
        out = PROCESSED / f"saved_{study}_{suffix}.csv"
        with out.open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(f"\n== {study}: {len(complete)} of {len(items)} pairs complete, {len(near)} within one hour")
    for row in summary:
        if row["scope"] == "complete_pairs":
            print("  ", row)
    for row in tests:
        if row["scope"] == "complete_pairs":
            print("  ", row)


if __name__ == "__main__":
    for name in STUDIES:
        analyze(name)
