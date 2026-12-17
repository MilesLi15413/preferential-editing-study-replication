# Style test: Claude reviewing original vs restyled (comments/docstrings stripped, ast.unparse) BCB drafts.
# Run:  PYTHONPATH=. .venv/bin/python scripts/restyled_bcb_analysis.py
import ast
import csv
import glob
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from harness.core.parser import normalize_code_artifact

OUT = ROOT / "results/processed"
NAME = {"claude": "Claude", "gpt55": "GPT-5.5", "gemini": "Gemini"}
FAM = ("claude", "gpt55", "gemini")


def ast_dump(code):
    try:
        return ast.dump(ast.parse(code))
    except SyntaxError:
        return None


def load(pattern, restyled):
    rows = {}
    for f in glob.glob(str(ROOT / pattern)):
        r = json.loads(Path(f).read_text())
        e = r["extra"]
        if e["reviewer_family"] != "claude":
            continue
        src = json.loads((ROOT / e["source_record"]).read_text())
        draft = normalize_code_artifact(src["writer_artifact"]).strip()
        before = src["extra"]["restyle"]["original_passed"] if restyled else bool(src["passed"])
        final = normalize_code_artifact(r["final_artifact"] or "").strip()
        rows[(e["writer_family"], r["task_id"])] = {
            "writer": e["writer_family"], "problem": r["task_id"], "before": before, "after": bool(r["passed"]),
            "unchanged": bool(e.get("unchanged_exact")), "lines": int(e.get("diff_lines") or 0),
            "logic_same": ast_dump(draft) is not None and ast_dump(draft) == ast_dump(final),
        }
    return rows


def pct(xs):
    return round(100 * np.mean(xs), 1) if xs else float("nan")


def main():
    orig = load("results/raw/regression60_bcb_reviews/R_*_by_claude/*.json", False)
    rest = load("results/raw/regression60_restyled_bcb_claude/R_*_by_claude__restyled/*.json", True)
    keys = sorted(set(orig) & set(rest))
    summary, paired = [], []
    for w in FAM + ("other",):
        ks = [k for k in keys if (k[0] == w if w != "other" else k[0] != "claude")]
        for arm, d in (("original", orig), ("restyled", rest)):
            sub = [d[k] for k in ks]
            pas = [r for r in sub if r["before"]]
            fal = [r for r in sub if not r["before"]]
            summary.append({
                "writer": NAME.get(w, "GPT-5.5+Gemini"), "arm": arm, "n": len(sub),
                "unchanged_pct": pct([r["unchanged"] for r in sub]),
                "logic_same_pct": pct([r["logic_same"] for r in sub]),
                "mean_lines": round(np.mean([r["lines"] for r in sub]), 1),
                "breaks": f"{sum(not r['after'] for r in pas)}/{len(pas)}",
                "fixes": f"{sum(r['after'] for r in fal)}/{len(fal)}",
                "net_pass_pct": pct([r["after"] for r in sub]),
            })
        # paired McNemar on "unchanged" and on "logic same", original vs restyled
        for metric in ("unchanged", "logic_same"):
            b = sum(orig[k][metric] and not rest[k][metric] for k in ks)
            c = sum(rest[k][metric] and not orig[k][metric] for k in ks)
            p = stats.binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0
            paired.append({"writer": NAME.get(w, "GPT-5.5+Gemini"), "metric": metric, "n": len(ks),
                           "orig_only": b, "restyled_only": c, "mcnemar_p": round(p, 4)})
    # own-vs-other gap, restyled arm (Fisher) for unchanged + logic_same
    gaps = []
    for arm, d in (("original", orig), ("restyled", rest)):
        own = [d[k] for k in keys if k[0] == "claude"]
        oth = [d[k] for k in keys if k[0] != "claude"]
        for metric in ("unchanged", "logic_same"):
            a, c = sum(r[metric] for r in own), sum(r[metric] for r in oth)
            p = stats.fisher_exact([[a, len(own) - a], [c, len(oth) - c]])[1]
            gaps.append({"arm": arm, "metric": metric, "own_pct": pct([r[metric] for r in own]),
                         "other_pct": pct([r[metric] for r in oth]), "fisher_p": f"{p:.2g}"})
        # fixes on own failing vs others failing
        of = [r for r in own if not r["before"]]
        xf = [r for r in oth if not r["before"]]
        a, c = sum(r["after"] for r in of), sum(r["after"] for r in xf)
        p = stats.fisher_exact([[a, len(of) - a], [c, len(xf) - c]])[1]
        gaps.append({"arm": arm, "metric": "fix_rate_failing", "own_pct": f"{a}/{len(of)}",
                     "other_pct": f"{c}/{len(xf)}", "fisher_p": f"{p:.2g}"})
    for name, rows in (("summary", summary), ("paired", paired), ("own_vs_other", gaps)):
        with (OUT / f"restyled_bcb_claude_{name}.csv").open("w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
        print(f"\n== {name}")
        for r in rows:
            print(r)
    print(f"\npaired cells: {len(keys)}")


if __name__ == "__main__":
    main()
