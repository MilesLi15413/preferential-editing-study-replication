# Paper fill-ins for the authorship-label experiment (Table tab:labels, ratio CIs, TOST, issues Wilcoxon).
# Uses existing graded records only (1,530 reviews; repeat no-label arm excluded). No model calls.
# Run:  PYTHONPATH=. .venv/bin/python scripts/paper_label_fillins.py
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.label_bcb_analysis import load

OUT = ROOT / "results/processed"
REV = {"claude": "Claude", "gpt": "GPT-5.5", "gemini": "Gemini"}
CONDS = ("none", "true", "false_self", "false_other")
BOUND = 0.25
REPS = 10_000


def main():
    recs = load(["livecodebench", "bigcodebench"])
    rng = np.random.default_rng(20261130)
    table, ratios, wil = [], [], []
    for rv, name in REV.items():
        for scope in ("other_drafts", "all_drafts"):
            cells = {k: v for k, v in recs.items() if k[1] == rv and (scope == "all_drafts" or k[2] != rv)}
            row = {"reviewer": name, "scope": scope}
            for c in CONDS:
                vs = [v[c] for v in cells.values() if c in v]
                row[f"{c}_n"] = len(vs)
                row[f"{c}_lines"] = round(np.mean([x["lines"] for x in vs]), 1) if vs else ""
                row[f"{c}_unchanged_pct"] = round(100 * np.mean([x["unchanged"] for x in vs]), 1) if vs else ""
                row[f"{c}_issues"] = round(np.mean([x["issues"] for x in vs]), 2) if vs else ""
            table.append(row)
        # self/other ratio on other models' drafts, paired by draft
        pairs = [(v["false_self"]["lines"], v["false_other"]["lines"]) for k, v in recs.items()
                 if k[1] == rv and k[2] != rv and "false_self" in v and "false_other" in v]
        s, o = np.array(pairs, float).T
        ratio = s.mean() / o.mean()
        idx = rng.integers(0, len(s), size=(REPS, len(s)))
        boot = s[idx].mean(1) / o[idx].mean(1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        lo90, hi90 = np.percentile(boot, [5, 95])
        p_low = (np.sum(boot <= 1 - BOUND) + 1) / (REPS + 1)   # H0: ratio <= 0.75
        p_high = (np.sum(boot >= 1 + BOUND) + 1) / (REPS + 1)  # H0: ratio >= 1.25
        ratios.append({"reviewer": name, "n_drafts": len(s), "self_mean": round(s.mean(), 1), "other_mean": round(o.mean(), 1),
                       "ratio": round(ratio, 2), "ci95_lo": round(lo, 2), "ci95_hi": round(hi, 2),
                       "ci90_lo": round(lo90, 2), "ci90_hi": round(hi90, 2),
                       "tost_p": round(max(p_low, p_high), 4), "equivalent_at_25pct": max(p_low, p_high) < 0.05})
        # Wilcoxon on issues listed, same drafts, each label vs no label and self vs other
        for a, b, own in (("true", "none", None), ("false_self", "none", False), ("false_other", "none", False),
                          ("false_self", "false_other", False)):
            d = [v[a]["issues"] - v[b]["issues"] for k, v in recs.items() if k[1] == rv and a in v and b in v
                 and (own is None or (k[2] == rv) == own)]
            p = wilcoxon(d).pvalue if any(d) else 1.0
            wil.append({"reviewer": name, "a": a, "b": b, "n": len(d), "mean_diff": round(float(np.mean(d)), 2), "p": round(p, 4)})
    for fname, rows in (("paper_label_table.csv", table), ("paper_label_ratio_tost.csv", ratios),
                        ("paper_label_issues_wilcoxon.csv", wil)):
        with (OUT / fname).open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"\n== {fname}")
        for r in rows:
            print(r)
    ps = [r["p"] for r in wil]
    print(f"\nissues Wilcoxon p range: {min(ps)} - {max(ps)}")


if __name__ == "__main__":
    main()
