# Run:  PYTHONPATH=. .venv/bin/python scripts/paper_controls.py   (needs pandas and statsmodels: pip install -r requirements.txt)
import csv
import glob
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.style_recognition_analysis import struct_sim, text_sim
from harness.core.parser import normalize_code_artifact

OUT = ROOT / "results/processed"
NAME = {"claude": "Claude", "gpt55": "GPT-5.5", "gemini": "Gemini"}
SETS = (("LiveCodeBench", "regression60_draft_inventory.csv", "regression60_reviews"),
        ("BigCodeBench", "regression60_bcb_draft_inventory.csv", "regression60_bcb_reviews"))
warnings.filterwarnings("ignore")


def load():
    rows = []
    for bench, inv, rev in SETS:
        drafts = {}
        for row in csv.DictReader((OUT / inv).open()):
            rec = json.loads((ROOT / row["source_record_path"]).read_text())
            drafts[(row["writer"], row["problem_id"])] = (normalize_code_artifact(rec["writer_artifact"]).strip(), row["passed"] == "True")
        for f in sorted(glob.glob(str(ROOT / "results/raw" / rev / "R_*/*.json"))):
            r = json.loads(Path(f).read_text())
            e = r["extra"]
            if r.get("passed") is None:
                continue
            wr, rv, p = e["writer_family"], e["reviewer_family"], r["task_id"]
            code, before = drafts[(wr, p)]
            mine = drafts.get((rv, p))
            other = bool(mine) and wr != rv
            rows.append({"bench": bench, "rv": rv, "wr": wr, "prob": f"{bench}:{p}", "own": int(wr == rv),
                         "before": int(before), "after": int(bool(r["passed"])), "unch": int(bool(e.get("unchanged_exact"))),
                         "lines": int(e.get("diff_lines") or 0), "dlen": len(code.splitlines()),
                         "tsim": text_sim(code, mine[0]) if other else np.nan, "ssim": struct_sim(code, mine[0]) if other else np.nan,
                         "rv_failed": int(not mine[1]) if mine else np.nan})
    d = pd.DataFrame(rows)
    d["loglen"] = np.log(d.dlen)
    d["loglines"] = np.log1p(d.lines)
    return d


def fit(formula, data, kind):
    model = smf.logit if kind == "logit" else smf.ols
    return model(formula, data).fit(disp=0, cov_type="cluster", cov_kwds={"groups": pd.factorize(data.prob)[0]})


def coef(rows, analysis, subset, outcome, m, term):
    lo, hi = m.conf_int().loc[term]
    b = m.params[term]
    rows.append({"analysis": analysis, "subset": subset, "outcome": outcome, "term": term, "n": int(m.nobs),
                 "coef": round(b, 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4), "p": m.pvalues[term],
                 "exp_coef": round(float(np.exp(b)), 3), "exp_ci_low": round(float(np.exp(lo)), 3), "exp_ci_high": round(float(np.exp(hi)), 3)})


def write(name, rows):
    with (OUT / name).open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote results/processed/{name} ({len(rows)} rows)")


def own_vs_other(d):
    rows = []
    for bench in ("LiveCodeBench", "BigCodeBench", "both"):
        b = d if bench == "both" else d[d.bench == bench]
        for rv in ("claude", "gpt55", "gemini", "all"):
            s = b if rv == "all" else b[b.rv == rv]
            groups = [("own drafts", s[s.own == 1])]
            if rv != "all":
                groups += [(f"{NAME[w]}'s drafts", s[s.wr == w]) for w in NAME if w != rv]
            groups.append(("other models' drafts", s[s.own == 0]))
            for grp, g in groups:
                pas, fal = g[g.before == 1], g[g.before == 0]
                rows.append({"benchmark": bench, "reviewer": NAME.get(rv, "all"), "drafts": grp, "n": len(g),
                             "unchanged": int(g.unch.sum()), "unchanged_pct": round(100 * g.unch.mean(), 1),
                             "mean_lines": round(g.lines.mean(), 2), "passing": len(pas), "broken": int((1 - pas.after).sum()),
                             "failing": len(fal), "fixed": int(fal.after.sum())})
    return rows


def models(d):
    rows = []
    base = "own + before + loglen + C(rv) + C(wr) + C(bench)"
    for outcome, kind in (("unch", "logit"), ("loglines", "ols")):
        m = fit(f"{outcome} ~ {base}", d, kind)
        for t in ("own", "before", "loglen"):
            coef(rows, "RQ1 own vs other, controlled", "all", outcome, m, t)
    for rv in NAME:
        for bench in ("LiveCodeBench", "BigCodeBench"):
            s = d[(d.rv == rv) & (d.bench == bench)]
            coef(rows, "RQ1 own vs other, controlled", f"{NAME[rv]} {bench}", "loglines", fit("loglines ~ own + before + loglen + C(wr)", s, "ols"), "own")
    o = d[d.own == 0].dropna(subset=["tsim"]).copy()
    for v in ("tsim", "ssim"):
        o[v + "_z"] = (o[v] - o[v].mean()) / o[v].std()
        for outcome, kind in (("unch", "logit"), ("loglines", "ols")):
            coef(rows, "RQ1 similarity, others' drafts, controlled", "all", outcome,
                 fit(f"{outcome} ~ {v}_z + before + loglen + C(rv) + C(wr) + C(bench)", o, kind), f"{v}_z")
        for rv in NAME:
            for bench in ("LiveCodeBench", "BigCodeBench"):
                s = o[(o.rv == rv) & (o.bench == bench)]
                coef(rows, "RQ1 similarity, others' drafts, controlled", f"{NAME[rv]} {bench}", "loglines",
                     fit(f"loglines ~ {v}_z + before + loglen + C(wr)", s, "ols"), f"{v}_z")
    p = d[d.before == 1].assign(broke=lambda x: 1 - x.after)
    f = d[d.before == 0]
    coef(rows, "RQ3 edit size", "passing drafts", "broke", fit("broke ~ loglines + C(rv) + C(bench)", p, "logit"), "loglines")
    coef(rows, "RQ3 edit size", "failing drafts", "fixed", fit("after ~ loglines + C(rv) + C(bench)", f, "logit"), "loglines")
    coef(rows, "RQ3 repair, own vs other", "all failing drafts", "fixed", fit("after ~ own + loglen + C(rv) + C(wr) + C(bench)", f, "logit"), "own")
    return rows


def similarity(d):
    rows = []
    o = d[d.own == 0].dropna(subset=["tsim"])
    for rv in NAME:
        for bench in ("LiveCodeBench", "BigCodeBench"):
            s = o[(o.rv == rv) & (o.bench == bench)]
            for v, label in (("tsim", "text"), ("ssim", "structure (names hidden)")):
                rho, p = stats.spearmanr(s[v], s.lines)
                rows.append({"reviewer": NAME[rv], "benchmark": bench, "similarity": label, "n": len(s),
                             "mean_similarity": round(s[v].mean(), 3), "spearman_vs_lines": round(rho, 3), "p": p})
    return rows


def repair(d):
    rows = []
    f = d[d.before == 0]
    same = f[f.groupby(["rv", "prob"]).own.transform("max") == 1]
    same = same[same.groupby(["rv", "prob"]).own.transform("min") == 0]
    for name, s in (("all failing drafts", f), ("same problems (reviewer's own draft failed)", same)):
        for rv in ("all",) + tuple(NAME):
            g = s if rv == "all" else s[s.rv == rv]
            a, b = g[g.own == 1], g[g.own == 0]
            p = stats.fisher_exact([[a.after.sum(), len(a) - a.after.sum()], [b.after.sum(), len(b) - b.after.sum()]])[1]
            rows.append({"comparison": name, "reviewer": NAME.get(rv, "all"), "own_fixed": int(a.after.sum()), "own_failing": len(a),
                         "other_fixed": int(b.after.sum()), "other_failing": len(b), "fisher_p": p})
    ob = f[f.own == 0].dropna(subset=["rv_failed"])
    for k, g in ob.groupby("rv_failed"):
        rows.append({"comparison": f"others' failing drafts, reviewer {'failed' if k else 'solved'} the problem itself", "reviewer": "all",
                     "own_fixed": "", "own_failing": "", "other_fixed": int(g.after.sum()), "other_failing": len(g), "fisher_p": ""})
    return rows


def edit_bins(d):
    rows = []
    p, f = d[d.before == 1], d[d.before == 0]
    for lo, hi, label in ((0, 0, "0"), (1, 10, "1-10"), (11, 40, "11-40"), (41, 10 ** 9, "41+")):
        a, b = p[p.lines.between(lo, hi)], f[f.lines.between(lo, hi)]
        rows.append({"lines_changed": label, "passing": len(a), "broken": int((1 - a.after).sum()),
                     "broken_pct": round(100 * (1 - a.after).mean(), 1) if len(a) else 0,
                     "failing": len(b), "fixed": int(b.after.sum()), "fixed_pct": round(100 * b.after.mean(), 1) if len(b) else 0})
    return rows


def main():
    d = load()
    write("paper_own_vs_other.csv", own_vs_other(d))
    write("paper_controlled_models.csv", models(d))
    write("paper_similarity_spearman.csv", similarity(d))
    write("paper_repair_difficulty.csv", repair(d))
    write("paper_edit_size_bins.csv", edit_bins(d))


if __name__ == "__main__":
    main()
