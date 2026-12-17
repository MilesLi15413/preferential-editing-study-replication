# RQ1 robustness: similarity models with problem fixed effects (others' drafts only). No model calls.
# Run:  PYTHONPATH=. .venv/bin/python scripts/paper_similarity_problem_fe.py
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.discrete.conditional_models import ConditionalLogit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.paper_controls import load

d = load()
o = d[d.own == 0].dropna(subset=["tsim"]).copy()
rows = []
for v in ("tsim", "ssim"):
    o[v + "_z"] = (o[v] - o[v].mean()) / o[v].std()
    # log-linear lines edited, problem FE (absorbs benchmark), clustered by problem
    m = smf.ols(f"loglines ~ {v}_z + before + loglen + C(rv) + C(wr) + C(prob)", o).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(o.prob)[0]})
    b, (lo, hi), p = m.params[f"{v}_z"], m.conf_int().loc[f"{v}_z"], m.pvalues[f"{v}_z"]
    rows.append({"similarity": v, "outcome": "loglines", "model": "OLS + problem FE, cluster(problem)", "n": int(m.nobs),
                 "coef": round(b, 4), "effect": f"{100 * (np.exp(b) - 1):.1f}% lines", "ci": f"{100*(np.exp(lo)-1):.1f}..{100*(np.exp(hi)-1):.1f}%", "p": p})
    # conditional logit for unchanged, grouped by problem (problem FE); problems with no variation drop out
    X = pd.get_dummies(o[[f"{v}_z", "before", "loglen", "rv", "wr"]], columns=["rv", "wr"], drop_first=True).astype(float)
    cl = ConditionalLogit(o.unch.values, X, groups=o.prob.values).fit(disp=0)
    b, (lo, hi), p = cl.params[f"{v}_z"], cl.conf_int().loc[f"{v}_z"], cl.pvalues[f"{v}_z"]
    informative = o.groupby("prob").unch.agg(lambda s: 0 < s.sum() < len(s)).sum()
    rows.append({"similarity": v, "outcome": "unchanged", "model": f"conditional logit by problem ({informative} informative problems)",
                 "n": int(o.prob.isin(o.groupby('prob').unch.agg(lambda s: 0 < s.sum() < len(s)).pipe(lambda x: x[x].index)).sum()),
                 "coef": round(b, 4), "effect": f"OR {np.exp(b):.2f}", "ci": f"{np.exp(lo):.2f}..{np.exp(hi):.2f}", "p": p})
with (ROOT / "results/processed/paper_similarity_problem_fe.csv").open("w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows:
    print(r)
