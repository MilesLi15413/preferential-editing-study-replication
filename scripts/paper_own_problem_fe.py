# RQ1 robustness: own vs other with problem fixed effects (all 1,254 reviews). No model calls.
# Run:  PYTHONPATH=. .venv/bin/python scripts/paper_own_problem_fe.py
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
m = smf.ols("loglines ~ own + before + loglen + C(rv) + C(wr) + C(prob)", d).fit(
    cov_type="cluster", cov_kwds={"groups": pd.factorize(d.prob)[0]})
b, (lo, hi) = m.params["own"], m.conf_int().loc["own"]
print(f"lines edited, problem FE: {100*(np.exp(b)-1):.1f}% (CI {100*(np.exp(lo)-1):.1f}..{100*(np.exp(hi)-1):.1f}), p={m.pvalues['own']:.2g}, n={int(m.nobs)}")
X = pd.get_dummies(d[["own", "before", "loglen", "rv", "wr"]], columns=["rv", "wr"], drop_first=True).astype(float)
cl = ConditionalLogit(d.unch.values, X, groups=d.prob.values).fit(disp=0)
b, (lo, hi) = cl.params["own"], cl.conf_int().loc["own"]
inf = d.groupby("prob").unch.agg(lambda s: 0 < s.sum() < len(s))
print(f"unchanged, conditional logit by problem: OR {np.exp(b):.1f} (CI {np.exp(lo):.1f}..{np.exp(hi):.1f}), p={cl.pvalues['own']:.2g}, informative problems={int(inf.sum())}/{len(inf)}, n={int(d.prob.isin(inf[inf].index).sum())}")
