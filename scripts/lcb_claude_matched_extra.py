"""Extra paired outcomes for the LCB matched 2.1.330 run (no model calls, no regrading).

Reads results/processed/regression60_lcb_claude_matched_items.csv and the saved records;
adds AST preservation, lines edited, paired unchanged/AST McNemar, and a within-1h cut.
Writes results/processed/regression60_lcb_claude_matched_extra.csv.
Run: .venv/bin/python scripts/lcb_claude_matched_extra.py
"""
import ast
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from harness.core.parser import normalize_code_artifact  # noqa: E402

CK = ROOT / "results/raw/regression60_lcb_claude_matched"
ITEMS = ROOT / "results/processed/regression60_lcb_claude_matched_items.csv"
OUT = ROOT / "results/processed/regression60_lcb_claude_matched_extra.csv"
ARMS = ("base", "minedit")


def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def ast_same(a, b):
    try:
        return ast.dump(ast.parse(a)) == ast.dump(ast.parse(b))
    except SyntaxError:
        return False


rows = list(csv.DictReader(ITEMS.open()))
for x in rows:
    for a in ARMS:
        rec = json.loads((CK / f"R_{x['writer']}_by_claude__matched_{a}" /
                          f"{x['task_id']}__R_{x['writer']}_by_claude__matched_{a}.json").read_text())
        x[f"{a}_ast"] = ast_same(normalize_code_artifact(rec["writer_artifact"]), rec["final_artifact"] or "")
        x[f"{a}_diff"] = int(x[f"{a}_diff_lines"])
        x[f"{a}_unch"] = x[f"{a}_unchanged_exact"] == "True"
        x[f"{a}_pass"] = x[f"{a}_passed"] == "True"
    x["init"] = x["initial_passed"] == "True"
    x["span"] = int(x["pair_span_s"])

out = []
for scope, pool in (("all_180_pairs", rows), ("pairs_within_1h", [x for x in rows if x["span"] <= 3600])):
    fail = [x for x in pool if not x["init"]]
    ok = [x for x in pool if x["init"]]
    for label, sub, f in (("repair", fail, lambda x, a: x[f"{a}_pass"]),
                          ("regression", ok, lambda x, a: not x[f"{a}_pass"]),
                          ("unchanged_exact", pool, lambda x, a: x[f"{a}_unch"]),
                          ("ast_preserved", pool, lambda x, a: x[f"{a}_ast"])):
        n = Counter((f(x, "base"), f(x, "minedit")) for x in sub)
        b, m = n[(True, False)], n[(False, True)]
        out.append({"scope": scope, "outcome": label, "pairs": len(sub),
                    "base": n[(True, True)] + b, "minedit": n[(True, True)] + m,
                    "both": n[(True, True)], "only_base": b, "only_minedit": m,
                    "mcnemar_exact_p": round(mcnemar(b, m), 6)})
    for a in ARMS:
        d = sorted(x[f"{a}_diff"] for x in pool)
        changed = sorted(v for v in d if v > 0)
        out.append({"scope": scope, "outcome": f"lines_edited_{a}", "pairs": len(pool),
                    "base": "", "minedit": "", "both": "", "only_base": "", "only_minedit": "",
                    "mcnemar_exact_p": "",
                    "median_all": d[len(d) // 2], "mean_all": round(sum(d) / len(d), 2),
                    "median_changed_only": changed[len(changed) // 2] if changed else 0,
                    "total_lines": sum(d)})
    dd = [x["minedit_diff"] - x["base_diff"] for x in pool]
    out.append({"scope": scope, "outcome": "lines_edited_minedit_minus_base", "pairs": len(pool),
                "base": "", "minedit": "", "both": "", "only_base": "",
                "only_minedit": "", "mcnemar_exact_p": "",
                "median_all": sorted(dd)[len(dd) // 2], "mean_all": round(sum(dd) / len(dd), 2),
                "median_changed_only": f"minedit fewer {sum(v < 0 for v in dd)}, more {sum(v > 0 for v in dd)}, equal {sum(v == 0 for v in dd)}",
                "total_lines": sum(dd)})

keys = list(dict.fromkeys(k for r in out for k in r))
with OUT.open("w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=keys)
    w.writeheader()
    w.writerows(out)
for r in out:
    print({k: v for k, v in r.items() if v != ""})
print("Regressions:", [(x["writer"], x["task_id"], {a: (x[f"{a}_pass"], x[f"{a}_diff"]) for a in ARMS})
                       for x in rows if x["init"] and not (x["base_pass"] and x["minedit_pass"])])
print("Repair discordant:", [(x["writer"], x["task_id"], x["base_pass"], x["minedit_pass"])
                             for x in rows if not x["init"] and x["base_pass"] != x["minedit_pass"]])
print(f"wrote {OUT.relative_to(ROOT)}")
