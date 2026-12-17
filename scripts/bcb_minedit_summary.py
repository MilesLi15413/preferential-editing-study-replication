# Run:  PYTHONPATH=. .venv/bin/python scripts/bcb_minedit_summary.py
import csv
import glob
import json
import sys
from pathlib import Path

from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.regression60_classify_breaks import bcb_type

OUT = ROOT / "results/processed"
INV = {(r["writer"], r["problem_id"]): r["passed"] == "True"
       for r in csv.DictReader((OUT / "regression60_bcb_draft_inventory.csv").open())}
RUNS = (("original", "results/raw/regression60_bcb_reviews"), ("minimal edit", "results/raw/regression60_bcb_gpt_minedit"))


def load(path):
    out = {}
    for f in glob.glob(str(ROOT / path / "R_*/*.json")):
        r = json.loads(Path(f).read_text())
        e = r["extra"]
        if e["reviewer_family"] == "gpt55":
            out[(e["writer_family"], r["task_id"])] = r
    return out


def mcnemar(a, b):
    return binomtest(min(a, b), a + b).pvalue if a + b else 1.0


def write(name, rows):
    with (OUT / name).open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote results/processed/{name} ({len(rows)} rows)")


def main():
    data = {name: load(path) for name, path in RUNS}
    summary, breaks = [], []
    for name, d in data.items():
        for w in ("claude", "gpt55", "gemini", "all"):
            ks = [k for k in d if w == "all" or k[0] == w]
            pas = [k for k in ks if INV[k]]
            fal = [k for k in ks if not INV[k]]
            broke = [k for k in pas if not d[k]["passed"]]
            summary.append({"run": name, "writer": w, "reviews": len(ks),
                            "unchanged": sum(bool(d[k]["extra"].get("unchanged_exact")) for k in ks),
                            "unchanged_pct": round(100 * sum(bool(d[k]["extra"].get("unchanged_exact")) for k in ks) / len(ks), 1),
                            "mean_lines": round(sum(int(d[k]["extra"].get("diff_lines") or 0) for k in ks) / len(ks), 2),
                            "passing": len(pas), "broken": len(broke), "failing": len(fal),
                            "fixed": sum(bool(d[k]["passed"]) for k in fal)})
            if name == "minimal edit" and w == "all":
                for k in sorted(broke):
                    r = d[k]
                    breaks.append({"problem_id": k[1], "writer": k[0], "diff_lines": r["extra"].get("diff_lines"), "type": bcb_type(r),
                                   "also_broken_in_original": not data["original"][k]["passed"],
                                   "detail": r["extra"].get("bcb_grade", {}).get("detail", "")[:150].replace("\n", " ")})
    o, m = data["original"], data["minimal edit"]
    pas = [k for k in m if INV[k]]
    fal = [k for k in m if not INV[k]]
    a = sum(1 for k in pas if not o[k]["passed"] and m[k]["passed"])
    b = sum(1 for k in pas if o[k]["passed"] and not m[k]["passed"])
    c = sum(1 for k in fal if o[k]["passed"] and not m[k]["passed"])
    e = sum(1 for k in fal if not o[k]["passed"] and m[k]["passed"])
    summary.append({"run": "McNemar exact (passing drafts: broken only in original vs only in minimal edit)", "writer": "all", "reviews": a + b,
                    "unchanged": a, "unchanged_pct": b, "mean_lines": round(mcnemar(a, b), 4), "passing": "", "broken": "", "failing": "", "fixed": ""})
    summary.append({"run": "McNemar exact (failing drafts: fixed only in original vs only in minimal edit)", "writer": "all", "reviews": c + e,
                    "unchanged": c, "unchanged_pct": e, "mean_lines": round(mcnemar(c, e), 4), "passing": "", "broken": "", "failing": "", "fixed": ""})
    write("regression60_bcb_gpt_minedit_summary.csv", summary)
    write("regression60_bcb_gpt_minedit_breaks.csv", breaks)


if __name__ == "__main__":
    main()
