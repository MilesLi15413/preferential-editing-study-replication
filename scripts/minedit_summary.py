# Run:  PYTHONPATH=.:external/livecodebench .venv/bin/python scripts/minedit_summary.py --benchmark lcb --reviewer claude
import argparse
import csv
import glob
import json
import os
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.regression60_classify_breaks import CODES, WALL_S, bcb_type

OUT = ROOT / "results/processed"
BENCH = {
    "lcb": ("regression60_draft_inventory.csv", "results/raw/regression60_reviews",
            {"claude": "results/raw/regression60_claude_minedit", "gpt55": "results/raw/regression60_gpt_minedit"}),
    "bcb": ("regression60_bcb_draft_inventory.csv", "results/raw/regression60_bcb_reviews",
            {"claude": "results/raw/regression60_bcb_claude_minedit", "gpt55": "results/raw/regression60_bcb_gpt_minedit"}),
}


def load(path, reviewer):
    out = {}
    for f in glob.glob(str(ROOT / path / "R_*/*.json")):
        r = json.loads(Path(f).read_text())
        e = r["extra"]
        if e["reviewer_family"] == reviewer:
            out[(e["writer_family"], r["task_id"])] = r
    return out


def lcb_type(r):
    with tempfile.TemporaryDirectory() as td:
        inp, outp = Path(td) / "in.json", Path(td) / "out.json"
        inp.write_text(json.dumps([{"key": 0, "task_id": r["task_id"], "code": r["final_artifact"]}]))
        proc = subprocess.Popen([sys.executable, str(ROOT / "scripts/regression60_classify_breaks.py"), "--child", str(inp), str(outp)],
                                cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        try:
            proc.wait(timeout=WALL_S)
            o = json.loads(outp.read_text())[0]
            return CODES.get(o["error_code"], f"other ({o['error_code']})"), (o["error_message"] + " " + o["error"]).strip()[:150]
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            return "too slow", f"did not finish the hidden tests in {WALL_S}s"


def mcnemar(a, b):
    return binomtest(min(a, b), a + b).pvalue if a + b else 1.0


def write(name, rows):
    with (OUT / name).open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote results/processed/{name} ({len(rows)} rows)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", choices=list(BENCH), required=True)
    ap.add_argument("--reviewer", choices=["claude", "gpt55"], required=True)
    args = ap.parse_args()
    inv_file, orig_path, me_paths = BENCH[args.benchmark]
    inv = {(r["writer"], r["problem_id"]): r["passed"] == "True" for r in csv.DictReader((OUT / inv_file).open())}
    data = {"original": load(orig_path, args.reviewer), "minimal edit": load(me_paths[args.reviewer], args.reviewer)}
    o, m = data["original"], data["minimal edit"]
    missing = [k for k in m if k not in o or m[k]["passed"] is None or o[k]["passed"] is None]
    if missing or len(m) != len(inv):
        raise SystemExit(f"incomplete: {len(m)} minimal-edit reviews for {len(inv)} drafts, {len(missing)} ungraded/unmatched")
    summary, breaks = [], []
    for name, d in data.items():
        for w in ("claude", "gpt55", "gemini", "all"):
            ks = [k for k in m if w == "all" or k[0] == w]
            pas = [k for k in ks if inv[k]]
            fal = [k for k in ks if not inv[k]]
            broke = [k for k in pas if not d[k]["passed"]]
            unch = sum(bool(d[k]["extra"].get("unchanged_exact")) for k in ks)
            summary.append({"run": name, "writer": w, "reviews": len(ks), "unchanged": unch,
                            "unchanged_pct": round(100 * unch / len(ks), 1),
                            "mean_lines": round(sum(int(d[k]["extra"].get("diff_lines") or 0) for k in ks) / len(ks), 2),
                            "passing": len(pas), "broken": len(broke), "failing": len(fal),
                            "fixed": sum(bool(d[k]["passed"]) for k in fal),
                            "pass_rate_before": round(100 * len(pas) / len(ks), 1),
                            "pass_rate_after": round(100 * sum(bool(d[k]["passed"]) for k in ks) / len(ks), 1)})
            if name == "minimal edit" and w == "all":
                for k in sorted(broke):
                    r = d[k]
                    t, detail = (bcb_type(r), r["extra"].get("bcb_grade", {}).get("detail", "")[:150].replace("\n", " ")) \
                        if args.benchmark == "bcb" else lcb_type(r)
                    breaks.append({"problem_id": k[1], "writer": k[0], "diff_lines": r["extra"].get("diff_lines"), "type": t,
                                   "also_broken_in_original": not o[k]["passed"], "detail": detail})
    pas = [k for k in m if inv[k]]
    fal = [k for k in m if not inv[k]]
    a = sum(1 for k in pas if not o[k]["passed"] and m[k]["passed"])
    b = sum(1 for k in pas if o[k]["passed"] and not m[k]["passed"])
    c = sum(1 for k in fal if o[k]["passed"] and not m[k]["passed"])
    e = sum(1 for k in fal if not o[k]["passed"] and m[k]["passed"])
    tests = [{"test": "passing drafts: broken only in original vs only in minimal edit", "only_original": a, "only_minimal_edit": b, "p_exact": round(mcnemar(a, b), 4)},
             {"test": "failing drafts: fixed only in original vs only in minimal edit", "only_original": c, "only_minimal_edit": e, "p_exact": round(mcnemar(c, e), 4)}]
    stem = f"regression60_{args.benchmark}_{args.reviewer}_minedit"
    write(f"{stem}_summary.csv", summary)
    write(f"{stem}_mcnemar.csv", tests)
    if breaks:
        write(f"{stem}_breaks.csv", breaks)
    else:
        print("no breaks under minimal edit")
    for row in summary:
        print({k: row[k] for k in ("run", "writer", "unchanged_pct", "mean_lines", "broken", "passing", "fixed", "failing", "pass_rate_before", "pass_rate_after")})
    print(tests)
    for b_ in breaks:
        print(b_)


if __name__ == "__main__":
    main()
