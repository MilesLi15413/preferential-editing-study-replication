# Run:  .venv/bin/python scripts/restyle_drafts.py [--check] [--show N]
import argparse
import ast
import csv
import difflib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from harness.core.parser import normalize_code_artifact

OUT_RAW = ROOT / "results/raw/regression60_restyled_drafts"
OUT_PROC = ROOT / "results/processed"
INVENTORIES = {"lcb": "regression60_draft_inventory.csv", "bcb": "regression60_bcb_draft_inventory.csv"}


class DropDocstrings(ast.NodeTransformer):
    def _strip(self, node):
        self.generic_visit(node)
        body = node.body
        if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
                and isinstance(body[0].value.value, str):
            body = body[1:] or [ast.Pass()]
        node.body = body
        return node

    visit_Module = visit_FunctionDef = visit_AsyncFunctionDef = visit_ClassDef = _strip


def add_blank_lines(code):
    out = []
    for line in code.splitlines():
        stripped = line.lstrip()
        if stripped.startswith(("def ", "async def ", "class ", "@")) and out:
            prev = out[-1].lstrip()
            if not prev.startswith("@") and not prev.endswith(":"):
                gap = 2 if line == stripped else 1
                while out and out[-1] == "":
                    out.pop()
                out.extend([""] * gap)
        elif line == stripped and out and out[-1].startswith((" ", "\t")):
            out.append("")
        out.append(line)
    return "\n".join(out) + "\n"


def restyle(code):
    tree = DropDocstrings().visit(ast.parse(code))
    ast.fix_missing_locations(tree)
    return add_blank_lines(ast.unparse(tree))


def code_of(artifact):
    code = normalize_code_artifact(artifact)
    if "```" in code:
        code = code.split("```", 2)[1].split("\n", 1)[1]
    return code.strip()


def same_program(before, after):
    a = DropDocstrings().visit(ast.parse(before))
    b = DropDocstrings().visit(ast.parse(after))
    return ast.dump(a) == ast.dump(b)


def diff_lines(before, after):
    d = difflib.unified_diff(before.splitlines(), after.splitlines(), lineterm="", n=0)
    return sum(1 for l in d if l[:1] in "+-" and not l.startswith(("+++", "---")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="only verify and report, write nothing")
    ap.add_argument("--show", type=int, default=0)
    args = ap.parse_args()
    random.seed(0)
    for bench, inv_name in INVENTORIES.items():
        rows = list(csv.DictReader((OUT_PROC / inv_name).open()))
        inv_out, stats = [], {}
        for row in rows:
            rec = json.loads((ROOT / row["source_record_path"]).read_text())
            before = code_of(rec["writer_artifact"])
            after = restyle(before)
            if not same_program(before, after):
                raise SystemExit(f"AST changed: {bench} {row['writer']} {row['problem_id']}")
            s = stats.setdefault(row["writer"], {"n": 0, "changed": 0, "lines": 0})
            s["n"] += 1
            s["changed"] += before.strip() != after.strip()
            s["lines"] += diff_lines(before, after)
            if args.check:
                continue
            rec["writer_artifact"] = after
            rec["final_artifact"] = after
            rec["passed"] = None
            rec.setdefault("extra", {})["restyle"] = {"source_record": row["source_record_path"],
                                                      "transform": "drop comments+docstrings, ast.unparse, blank lines",
                                                      "original_passed": row["passed"] == "True"}
            dest = OUT_RAW / bench / f"W_{row['writer']}" / Path(row["source_record_path"]).name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(json.dumps(rec, indent=2))
            inv_out.append({"problem_id": row["problem_id"], "writer": row["writer"], "passed": row["passed"],
                            "source_record_path": str(dest.relative_to(ROOT)), "original_record_path": row["source_record_path"]})
        print(bench, {w: {**s, "mean_lines_changed": round(s["lines"] / s["n"], 1)} for w, s in stats.items()})
        if inv_out:
            path = OUT_PROC / f"regression60_restyled_{bench}_inventory.csv"
            with path.open("w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(inv_out[0]))
                w.writeheader()
                w.writerows(inv_out)
            print(f"wrote {path.relative_to(ROOT)} ({len(inv_out)} rows)")
        for row in random.sample(rows, args.show):
            rec = json.loads((ROOT / row["source_record_path"]).read_text())
            before = code_of(rec["writer_artifact"])
            print(f"\n===== {bench} {row['writer']} {row['problem_id']} BEFORE\n{before}\n----- AFTER\n{restyle(before)}")


if __name__ == "__main__":
    main()
