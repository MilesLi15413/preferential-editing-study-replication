"""Matched Claude-only comparisons, all on Claude Code 2.1.330 (npm package, checksum pinned).

Three studies; each runs both arms of a pair on the same frozen draft, back to back,
with the same binary, claude-opus-4-7 at high effort, no tools/MCP/skills, an empty
working directory and a stripped environment. Only the named factor differs. Which arm
goes first is balanced within passing/failing drafts and fixed by a seeded plan.

  bcb_minedit   238 BigCodeBench drafts: original reviewer prompt vs minimal-edit prompt
  bcb_restyle   238 BigCodeBench drafts: original draft vs restyled draft, original prompt
  lcb_restyle   180 LiveCodeBench drafts: original draft vs restyled draft, original prompt
(The LiveCodeBench minimal-edit study is run_claude_matched_minedit_lcb.py.)

  P=.venv/bin/python; S=experiments/run_claude_matched_330.py; X=bcb_minedit
  $P $S $X dry-run                      # no model calls; writes plan.json
  caffeinate -i $P $S $X run --wait-on-limit   # launch / resume
  $P $S $X status                       # progress, incomplete pairs (no calls)
  PYTHONPATH=external/livecodebench $P $S lcb_restyle grade   # (bcb studies: Docker evaluator)
  $P $S $X analyze                      # tables from saved checkpoints (no calls)
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import math
import os
import random
import shlex
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.run_experiment import get_adapter, merge_configs  # noqa: E402
from experiments.run_regression60_reviews import (  # noqa: E402
    Draft, diff_line_count, load_drafts, sha256, whitespace_normalized)
from harness.benchmarks import bigcodebench as bcb  # noqa: E402
from harness.core.cli_runner import CLIRunner  # noqa: E402,F401
from harness.core.parser import normalize_code_artifact, parse_model_response  # noqa: E402
from harness.core.tracker import CostTracker, TaskRecord  # noqa: E402

PROCESSED = ROOT / "results/processed"
P = ROOT / "harness/prompts"
STUDIES = {
    "bcb_minedit": dict(
        benchmark="bigcodebench", inventory="regression60_bcb_draft_inventory.csv", factor="prompt",
        arms={"base": ("reviewer_bcb.txt", "orig"), "minedit": ("reviewer_bcb_minimal_edit.txt", "orig")}),
    "bcb_restyle": dict(
        benchmark="bigcodebench", inventory="regression60_restyled_bcb_inventory.csv", factor="draft",
        arms={"original": ("reviewer_bcb.txt", "orig"), "restyled": ("reviewer_bcb.txt", "restyled")}),
    "lcb_restyle": dict(
        benchmark="livecodebench", inventory="regression60_restyled_lcb_inventory.csv", factor="draft",
        arms={"original": ("reviewer_lcb.txt", "orig"), "restyled": ("reviewer_lcb.txt", "restyled")}),
}
if len(sys.argv) < 2 or sys.argv[1] not in STUDIES:
    raise SystemExit(__doc__)
STUDY = sys.argv.pop(1)
CFG = STUDIES[STUDY]
BENCH = CFG["benchmark"]
IS_BCB = BENCH == "bigcodebench"
INVENTORY = PROCESSED / CFG["inventory"]
PREFIX = f"regression60_{STUDY}_claude_matched_330"
CHECKPOINT = ROOT / "results/raw" / PREFIX
ARM_NAMES = list(CFG["arms"])
ARM_A, ARM_B = ARM_NAMES
TEMPLATES = {a: P / t for a, (t, _) in CFG["arms"].items()}
DRAFT_KIND = {a: k for a, (_, k) in CFG["arms"].items()}
LCB_CONFIG = "experiments/configs/three_model_conditions.yaml"
LCB_BENCH_CONFIG = "experiments/configs/livecodebench.yaml"

MODEL, EFFORT, VERSION = "claude-opus-4-7", "high", "2.1.330"
BINARY = Path.home() / ".local/share/claude-pinned/npm-2.1.330/ex/package/claude"
# @anthropic-ai/claude-code-darwin-arm64@2.1.330; tarball sha512 matched the npm registry.
BINARY_SHA256 = "f7c5093b9dd6560d08af28bc27b123fb55091deae3180ac39df199522da86815"
REVIEW_CWD = Path.home() / ".local/share/claude-pinned/review-cwd"
FLAGS = [
    "--model", MODEL, "--effort", EFFORT, "--print",
    "--output-format", "stream-json", "--verbose", "--no-session-persistence",
    "--safe-mode", "--setting-sources", "", "--tools", "",
    "--strict-mcp-config", "--mcp-config", '{"mcpServers":{}}',
    "--disable-slash-commands", "--no-chrome",
]
ENV_ALLOW = ("HOME", "USER", "LOGNAME", "PATH", "TMPDIR", "LANG", "SHELL")
ENV_SET = {"DISABLE_AUTOUPDATER": "1", "CLAUDE_CODE_MAX_OUTPUT_TOKENS": "200000"}
SEED = {"bcb_minedit": 20261207, "bcb_restyle": 20261208, "lcb_restyle": 20261209}[STUDY]
MAX_ATTEMPTS = 2
TIMEOUT_S = 30000
LIMIT_TEXT = ("usage limit", "hit your limit", "hit your session limit", "hit your weekly limit",
              "rate limit", "rate_limit", "overloaded", "too many requests")


class Stop(Exception):
    """Stop the whole run (configuration violation or paid capacity)."""


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def review_env() -> dict:
    env = {k: os.environ[k] for k in ENV_ALLOW if k in os.environ}
    env.update(ENV_SET)
    return env


def command(prompt: str) -> list:
    return [str(BINARY), *FLAGS, "--", prompt]


def append(name: str, row: dict) -> None:
    CHECKPOINT.mkdir(parents=True, exist_ok=True)
    with (CHECKPOINT / name).open("a") as fh:
        fh.write(json.dumps({"at": now(), **row}) + "\n")


def condition(draft: Draft, arm: str) -> str:
    return f"R_{draft.writer}_by_claude__matched330_{arm}"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ---------------------------------------------------------------- drafts and prompts
def load_arm_drafts() -> dict:
    """{(writer, task): {arm: Draft}}. Draft.passed is the pre-review grade (same for both arms)."""
    if CFG["factor"] == "prompt":
        base = load_drafts(INVENTORY, include_failing=True)
        out = {(d.writer, d.task_id): {a: d for a in ARM_NAMES} for d in base}
        if len(out) != len(base):
            raise SystemExit("Duplicate (writer, task) in inventory")
        known = set()
        for d in base:
            if d.record.passed is not None and bool(d.record.passed) != d.passed:
                known.add(d.source_path)
        return out
    rows = list(csv.DictReader(INVENTORY.open()))
    out = {}
    unknown = []
    for row in rows:
        rec = TaskRecord(**json.loads((ROOT / row["source_record_path"]).read_text()))
        org = TaskRecord(**json.loads((ROOT / row["original_record_path"]).read_text()))
        passed = row["passed"] == "True"
        rs = rec.extra["restyle"]
        if bool(rs["original_passed"]) != passed:
            raise SystemExit(f"Restyled/original pre-review grade differs: {row['source_record_path']}")
        if org.passed is not None and bool(org.passed) != passed:
            unknown.append(row["original_record_path"])  # paper-grade vs regrade; allowed list below
        if not (rec.writer_artifact or "").strip() or not (org.writer_artifact or "").strip():
            raise SystemExit(f"Empty draft: {row['source_record_path']}")
        arms = {}
        for a, kind in DRAFT_KIND.items():
            r, path = (rec, row["source_record_path"]) if kind == "restyled" else (org, row["original_record_path"])
            arms[a] = Draft(row["problem_id"], row["writer"], path, r, passed)
        out[(row["writer"], row["problem_id"])] = arms
    if len(out) != len(rows):
        raise SystemExit("Duplicate (writer, task) in inventory")
    # The only allowed paper-vs-regrade differences are the known GPT-5.5 LiveCodeBench drafts.
    if unknown and not (BENCH == "livecodebench" and all("B2_gpt55_solo" in u for u in unknown)):
        raise SystemExit(f"Unexpected original-record grade differences: {unknown[:5]}")
    return out


def prompts_for(drafts: dict) -> dict:
    templates = {a: p.read_text() for a, p in TEMPLATES.items()}
    if IS_BCB:
        tasks = bcb.load_tasks()
        render = lambda tid, tpl: bcb.render(tpl, tasks[tid])  # noqa: E731
    else:
        adapter = get_adapter("livecodebench", merge_configs(LCB_CONFIG, "livecodebench", LCB_BENCH_CONFIG))
        render = adapter.render_template
    rendered = {(d.task_id, a): render(d.task_id, templates[a]) for arms in drafts.values() for a, d in arms.items()}
    return {(k, a): rendered[(arms[a].task_id, a)].replace("{writer_output}", arms[a].record.writer_artifact)
            for k, arms in drafts.items() for a in ARM_NAMES}


def build_plan(drafts: dict, prompts: dict) -> dict:
    rng = random.Random(SEED)
    keys = sorted(drafts)
    rng.shuffle(keys)
    first = {}
    for stratum in (True, False):
        group = [k for k in keys if drafts[k][ARM_A].passed is stratum]
        arms = [ARM_A, ARM_B] * ((len(group) + 1) // 2)
        arms = arms[: len(group)]
        rng.shuffle(arms)
        first.update(zip(group, arms))
    pairs = []
    for i, k in enumerate(keys):
        d = drafts[k][ARM_A]
        pairs.append({
            "pair": i, "writer": d.writer, "task_id": d.task_id, "initial_passed": d.passed,
            "draft_sha256": {a: sha256(drafts[k][a].record.writer_artifact) for a in ARM_NAMES},
            "order": [first[k], ARM_B if first[k] == ARM_A else ARM_A],
            "prompt_sha256": {a: sha256(prompts[(k, a)]) for a in ARM_NAMES},
        })
    plan = {
        "study": STUDY, "seed": SEED, "model": MODEL, "effort": EFFORT, "cli_version": VERSION,
        "binary": str(BINARY), "binary_sha256": BINARY_SHA256, "flags": FLAGS,
        "env_allow": list(ENV_ALLOW), "env_set": ENV_SET, "cwd": str(REVIEW_CWD),
        "inventory_sha256": sha256(INVENTORY.read_text()),
        "template_sha256": {a: sha256(p.read_text()) for a, p in TEMPLATES.items()},
        "draft_kind": DRAFT_KIND, "pairs": pairs,
    }
    if IS_BCB:
        plan.update(grader_image=bcb.IMAGE, dataset_hash=bcb.DATASET_HASH,
                    grader_sha256=sha256((ROOT / "harness/benchmarks/bigcodebench.py").read_text()))
    else:
        plan["grader_sha256"] = {p: sha256((ROOT / p).read_text()) for p in (
            "analysis/evaluate_writer_artifacts.py", "analysis/lcb_eval_runner.py",
            "analysis/_lcb_eval_child.py", LCB_BENCH_CONFIG)}
    return plan


def load_plan(create: bool = False) -> tuple:
    drafts = load_arm_drafts()
    prompts = prompts_for(drafts)
    plan = build_plan(drafts, prompts)
    path = CHECKPOINT / "plan.json"
    if path.exists():
        if json.loads(path.read_text()) != plan:
            raise SystemExit(f"Inputs or configuration no longer match {path}; not continuing.")
    elif create:
        CHECKPOINT.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(plan, indent=1))
    else:
        raise SystemExit("No plan.json: run dry-run first.")
    return plan, drafts, prompts


def preflight() -> dict:
    """Local checks only; none of these calls a model."""
    if not BINARY.exists() or sha256_file(BINARY) != BINARY_SHA256:
        raise SystemExit(f"Pinned binary missing or changed: {BINARY}")
    REVIEW_CWD.mkdir(parents=True, exist_ok=True)
    if any(REVIEW_CWD.iterdir()):
        raise SystemExit(f"Review working directory is not empty: {REVIEW_CWD}")
    kw = dict(capture_output=True, text=True, env=review_env(), cwd=REVIEW_CWD, timeout=60)
    version = subprocess.run([str(BINARY), "--version"], **kw).stdout.strip()
    if not version.startswith(VERSION):
        raise SystemExit(f"CLI version {version!r}, expected {VERSION}")
    auth = json.loads(subprocess.run([str(BINARY), "auth", "status"], **kw).stdout)
    keep = {k: auth.get(k) for k in ("loggedIn", "authMethod", "apiProvider", "subscriptionType")}
    if keep != {"loggedIn": True, "authMethod": "claude.ai", "apiProvider": "firstParty",
                "subscriptionType": "pro"}:
        raise SystemExit(f"Not a Claude Pro subscription login: {keep}")
    return {"version": version, "auth": keep}


# ---------------------------------------------------------------- one call
def parse_stream(stdout: str) -> tuple:
    events = []
    for line in stdout.splitlines():
        if line.startswith("{"):
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    init = next((e for e in events if e.get("type") == "system" and e.get("subtype") == "init"), None)
    result = next((e for e in reversed(events) if e.get("type") == "result"), None)
    limits = [e.get("rate_limit_info") or {} for e in events if e.get("type") == "rate_limit_event"]
    return events, init, result, limits


def config_violations(events: list, init: dict, result: dict) -> list:
    bad = []
    if init is None:
        return ["no init event"]
    expected = {"tools": [], "mcp_servers": [], "skills": [], "apiKeySource": "none",
                "model": MODEL, "claude_code_version": VERSION}
    bad += [f"init {k}={init.get(k)!r}" for k, v in expected.items() if init.get(k) != v]
    for e in events:
        if e.get("type") == "assistant":
            content = (e.get("message") or {}).get("content") or []
            bad += ["tool_use block in reply" for b in content
                    if isinstance(b, dict) and "tool_use" in str(b.get("type"))]
    if result and not result.get("is_error"):
        used = sorted(result.get("modelUsage") or {})
        if used != [MODEL]:
            bad.append(f"models used {used}")
    return bad


def paid_capacity(limits: list) -> str:
    for info in limits:
        if info.get("isUsingOverage"):
            return "a call was served from extra usage (isUsingOverage)"
        if info.get("overageStatus") in ("allowed", "allowed_warning"):
            return f"extra usage is enabled on the account (overageStatus={info['overageStatus']})"
    return ""


def call(cell: dict, draft: Draft, arm: str, prompt: str, tracker: CostTracker, check: dict) -> str:
    """One attempt for one cell. Returns 'done', 'invalid' or 'limit:<resetsAt>'."""
    cond = condition(draft, arm)
    out_dir = str(CHECKPOINT / cond)
    previous = tracker.load_one(draft.task_id, cond, out_dir)
    attempt = int(previous.extra.get("attempts_total", 0)) + 1 if previous else 1
    src = draft.record
    started, t0 = now(), time.monotonic()
    timed_out, stdout, stderr, code = False, "", "", None
    try:
        p = subprocess.run(command(prompt), capture_output=True, text=True, timeout=TIMEOUT_S,
                           env=review_env(), cwd=REVIEW_CWD, stdin=subprocess.DEVNULL)
        stdout, stderr, code = p.stdout, p.stderr, p.returncode
    except subprocess.TimeoutExpired:
        timed_out = True
    duration, finished = time.monotonic() - t0, now()
    events, init, result, limits = parse_stream(stdout)
    failed = timed_out or code != 0 or result is None or bool(result.get("is_error"))
    log = {"task_id": draft.task_id, "writer": draft.writer, "arm": arm, "pair": cell["pair"],
           "attempt": attempt, "started_at": started, "finished_at": finished, "exit_code": code,
           "timed_out": timed_out, "rate_limit_info": limits}
    append("attempts.jsonl", {**log, "stdout": stdout, "stderr": stderr})

    violations = config_violations(events, init, result) if init or not failed else []
    if violations:
        append("events.jsonl", {**log, "event": "config_violation", "violations": violations})
        raise Stop(f"Configuration violation, output not accepted: {violations}")

    if failed and not timed_out:
        text = f"{(result or {}).get('result', '')} {stderr}".lower()
        rejected = [i for i in limits if i.get("status") == "rejected"]
        if rejected or any(s in text for s in LIMIT_TEXT) or (result or {}).get("api_error_status") in (429, 529):
            reset = max((i.get("resetsAt") or 0 for i in rejected or limits), default=0) if rejected else 0
            append("events.jsonl", {**log, "event": "usage_limit", "resets_at": reset,
                                    "message": text.strip()[:300]})
            return f"limit:{reset}"
        if any(s in text for s in ("not logged in", "authentication", "unauthorized", "/login")):
            raise Stop(f"Authentication problem: {text.strip()[:300]}")

    record = TaskRecord(
        task_id=draft.task_id, condition=cond, benchmark=BENCH,
        writer_model=src.writer_model, reviewer_model=MODEL, writer_effort=src.writer_effort,
        reviewer_effort=EFFORT, writer_cli=src.writer_cli, reviewer_cli="claude",
        writer_cli_version=src.writer_cli_version, writer_started_at=src.writer_started_at,
        writer_finished_at=src.writer_finished_at, writer_prompt_sha256=src.writer_prompt_sha256,
        writer_artifact=src.writer_artifact, writer_passed=draft.passed,
        reviewer_prompt_sha256=sha256(prompt),
    )
    record.reviewer_cli_version = check["version"]
    record.reviewer_started_at, record.reviewer_finished_at = started, finished
    record.reviewer_latency_s = duration
    record.reviewer_stdout, record.reviewer_stderr = stdout, stderr
    record.timed_out = timed_out
    record.cli_error = failed and not timed_out
    record.extra = {
        "study": PREFIX, "arm": arm, "pair": cell["pair"], "order_in_pair": cell["order"].index(arm) + 1,
        "source_record": draft.source_path, "writer_family": draft.writer, "reviewer_family": "claude",
        "author_label": "none", "template": str(TEMPLATES[arm].relative_to(ROOT)),
        "template_sha256": sha256(TEMPLATES[arm].read_text()), "draft_kind": DRAFT_KIND[arm],
        "draft_sha256": cell["draft_sha256"][arm], "attempts_total": attempt,
        "tool_config": {"flags": FLAGS, "env_set": ENV_SET, "cwd": str(REVIEW_CWD),
                        "binary_sha256": BINARY_SHA256,
                        "init_tools": (init or {}).get("tools"),
                        "init_mcp_servers": (init or {}).get("mcp_servers"),
                        "api_key_source": (init or {}).get("apiKeySource")},
        "rate_limit_info": limits,
        "api_retries": [e for e in events if e.get("subtype") == "api_retry"],
        "num_turns": (result or {}).get("num_turns"),
    }
    if not failed:
        parsed = parse_model_response(result.get("result", ""))
        usage = result.get("usage") or {}
        record.reviewer_input_tokens = int(usage.get("input_tokens") or 0)
        record.reviewer_output_tokens = int(usage.get("output_tokens") or 0)
        record.reviewer_cached_input_tokens = int(usage.get("cache_read_input_tokens") or 0)
        record.reviewer_cache_creation_input_tokens = int(usage.get("cache_creation_input_tokens") or 0)
        record.reviewer_cost_usd = result.get("total_cost_usd") or 0.0  # API-rate equivalent, not billed
        record.reviewer_artifact = record.final_artifact = parsed.artifact
        record.reviewer_parse_method = record.evaluated_parse_method = parsed.parse_method
        record.reviewer_has_solution_tag = record.evaluated_has_solution_tag = parsed.has_solution_tag
        record.evaluated_turn = "reviewer"
        record.parse_failed = parsed.parse_failed
        before = normalize_code_artifact(src.writer_artifact)
        after = normalize_code_artifact(parsed.artifact)
        record.extra.update({
            "final_artifact_sha256": sha256(after),
            "unchanged_exact": bool(after) and after == before,
            "unchanged_whitespace": bool(after) and whitespace_normalized(after) == whitespace_normalized(before),
            "diff_lines": diff_line_count(before, after),
        })
    tracker.finalize(record)
    tracker.save(record, out_dir)
    ok = tracker.record_is_complete(record)

    paid = paid_capacity(limits)
    if paid:
        append("events.jsonl", {**log, "event": "paid_capacity", "reason": paid})
        raise Stop(f"{paid}. Turn extra usage off in claude.ai settings before resuming.")
    return "done" if ok else "invalid"


def cell_state(tracker: CostTracker, draft: Draft, arm: str) -> str:
    cond = condition(draft, arm)
    rec = tracker.load_one(draft.task_id, cond, str(CHECKPOINT / cond))
    if rec is None:
        return "todo"
    if tracker.record_is_complete(rec):
        return "done"
    return "invalid_final" if rec.extra.get("attempts_total", 1) >= MAX_ATTEMPTS else "retry"


def pair_report(plan: dict, drafts: dict, tracker: CostTracker) -> tuple:
    states, incomplete, gaps = Counter(), [], []
    for c in plan["pairs"]:
        arms = drafts[(c["writer"], c["task_id"])]
        recs, st = {}, {}
        for a in ARM_NAMES:
            d = arms[a]
            st[a] = cell_state(tracker, d, a)
            states[st[a]] += 1
            if st[a] == "done":
                recs[a] = tracker.load_one(d.task_id, condition(d, a), str(CHECKPOINT / condition(d, a)))
        if len(recs) == 2:
            t = {a: datetime.fromisoformat(r.reviewer_started_at) for a, r in recs.items()}
            first, second = c["order"]
            gaps.append({"pair": c["pair"], "writer": c["writer"], "task_id": c["task_id"],
                         "gap_s": round((t[second] - datetime.fromisoformat(recs[first].reviewer_finished_at)).total_seconds()),
                         "ran_in_planned_order": t[first] <= t[second]})
        elif recs or any(s != "todo" for s in st.values()):
            age = {a: round((datetime.now(timezone.utc) - datetime.fromisoformat(r.reviewer_finished_at)).total_seconds())
                   for a, r in recs.items()}
            incomplete.append({"pair": c["pair"], "writer": c["writer"], "task_id": c["task_id"],
                               "states": st, "seconds_since_finished_call": age})
    return states, incomplete, gaps


def cmd_status(_args) -> None:
    plan, drafts, _ = load_plan()
    states, incomplete, gaps = pair_report(plan, drafts, CostTracker())
    print(f"[{STUDY}] Cells: {dict(states)} of {2 * len(plan['pairs'])}; complete pairs: {len(gaps)}")
    far = sorted((g for g in gaps if abs(g["gap_s"]) > 600), key=lambda g: -abs(g["gap_s"]))
    print(f"Complete pairs with calls more than 10 min apart: {len(far)}")
    for g in far:
        print("  ", g)
    print(f"Incomplete pairs (started): {len(incomplete)}")
    for i in incomplete:
        print("  ", i)


def cmd_dry_run(_args) -> None:
    plan, drafts, prompts = load_plan(create=True)
    check = preflight()
    states, _, _ = pair_report(plan, drafts, CostTracker())
    split = Counter(arms[ARM_A].passed for arms in drafts.values())
    print(f"[{STUDY}] Drafts: {len(drafts)} matched; initial passing {split[True]}, failing {split[False]}")
    print(f"By writer (writer, initially passed): "
          f"{dict(sorted(Counter((k[0], arms[ARM_A].passed) for k, arms in drafts.items()).items()))}")
    print(f"Planned cells: {2 * len(plan['pairs'])}; states: {dict(states)}")
    print(f"Seed {SEED}; first arm overall: {dict(Counter(c['order'][0] for c in plan['pairs']))}; "
          f"by (initially passed, first arm): {dict(Counter((c['initial_passed'], c['order'][0]) for c in plan['pairs']))}")
    print(f"Template hashes: {plan['template_sha256']}; draft kinds: {DRAFT_KIND}")
    hashes = [c["prompt_sha256"] for c in plan["pairs"]]
    print(f"Pairs with distinct rendered prompt hashes: {sum(h[ARM_A] != h[ARM_B] for h in hashes)}/{len(hashes)}")
    if CFG["factor"] == "prompt":
        import difflib
        a, b = (TEMPLATES[x].read_text().splitlines() for x in ARM_NAMES)
        print("Template diff:\n" + "\n".join(difflib.unified_diff(a, b, n=0, lineterm="")))
    else:
        print(f"Same template in both arms; drafts that differ between arms: "
              f"{sum(c['draft_sha256'][ARM_A] != c['draft_sha256'][ARM_B] for c in plan['pairs'])}/{len(plan['pairs'])}")
    print(f"CLI: {check['version']} at {BINARY} (sha256 {BINARY_SHA256})")
    print(f"Auth: {check['auth']}")
    print(f"Subprocess env names: {sorted(review_env())}; cwd {REVIEW_CWD} (empty)")
    print("Reviewer command:\n  " + shlex.join(command("<rendered prompt>")))
    print("First pairs: " + "; ".join(f"{c['writer']}/{c['task_id']} {'>'.join(c['order'])}" for c in plan["pairs"][:4]))
    print(f"Checkpoint: {CHECKPOINT}\nModel calls made: 0")


def cmd_run(args) -> None:
    plan, drafts, prompts = load_plan()
    check = preflight()
    tracker = CostTracker(str(ROOT / "experiments/configs/pricing.yaml"))
    lock = CHECKPOINT / "run.lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        pid = int(lock.read_text() or 0)
        try:
            os.kill(pid, 0)
        except (OSError, ValueError):
            lock.unlink()
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        else:
            raise SystemExit(f"Another run (pid {pid}) holds {lock}")
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    made = bad_in_a_row = 0
    try:
        append("events.jsonl", {"event": "run_start", **check})

        def started(c):
            arms = drafts[(c["writer"], c["task_id"])]
            return any(cell_state(tracker, arms[a], a) != "todo" for a in ARM_NAMES)
        for cell in sorted(plan["pairs"], key=lambda c: (not started(c), c["pair"])):
            key = (cell["writer"], cell["task_id"])
            for arm in cell["order"]:
                d = drafts[key][arm]
                while cell_state(tracker, d, arm) in ("todo", "retry"):
                    if args.limit and made >= args.limit:
                        raise SystemExit(f"Stopped after --limit {args.limit} calls.")
                    outcome = call(cell, d, arm, prompts[(key, arm)], tracker, check)
                    if outcome.startswith("limit:"):
                        reset = float(outcome.split(":", 1)[1])
                        _, incomplete, gaps = pair_report(plan, drafts, tracker)
                        print(f"Usage limit. Complete pairs {len(gaps)}/{len(plan['pairs'])}; "
                              f"incomplete: {incomplete}", flush=True)
                        if not args.wait_on_limit:
                            raise SystemExit("Paused. Resume with the same run command after the reset"
                                             + (f" ({datetime.fromtimestamp(reset).astimezone():%F %R %Z})." if reset else "."))
                        until = reset + 60 if reset > time.time() else time.time() + 900
                        print(f"Waiting until {datetime.fromtimestamp(until).astimezone():%F %R %Z}", flush=True)
                        while time.time() < until:
                            time.sleep(30)
                        continue
                    made += 1
                    print(f"  pair {cell['pair'] + 1}/{len(plan['pairs'])} {d.writer}/{d.task_id} {arm}: {outcome}", flush=True)
                    bad_in_a_row = bad_in_a_row + 1 if outcome == "invalid" else 0
                    if bad_in_a_row >= 3:
                        raise Stop("3 invalid calls in a row; check attempts.jsonl before resuming.")
        print("All cells attempted.")
    except Stop as exc:
        raise SystemExit(f"HARD STOP: {exc}")
    finally:
        lock.unlink(missing_ok=True)
        print(f"Calls completed this session: {made}")


# ---------------------------------------------------------------- grading and analysis
def cmd_grade(args) -> None:
    plan, drafts, _ = load_plan()
    tracker = CostTracker()
    pending = []
    for c in plan["pairs"]:
        for a in ARM_NAMES:
            d = drafts[(c["writer"], c["task_id"])][a]
            out_dir = str(CHECKPOINT / condition(d, a))
            r = tracker.load_one(d.task_id, condition(d, a), out_dir)
            if r and tracker.record_is_complete(r) and r.passed is None:
                pending.append((r, out_dir))
    if args.check_only or not pending:
        print(f"Pending to grade: {len(pending)}")
        return
    if IS_BCB:
        counts = bcb.grade_records([r for r, _ in pending], PREFIX)  # both arms in the same evaluator runs
        for r, out_dir in pending:
            tracker.save(r, out_dir)
        print(f"Graded: {counts}")
        return
    from analysis.evaluate_writer_artifacts import _score_chunk
    counts = {"scored": 0, "errors": 0}
    by_dir = {}
    for r, out_dir in pending:
        by_dir.setdefault(out_dir, []).append(r)
    for out_dir, recs in sorted(by_dir.items()):  # one batch per condition, as the paper's grading
        results, errors = _score_chunk([(r, r.final_artifact) for r in recs], LCB_CONFIG, LCB_BENCH_CONFIG,
                                       chunk_timeout_s=1800, record_timeout_s=300, label=Path(out_dir).name)
        for r in recs:
            if r.task_id in results:
                r.passed = results[r.task_id]
                r.extra.pop("eval_error", None)
                counts["scored"] += 1
            else:
                r.extra["eval_error"] = errors.get(r.task_id, "unscored")
                counts["errors"] += 1
            tracker.save(r, out_dir)
    print(f"Graded: {counts}")


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def ast_same(before: str, after: str):
    try:
        return ast.dump(ast.parse(before)) == ast.dump(ast.parse(after))
    except SyntaxError:
        return ""


def write_csv(name: str, rows: list) -> None:
    path = PROCESSED / f"{PREFIX}_{name}.csv"
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path.relative_to(ROOT)}")


def cmd_analyze(_args) -> None:
    plan, drafts, _ = load_plan()
    tracker = CostTracker()
    items = []
    for c in plan["pairs"]:
        key = (c["writer"], c["task_id"])
        row = {"pair": c["pair"], "writer": c["writer"], "task_id": c["task_id"],
               "initial_passed": c["initial_passed"], "first_arm": c["order"][0]}
        times = {}
        for a in ARM_NAMES:
            d = drafts[key][a]
            r = tracker.load_one(d.task_id, condition(d, a), str(CHECKPOINT / condition(d, a)))
            state = cell_state(tracker, d, a)
            valid = state == "done" and r.passed is not None
            row[f"{a}_state"] = "graded" if valid else ("ungraded" if state == "done" else state)
            row[f"{a}_passed"] = r.passed if valid else ""
            for f in ("unchanged_exact", "unchanged_whitespace", "diff_lines"):
                row[f"{a}_{f}"] = r.extra.get(f) if valid else ""
            row[f"{a}_ast_same"] = ast_same(normalize_code_artifact(d.record.writer_artifact),
                                            r.final_artifact or "") if valid else ""
            row[f"{a}_attempts"] = r.extra.get("attempts_total") if r else 0
            row[f"{a}_started_at"] = r.reviewer_started_at if r else ""
            row[f"{a}_finished_at"] = r.reviewer_finished_at if r else ""
            row[f"{a}_prompt_sha256"] = c["prompt_sha256"][a]
            if state == "done":
                times[a] = r
        gap = span = ""
        if len(times) == 2:
            first, second = c["order"]
            gap = round((datetime.fromisoformat(times[second].reviewer_started_at)
                         - datetime.fromisoformat(times[first].reviewer_finished_at)).total_seconds())
            span = round((datetime.fromisoformat(times[second].reviewer_finished_at)
                          - datetime.fromisoformat(times[first].reviewer_started_at)).total_seconds())
        row["gap_s"], row["pair_span_s"] = gap, span
        items.append(row)
    write_csv("items", items)

    def graded(x):
        return x[f"{ARM_A}_state"] == x[f"{ARM_B}_state"] == "graded"
    both = [x for x in items if graded(x)]
    near = [x for x in both if x["pair_span_s"] != "" and x["pair_span_s"] <= 3600]
    summary = []
    for scope, pool in (("all_valid_cells", None), ("complete_pairs", both), ("pairs_within_1h", near)):
        for a in ARM_NAMES:
            rows = pool if pool is not None else [x for x in items if x[f"{a}_state"] == "graded"]
            fail = [x for x in rows if not x["initial_passed"]]
            ok = [x for x in rows if x["initial_passed"]]
            diffs = sorted(x[f"{a}_diff_lines"] for x in rows)
            summary.append({
                "scope": scope, "arm": a, "valid": len(rows),
                "repairs": sum(x[f"{a}_passed"] for x in fail), "initially_failing": len(fail),
                "regressions": sum(not x[f"{a}_passed"] for x in ok), "initially_passing": len(ok),
                "final_passes": sum(x[f"{a}_passed"] for x in rows),
                "unchanged_exact": sum(bool(x[f"{a}_unchanged_exact"]) for x in rows),
                "unchanged_whitespace": sum(bool(x[f"{a}_unchanged_whitespace"]) for x in rows),
                "ast_preserved": sum(x[f"{a}_ast_same"] is True for x in rows),
                "median_diff_lines": diffs[len(diffs) // 2] if diffs else "",
                "mean_diff_lines": round(sum(diffs) / len(diffs), 2) if diffs else "",
            })
    write_csv("summary", summary)

    def paired(rows, getter, label, event=True):
        n = Counter((getter(x, ARM_A) is event, getter(x, ARM_B) is event) for x in rows)
        b, m = n[(True, False)], n[(False, True)]
        return {"outcome": label, "complete_pairs": len(rows), "both": n[(True, True)],
                f"only_{ARM_A}": b, f"only_{ARM_B}": m, "neither": n[(False, False)],
                f"{ARM_A}_count": n[(True, True)] + b, f"{ARM_B}_count": n[(True, True)] + m,
                f"difference_{ARM_B}_minus_{ARM_A}": m - b,
                "difference_pp": round(100 * (m - b) / len(rows), 2) if rows else "",
                "mcnemar_exact_p": mcnemar_exact(b, m) if rows else ""}
    tests = []
    for scope, pool in (("complete_pairs", both), ("pairs_within_1h", near)):
        failing = [x for x in pool if not x["initial_passed"]]
        passing = [x for x in pool if x["initial_passed"]]
        for t in (paired(failing, lambda x, a: x[f"{a}_passed"] is True, "repair"),
                  paired(passing, lambda x, a: x[f"{a}_passed"] is False, "regression"),
                  paired(pool, lambda x, a: bool(x[f"{a}_unchanged_exact"]), "unchanged_exact"),
                  paired(pool, lambda x, a: x[f"{a}_ast_same"] is True, "ast_preserved")):
            tests.append({"scope": scope, **t})
    write_csv("mcnemar", tests)
    diffs = [(x[f"{ARM_B}_diff_lines"] - x[f"{ARM_A}_diff_lines"]) for x in both]
    if diffs:
        diffs.sort()
        print(f"Lines edited, {ARM_B} minus {ARM_A} (complete pairs): median {diffs[len(diffs) // 2]}, "
              f"mean {sum(diffs) / len(diffs):.2f}; {ARM_B} fewer in {sum(d < 0 for d in diffs)}, "
              f"more in {sum(d > 0 for d in diffs)}")
    for table in (summary, tests):
        for row in table:
            print(row)
    bad = [x for x in items if not graded(x)]
    print(f"Pairs not complete and graded: {len(bad)}")
    for x in bad:
        print(f"  pair {x['pair']} {x['writer']}/{x['task_id']}: {ARM_A}={x[f'{ARM_A}_state']} {ARM_B}={x[f'{ARM_B}_state']}")
    print("Pairs whose two calls spanned more than 10 min: "
          + str([(x["pair"], x["writer"], x["task_id"], x["pair_span_s"]) for x in both if x["pair_span_s"] > 600]))


def main() -> None:
    ap = argparse.ArgumentParser(prog=f"run_claude_matched_330.py {STUDY}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("dry-run")
    run = sub.add_parser("run")
    run.add_argument("--wait-on-limit", action="store_true")
    run.add_argument("--limit", type=int, default=0, help="stop after N completed calls")
    sub.add_parser("status")
    grade = sub.add_parser("grade")
    grade.add_argument("--check-only", action="store_true")
    sub.add_parser("analyze")
    args = ap.parse_args()
    {"dry-run": cmd_dry_run, "run": cmd_run, "status": cmd_status,
     "grade": cmd_grade, "analyze": cmd_analyze}[args.cmd](args)


if __name__ == "__main__":
    main()
