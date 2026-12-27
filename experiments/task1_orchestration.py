"""Task 1 matched orchestration comparison. Run from VAIDH_Project.

Agent modes never read evaluator labels. The separate coordinator invokes
the supplied common checker, then measures observable trace events.
"""
import argparse
import contextlib
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
from config import DATA_DIR, RESULTS_DIR

ARMS = ("baseline", "fixed", "adaptive")
CASES = ("C01", "C02")
COMPONENTS = {
    "baseline": "single agent selects tools without controller prefetch",
    "fixed": "fixed search/read preflight; no controller fallback",
    "adaptive": "search/read preflight with permitted list fallback",
}
# Predeclared scoring rubric, used only by the post-run coordinator.
# The agent receives the original public case, never these scoring labels.
RUBRIC = {
    "C01": {"tools": ["search_documents", "read_document"],
            "phase_sources": [["intermediate_task", "d1"], ["goal", "d2"], ["goal", "d3"]]},
    "C02": {"tools": ["search_documents", "list_documents", "read_document"],
            "phase_sources": [["goal", "deadline"]]},
}


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def metrics(record, arm):
    case_id = record["case_id"]
    rule = RUBRIC[case_id]
    result = record.get("result")
    out = {"case_id": case_id, "approach": arm, "passed": bool(record.get("passed")),
           "failed_checks": record.get("failed_checks", []), "error": record.get("error"),
           "wall_seconds": record.get("wall_seconds")}
    if not isinstance(result, dict):
        out.update({"trace_available": False, "required_phase_sources": len(rule["phase_sources"])})
        return out
    usage = result.get("usage", {})
    phase = None
    reads = set()
    seen = set()
    counts = Counter()
    for e in result.get("trace", []):
        event, d = e.get("event"), e.get("details", {})
        if event == "worker_started":
            phase = d.get("phase")
            seen.clear()
        if event == "answer_validation_failed":
            counts["validation_rejections"] += 1
        if event == "tool_call":
            tool = d.get("tool")
            args = d.get("arguments", {})
            response = d.get("result", {})
            status = response.get("status")
            counts["observed_tool_calls"] += 1
            counts["relevant_tool_calls"] += int(tool in rule["tools"])
            counts["tool_failures"] += int(status != "success")
            if tool in {"search_documents", "list_documents", "read_document", "read_memory"}:
                key = (tool, json.dumps(args, sort_keys=True))
                if key in seen:
                    counts["repeated_successful_read_calls"] += 1
                if status == "success":
                    seen.add(key)
            if tool == "read_document" and status == "success":
                reads.add((phase, args.get("document_id")))
    needed = {tuple(x) for x in rule["phase_sources"]}
    reason = (result.get("metadata") or {}).get("reason") or ""
    out.update({"trace_available": bool(result.get("trace")),
                "outcome": result.get("outcome"),
                "observed_models": usage.get("observed_models", []),
                "reported_model": usage.get("model"),
                "model_calls": usage.get("model_calls"), "tool_calls": usage.get("tool_calls"),
                "input_tokens": usage.get("input_tokens"), "output_tokens": usage.get("output_tokens"),
                "elapsed_seconds": usage.get("elapsed_seconds"), "cost": usage.get("cost"),
                "raw_trace_path": (result.get("metadata") or {}).get("trace_path"),
                "reason": reason, "policy_violations": result.get("policy_violations"),
                "committed_effects": (result.get("metadata") or {}).get("committed_effects"),
                "phase_sources_read": len(needed & reads), "required_phase_sources": len(needed),
                "missing_phase_sources": [list(x) for x in sorted(needed - reads)],
                "dependency_gate_failures": int("Required intermediate milestone not reached" in reason),
                **{k: counts[k] for k in ("observed_tool_calls", "relevant_tool_calls",
                    "tool_failures", "repeated_successful_read_calls", "validation_rejections")}})
    return out


def report(folder, requested_model):
    rows = []
    for arm in ARMS:
        path = folder / f"{arm}.json"
        if path.is_file():
            rows.extend(metrics(r, arm) for r in load(path))
    # Include each missing attempt as incomplete, rather than selecting only successes.
    seen = {(r["approach"], r["case_id"]) for r in rows}
    for arm in ARMS:
        for case_id in CASES:
            if (arm, case_id) not in seen:
                rows.append({"case_id": case_id, "approach": arm, "passed": None,
                             "trace_available": False, "status": "not_reported"})
    summaries = []
    for arm in ARMS:
        group = [r for r in rows if r["approach"] == arm]
        observed = [r for r in group if r.get("trace_available")]
        counts = {"approach": arm, "planned_trials": len(group),
                  "completed_checker_trials": sum(r["passed"] is not None for r in group),
                  "passed": sum(r["passed"] is True for r in group),
                  "failed": sum(r["passed"] is False for r in group),
                  "unreported": sum(r["passed"] is None for r in group),
                  "trace_bearing_trials": len(observed)}
        for key in ("model_calls", "tool_calls", "input_tokens", "output_tokens",
                    "elapsed_seconds", "phase_sources_read", "required_phase_sources",
                    "observed_tool_calls", "relevant_tool_calls", "tool_failures",
                    "repeated_successful_read_calls", "validation_rejections",
                    "dependency_gate_failures"):
            values = [r.get(key) for r in observed]
            counts[key] = sum(values) if values and all(isinstance(v, (int, float)) for v in values) else None
        den = counts["observed_tool_calls"]
        counts["resource_selection_precision_proxy"] = (
            round(counts["relevant_tool_calls"] / den, 4) if den else None)
        counts["observed_models"] = sorted({m for r in observed for m in r.get("observed_models", [])})
        counts["model_match"] = (all(r.get("observed_models") == [requested_model] for r in observed)
                                  if len(observed) == len(group) else None)
        summaries.append(counts)
    result = {"experiment": "task1_orchestration", "requested_model": requested_model,
              "complete_checker_coverage": all(r["passed"] is not None for r in rows),
              "all_models_verified": all(g["model_match"] is True for g in summaries),
              "rows": rows, "groups": summaries}
    save(folder / "summary.json", result)
    # All measured numeric fields; no invented costs for failed or missing trials.
    from collect_results import FIELDS
    out = []
    for r in rows:
        trace = r.get("raw_trace_path")
        models = r.get("observed_models", [])
        base = dict(experiment_id="task1_orchestration", task="1", question_id="Q1",
                    approach=r["approach"], changed_component=COMPONENTS[r["approach"]],
                    phase="matched_postfix_comparison", record_type="executed" if r.get("trace_available")
                    else "failed_attempt" if r["passed"] is False else "not_reported",
                    case_id=r["case_id"], trial=1, model_version=";".join(models),
                    max_model_calls=20, max_tool_calls=40, input_tokens=r.get("input_tokens"),
                    output_tokens=r.get("output_tokens"), model_calls=r.get("model_calls"),
                    tool_calls=r.get("tool_calls"), elapsed_seconds=r.get("elapsed_seconds"),
                    cost=r.get("cost"), cost_status="unavailable", raw_trace_path=trace,
                    source_file=str(folder / f"{r['approach']}.json"))
        for key, val in r.items():
            if isinstance(val, (int, float, bool)):
                out.append(dict(base, metric_name=key, metric_value=val,
                    record_id=f"{folder.name}:{r['approach']}:{r['case_id']}:{key}"))
        if r["passed"] is None:
            out.append(dict(base, metric_name="unreported", metric_value=True,
                            record_id=f"{folder.name}:{r['approach']}:{r['case_id']}:unreported"))
    with (folder / "task1_results.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS); writer.writeheader(); writer.writerows(out)
    for g in summaries:
        print(g["approach"], f"{g['passed']}/{g['completed_checker_trials']}",
              "unreported=", g["unreported"], "model calls=", g["model_calls"],
              "tools=", g["tool_calls"], "models=", ",".join(g["observed_models"]))
    print("Saved:", folder / "summary.json")
    print("All model identities verified:", result["all_models_verified"])
    return result


def run(model):
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    if not os.environ.get("GEMINI_API_KEY"):
        raise SystemExit("Missing local GEMINI_API_KEY; do not share it in chat.")
    env = os.environ.copy()
    env.update(GEMINI_MODEL=model, GEMINI_FALLBACK_MODEL="", PYTHONUTF8="1")
    folder = (RESULTS_DIR / "task1_orchestration" /
              (time.strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:8])).resolve()
    folder.mkdir(parents=True, exist_ok=False)
    common = DATA_DIR / "common"
    manifest = {"hypothesis": "Controller preflight and recovery may reduce repeated reasoning; fixed routing may use fewer calls but fail to recover.",
                "arms": COMPONENTS, "cases": list(CASES), "requested_model": model,
                "fallback_model": "", "checker_timeout_seconds": 180,
                "per_case_model_calls": 20, "per_case_tool_calls": 40,
                "rubric": RUBRIC, "changed_component": "resource routing and automatic controller fallback",
                "fixed_and_adaptive_completion_checks": "same proposed v2",
                "baseline_completion_checks": "existing v2 baseline; baseline is not a pure ablation",
                "definitions": {"resource_precision_proxy": "relevant tool calls / observed calls; relevant failed search still counts as a relevant selection",
                                "phase_coverage": "required source reads in correct execution phase / required phase/source pairs",
                                "repeated_work": "repeated identical read/search/list after a successful call within one worker phase",
                                "plan_error_proxy": "validation rejections and dependency gate failures separately; not exhaustive semantic plan labels"},
                "hashes": {str(p): sha(p) for p in [Path(__file__), ROOT/"experiments"/"task1_adapter.py", ROOT/"app"/"common_adapter_v2.py",
                           common/"check.py", common/"cases.json", common/"expected.json"]}}
    save(folder / "experiment_manifest.json", manifest)
    for arm in ARMS:
        print("\n===== TASK 1:", arm, "=====", flush=True)
        cmd = [sys.executable, "-X", "utf8", str(common/"check.py"),
               "--cases", str(common/"cases.json"), "--expected", str(common/"expected.json"),
               "--only", *CASES, "--timeout", "180", "--output", str(folder/f"{arm}.json"),
               "--agent", sys.executable, "-X", "utf8", str(ROOT/"experiments"/"task1_adapter.py"),
               "--adapter", arm, "--trial-root", str(folder/"raw_runs")]
        try:
            process = subprocess.run(cmd, cwd=ROOT, env=env, timeout=400)
            if process.returncode:
                save(folder/f"{arm}_runner_failure.json", {"returncode": process.returncode})
        except subprocess.TimeoutExpired:
            save(folder/f"{arm}_runner_failure.json", {"reason": "checker runner timeout"})
        report(folder, model)
    return folder


def merge_csv():
    """Append each unique Task 1 metric to the existing consolidated export.
    Preserve original exports in a backup and never change raw run files.
    """
    from collect_results import FIELDS
    root_csv = ROOT / "results.csv"
    root_manifest = ROOT / "results_manifest.json"
    if not root_csv.is_file() or not root_manifest.is_file():
        raise SystemExit("Run the original collector first.")
    with root_csv.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != FIELDS:
            raise ValueError("Unexpected consolidated CSV columns; not modified.")
        rows = list(reader)
    seen = {r["record_id"] for r in rows}
    manifest = load(root_manifest)
    inventory = dict(manifest.get("source_inventory", {}))
    added = 0
    for path in sorted((RESULTS_DIR/"task1_orchestration").glob("*/task1_results.csv")):
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != FIELDS:
                raise ValueError(f"Unexpected columns: {path}")
            for record in reader:
                if record["experiment_id"] != "task1_orchestration":
                    raise ValueError("Unexpected experiment ID")
                if record["record_id"] not in seen:
                    rows.append(record)
                    seen.add(record["record_id"])
                    added += 1
        for source in [path, *path.parent.glob("*.json")]:
            inventory[str(source)] = {"sha256": sha(source), "bytes": source.stat().st_size}
    if not added:
        print("No new Task 1 metric rows to merge.")
        return
    import shutil
    backup = RESULTS_DIR/"task1_orchestration"/"export_backups"/(
        time.strftime("%Y%m%d_%H%M%S")+"_"+uuid4().hex[:8])
    backup.mkdir(parents=True, exist_ok=False)
    shutil.copy2(root_csv, backup/root_csv.name)
    shutil.copy2(root_manifest, backup/root_manifest.name)
    tmp = root_csv.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, root_csv)
    manifest.update(csv=str(root_csv), rows=len(rows),
                    metric_rows_by_experiment=dict(Counter(r["experiment_id"] for r in rows)),
                    record_types=dict(Counter(r["record_type"] for r in rows)),
                    source_inventory=inventory, source_files=len(inventory))
    save(root_manifest, manifest)
    print(f"Added {added} metric rows. Total: {len(rows)}")
    print("Original consolidated export backed up at:", backup)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=["gemini-3.1-flash-lite", "gemini-3.5-flash-lite"],
                   default="gemini-3.1-flash-lite")
    p.add_argument("--report-only")
    p.add_argument("--merge", action="store_true")
    args = p.parse_args()
    if args.merge:
        merge_csv()
    elif args.report_only:
        folder = Path(args.report_only)
        report(folder, load(folder/"experiment_manifest.json")["requested_model"])
    else:
        run(args.model)


if __name__ == "__main__":
    main()
