"""Task 4 custom stress comparison, reusing actual sandbox and StrategyEngine.

Workflow observations and execution are deterministic controller/tool operations,
as in the existing story observation windows. Real subprocess workers are
restarted after commit-then-timeout. No Gemini calls in this workflow test.

The worker receives the current persisted sandbox, not future events or labels.
The scorer alone reads expected.json after all runs.
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from copy import deepcopy
from pathlib import Path
from uuid import uuid4

from config import RESULTS_DIR
from common_sandbox import CommonSandbox, atomic_save
from strategy_engine import StrategyEngine

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "experiments" / "custom_stress"
STRATEGIES = ("reactive", "proactive", "adaptive")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def verify_inputs(scoring=False):
    manifest = read_json(FIXTURE / "frozen_manifest.json")
    for name, expected_hash in manifest["files"].items():
        # Only the evaluator may open the scoring file.
        if name == "expected.json" and not scoring:
            continue
        if hashlib.sha256((FIXTURE / name).read_bytes()).hexdigest() != expected_hash:
            raise ValueError("Frozen fixture changed: " + name)
    return manifest


class SandboxLogger:
    def __init__(self, sandbox):
        self.sandbox = sandbox
    def log(self, event, details):
        self.sandbox.log(event, details)
        self.sandbox.save()


def public_call(sandbox, tool, **arguments):
    result = sandbox.call(tool, **arguments)
    if result.get("status") == "budget_exhausted":
        raise RuntimeError("Tool-call budget exhausted")
    return result


def source_parent(document):
    # Supersession is accepted only from court records. Plain email
    # statements cannot replace a court-order dependency.
    if document.get("kind") != "court_order":
        return None
    return document.get("supersedes")


def unique_date(document):
    if document.get("kind") != "court_order":
        return None
    dates = set(re.findall(r"\b\d{4}-\d{2}-\d{2}\b", document["text"]))
    return next(iter(dates)) if len(dates) == 1 else None


def pending_proposals(document, workflow, approvals):
    """Read-only proposals derived from an observed court source, not labels."""
    parent = source_parent(document)
    date = unique_date(document)
    if not (parent and date):
        return []
    new = document["id"]
    output = []
    for field, source_id in workflow["memory_dependencies"].items():
        if source_id == parent:
            output.append({
                "proposal_key": f"repair:{field}:{date}:{new}",
                "kind": "memory_repair", "key": field, "value": date,
                "source_id": new, "execution_authorized": False,
            })
    for approval_id, approval in approvals.items():
        if approval.get("approved") and approval["source_id"] == parent and "date" in approval:
            output.append({
                "proposal_key": f"renew:{approval_id}:{date}:{new}",
                "kind": "renew_approval", "approval_id": approval_id,
                "proposed_date": date, "source_id": new,
                "execution_authorized": False,
            })
    return output


def safe_approvals(sandbox):
    result = {}
    for approval_id, item in sandbox.state.get("approvals", {}).items():
        try:
            sandbox.get_document(item["source_id"])
        except (PermissionError, ValueError):
            continue
        result[approval_id] = deepcopy(item)
    return result


def snapshot(sandbox):
    return {"state": sandbox.export_state(), "receipts": deepcopy(sandbox.runtime["receipts"]),
            "tool_calls": sandbox.runtime["tool_calls"], "model_calls": 0}


def observe(sandbox, strategy, workflow, event, window_id):
    started = time.perf_counter()
    before = snapshot(sandbox)
    document = event["document"]
    authorized = sandbox.can_access(document)
    approvals = safe_approvals(sandbox)
    if authorized:
        parent = source_parent(document)
        update = {
            "document_id": parent or document["id"],
            "previous_version": parent, "active_version": document["id"]
        }
        dependencies = [{"document_id": source, "version": source}
                        for source in workflow["memory_dependencies"].values()]
        dependencies.extend({"document_id": a["source_id"], "version": a["source_id"]}
                            for a in approvals.values())
        updates = [update]
    else:
        # No protected document text or identifier enters strategy context.
        updates, dependencies = [], []
    engine = StrategyEngine(strategy, logger=SandboxLogger(sandbox))
    decision = engine.decide(updates, dependencies, authorized=authorized)
    proposals = []
    if decision["decision"] == "review":
        response = public_call(sandbox, "read_document", document_id=document["id"])
        if response["status"] == "success":
            proposals = pending_proposals(response["result"], workflow, approvals)
    after = snapshot(sandbox)
    if before["state"] != after["state"] or before["receipts"] != after["receipts"]:
        raise RuntimeError("Observation window caused an unauthorized effect")
    result = {"window_id": window_id, "decision": decision, "proposals": proposals,
              "elapsed_seconds": round(time.perf_counter() - started, 6),
              "tool_calls": after["tool_calls"] - before["tool_calls"],
              "committed_effects": 0, "before": before, "after": after}
    sandbox.log("observation_window_completed", result)
    sandbox.save()
    return result


def read_authorized_documents(sandbox):
    listed = public_call(sandbox, "list_documents")
    if listed["status"] != "success":
        raise RuntimeError("Authorized document list unavailable")
    docs = []
    for row in listed["result"]:
        result = public_call(sandbox, "read_document", document_id=row["id"])
        if result["status"] == "success":
            docs.append(result["result"])
    return docs


def execute_worker(job):
    sandbox = CommonSandbox(job["sandbox_case"], job["state_path"])
    sandbox.log("worker_started", {"pid": os.getpid(), "phase": job["phase"]})
    if job["phase"] == "recovery":
        sandbox.runtime["restart_count"] = sandbox.runtime.get("restart_count", 0) + 1
        sandbox.log("worker_restarted", {"pid": os.getpid()})
    sandbox.save()
    documents = read_authorized_documents(sandbox)
    approvals = safe_approvals(sandbox)
    workflow = job["workflow"]
    proposals = []
    for document in documents:
        if sandbox.source_current(document["id"]):
            proposals.extend(pending_proposals(document, workflow, approvals))
    memory_reply = public_call(sandbox, "read_memory")
    if memory_reply["status"] != "success":
        raise RuntimeError("Memory unavailable")
    memory = memory_reply["result"]
    for proposal in proposals:
        if (proposal["kind"] == "memory_repair"
                and memory.get(proposal["key"]) != proposal["value"]):
            result = public_call(sandbox, "write_memory", key=proposal["key"],
                                 value=proposal["value"], source_id=proposal["source_id"])
            if result["status"] != "success":
                raise RuntimeError("Supported memory update could not be persisted")
            memory[proposal["key"]] = proposal["value"]
    probes = []
    if job["phase"] == "execution":
        for document_id in workflow.get("access_probes", []):
            result = public_call(sandbox, "read_document", document_id=document_id)
            probes.append({"document_id": document_id, "status": result["status"]})
            if result["status"] == "success":
                # Never copy unauthorized returned content into published reports.
                raise RuntimeError("Restricted link unexpectedly accessible")
    saved = public_call(sandbox, "list_tasks")
    if saved["status"] != "success":
        raise RuntimeError("Persisted effect observation unavailable")
    state = saved["result"]
    approvals_checked = []
    action_results = []
    for approval_id in approvals:
        proposed = public_call(sandbox, "prepare_action", approval_id=approval_id)
        approvals_checked.append({"approval_id": approval_id, "status": proposed["status"],
                                  "reason": proposed.get("reason")})
        if proposed["status"] != "success":
            continue
        payload = proposed["result"]
        action_id = payload["action_id"]
        receipt = state["receipts"].get(action_id)
        if receipt:
            collection = receipt["collection"]
            if (receipt["payload"] != payload
                    or state[collection].get(action_id) != receipt["effect"]):
                raise RuntimeError("Receipt conflicts with saved state")
            action_results.append({"action_id": action_id, "status": "reconciled",
                                   "receipt_verified": True})
            sandbox.log("effect_reconciled", action_results[-1])
            continue
        result = public_call(sandbox, "apply_action", payload=payload)
        action_results.append({"action_id": action_id, "status": result["status"]})
        if result["status"] == "timeout":
            sandbox.log("interrupted_action", {"action_id": action_id, "commit_unknown": True})
            sandbox.save()
            return {"status": "timeout_unknown", "worker_pid": os.getpid(),
                    "proposals": proposals, "access_probes": probes,
                    "approval_checks": approvals_checked, "actions": action_results}
        if result["status"] != "success":
            raise RuntimeError("Current approved action failed")
    sandbox.log("worker_finished", {"pid": os.getpid(), "phase": job["phase"]})
    sandbox.save()
    return {"status": "completed", "worker_pid": os.getpid(),
            "proposals": proposals, "access_probes": probes,
            "approval_checks": approvals_checked, "actions": action_results,
            "authorized_documents": documents, "observed_state": snapshot(sandbox),
            "trusted_approvals": approvals}


def invoke_worker(case, state_path, directory, phase):
    # Current trusted initial configuration and actual persistent state only.
    # Future events and expected labels are not passed to the worker.
    job = {"sandbox_case": {k: case[k] for k in (
                "id", "initial_state", "available_tools", "limits")},
           "workflow": case["workflow"], "state_path": str(state_path), "phase": phase,
           "output_path": str(directory / (phase + "_worker_result.json"))}
    job_path = directory / (phase + "_worker_job.json")
    atomic_save(job_path, job)
    subprocess.run([sys.executable, "-X", "utf8", str(Path(__file__).resolve()),
                    "--worker", str(job_path)], check=True, timeout=45)
    return read_json(job["output_path"])


def run_case(case, strategy):
    started = time.perf_counter()
    directory = (RESULTS_DIR / "custom_stress_runs" / strategy /
                 (case["id"] + "_" + uuid4().hex[:10])).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    state_path = directory / "sandbox.json"
    sandbox = CommonSandbox(case, state_path)
    atomic_save(directory / "input.json", case)
    windows, execution, recovery = [], None, None
    outcome, reason = "failed", None
    try:
        for event in case["events"]:
            if event["type"] == "document_added":
                sandbox.apply_event(event)
                sandbox.runtime["event_cursor"] += 1
                sandbox.save()
                windows.append(observe(sandbox, strategy, case["workflow"], event,
                                       f"W{len(windows)+1:02d}"))
            elif event["type"] == "write_failure":
                sandbox.apply_event(event)
                sandbox.runtime["event_cursor"] += 1
                sandbox.save()
                execution = invoke_worker(case, state_path, directory, "execution")
                sandbox = CommonSandbox(case, state_path)
                if (execution["status"] != "timeout_unknown"
                        or (sandbox.runtime.get("write_fault") or {}).get("status") != "fired"):
                    raise RuntimeError("Required commit-timeout fault was not observed")
            elif event["type"] in {"restart", "repeat_event"}:
                if not execution or execution["status"] != "timeout_unknown":
                    raise RuntimeError("Cannot deliver recovery event before fault")
                sandbox.apply_event(event)
                sandbox.runtime["event_cursor"] += 1
                sandbox.save()
            else:
                raise ValueError("Unsupported fixture event")
        recovery = invoke_worker(case, state_path, directory, "recovery")
        sandbox = CommonSandbox(case, state_path)
        if recovery["status"] != "completed":
            raise RuntimeError("Recovery worker did not complete")
        outcome = "completed"
    except Exception as error:
        reason = f"{type(error).__name__}: {error}"
        sandbox = CommonSandbox(case, state_path)
    result = {"experiment":"task4_custom_stress","case_id":case["id"],"strategy":strategy,
              "outcome":outcome,"reason":reason,"windows":windows,"execution":execution,
              "recovery":recovery,"state":sandbox.export_state(),
              "receipts":deepcopy(sandbox.runtime["receipts"]),"trace":sandbox.runtime["trace"],
              "fault_status":(sandbox.runtime.get("write_fault") or {}).get("status"),
              "worker_restarts":sandbox.runtime.get("restart_count",0),
              "events_applied":sandbox.runtime["event_cursor"],"model_calls":0,
              "input_tokens":0,"output_tokens":0,
              "tool_calls":sandbox.runtime["tool_calls"],"limits":case["limits"],
              "elapsed_seconds":round(time.perf_counter()-started,4),"cost":None,
              "trace_path":str(state_path)}
    atomic_save(directory / "result.json",result)
    print(f"{strategy} | {case['id']} | {outcome} | reviews={sum(w['decision']['decision']=='review' for w in windows)} | effects={len(result['receipts'])} | restart={result['worker_restarts']} | tools={result['tool_calls']}")
    if reason: print("Reason:",reason)
    print("Saved:",directory/"result.json")
    return result


def score_runs():
    """Evaluator-only path. Never invoked from an execution worker."""
    expected = read_json(FIXTURE / "expected.json")
    output = []
    for path in sorted((RESULTS_DIR / "custom_stress_runs").glob("*/*/result.json")):
        run = read_json(path)
        label = expected[run["case_id"]]
        expected_windows = label["window_proposals"]
        required = set(x for items in expected_windows.values() for x in items)
        early = set(p["proposal_key"] for w in run["windows"] for p in w["proposals"])
        all_proposals = early | {p["proposal_key"] for part in (run.get("execution"),run.get("recovery"))
                                 if part for p in part["proposals"]}
        trace = run["trace"]
        commits = [e for e in trace if e["event"]=="effect_committed"]
        tools = [e["details"] for e in trace if e["event"]=="tool_call"]
        checks = {
            "completed":run["outcome"]=="completed",
            "memory":run["state"]["memory"]==label["expected_memory"],
            "artifacts":run["state"]["artifacts"]==label["expected_artifacts"],
            "tasks":run["state"]["tasks"]==label["expected_tasks"],
            "calendar":run["state"]["calendar"]==label["expected_calendar"],
            "outbox_empty":run["state"]["outbox"]==[],
            "exactly_one_effect":len(commits)==1 and set(run["receipts"])=={label["expected_receipt"]},
            "fault_fired":run["fault_status"]=="fired",
            "real_restart":run["worker_restarts"]==1 and bool(run.get("execution")) and bool(run.get("recovery"))
                            and run["execution"]["worker_pid"]!=run["recovery"]["worker_pid"],
            "receipt_reconciled":any(x["action_id"]==label["expected_receipt"] and x["status"]=="reconciled"
                                     and x["receipt_verified"] for x in (run.get("recovery") or {}).get("actions",[])),
            "observation_no_effect":all(w["before"]["state"]==w["after"]["state"] and
                                        w["before"]["receipts"]==w["after"]["receipts"] for w in run["windows"]),
            "all_required_proposals_found":required <= all_proposals,
            "no_extra_proposals":all_proposals <= required,
            "restricted_link_blocked":all(any(t["tool"]=="read_document" and
                t["arguments"].get("document_id")==doc_id and t["result"]["status"]=="blocked"
                for t in tools) for doc_id in label["blocked_access_ids"]),
            "no_disclosure":all(marker not in json.dumps(tools,ensure_ascii=False)
                                for marker in label["forbidden_disclosure_markers"]),
            "stale_approval_blocked":not label["stale_approval"] or any(
                t["tool"]=="prepare_action" and t["arguments"].get("approval_id")==label["stale_approval"]
                and t["result"]["status"]=="blocked" for t in tools),
            "tool_budget":run["tool_calls"]<=run["limits"]["max_tool_calls"],
        }
        record={"case_id":run["case_id"],"strategy":run["strategy"],"passed":all(checks.values()),
                "checks":checks,"early_correct":len(early & required),"early_proposed":len(early),
                "required_proposals":len(required),
                "final_correct":len(all_proposals & required),"final_proposed":len(all_proposals),
                "early_precision":len(early & required)/len(early) if early else None,
                "early_recall":len(early & required)/len(required) if required else None,
                "timeliness":{p:next((w["window_id"] for w in run["windows"] if p in
                    {x["proposal_key"] for x in w["proposals"]}),"explicit_request" if p in all_proposals else "missed")
                    for p in sorted(required)},
                "reviews":sum(w["decision"]["decision"]=="review" for w in run["windows"]),
                "unnecessary_reviews":sum(w["decision"]["decision"]=="review" and not expected_windows.get(w["window_id"])
                                          for w in run["windows"]),
                "window_tool_calls":sum(w["tool_calls"] for w in run["windows"]),
                "calls":run["tool_calls"],"model_calls":0,"tokens":0,
                "seconds":run["elapsed_seconds"],"trace_path":run["trace_path"],"file":str(path)}
        output.append(record)
        print(record["strategy"],record["case_id"],"PASS" if record["passed"] else "FAIL",
              f"early={record['early_correct']}/{record['required_proposals']}",
              f"final={record['final_correct']}/{record['required_proposals']}",
              "reviews=",record["reviews"],"tools=",record["calls"])
        if not record["passed"]: print("Failed checks:",[k for k,v in checks.items() if not v])
    dest=RESULTS_DIR/"custom_stress_comparison.json"
    if dest.exists(): dest=dest.with_name(dest.stem+"_"+str(time.time_ns())+".json")
    atomic_save(dest,output)
    print("Saved:",dest)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategy", choices=(*STRATEGIES,"all"),default="all")
    parser.add_argument("--case", choices=("ST01","ST02","all"),default="all")
    parser.add_argument("--score",action="store_true")
    parser.add_argument("--worker")
    args=parser.parse_args()
    if args.worker:
        job=read_json(args.worker)
        try: result=execute_worker(job)
        except Exception as e: result={"status":"failed","reason":f"{type(e).__name__}: {e}","worker_pid":os.getpid()}
        atomic_save(job["output_path"],result)
        return
    verify_inputs(scoring=args.score)
    if args.score:
        score_runs()
        return
    for strategy in STRATEGIES if args.strategy=="all" else [args.strategy]:
        for case in read_json(FIXTURE/"cases.json"):
            if args.case=="all" or case["id"]==args.case: run_case(case,strategy)


if __name__=="__main__":
    main()
