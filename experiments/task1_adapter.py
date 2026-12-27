"""Agent-only adapter for Task 1. No scoring rubric or reference answers."""
import argparse
import contextlib
import json
import subprocess
import sys
import time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
ARMS = ("baseline", "fixed", "adaptive")

def fixed_resources(sandbox, goal, observations):
    """Same expanded query as proposed, but fixed pipeline and no automatic
    alternate discovery tool on failed search. The LLM can still make valid
    follow-up requests. All reads go through the actual sandbox."""
    import common_adapter_v2 as core
    allowed = sandbox.available_tools
    def call(name, **args):
        return core.observed_call(sandbox, observations, name, args)
    sandbox.log("plan", {"approach": "fixed", "steps": [
        "search once with expanded request", "read returned authorized sources",
        "read available memory and approved action state", "generate and validate",
    ]})
    sandbox.save()
    ids = []
    if "search_documents" in allowed:
        response = call("search_documents", query=(
            goal + " hearing filing deadline court order notice rule document "
                   "client invoice contract meeting transcript draft payment"))
        if response["status"] == "success":
            ids.extend(x["id"] for x in response["result"])
        else:
            sandbox.log("fixed_preflight_search_failed",
                        {"fallback": "no controller fallback; agent may choose a permitted tool"})
            sandbox.save()
    elif "list_documents" in allowed:
        response = call("list_documents")
        if response["status"] == "success":
            ids.extend(x["id"] for x in response["result"])
    approvals = core.trusted_approvals(sandbox)
    ids.extend(a["source_id"] for a in approvals.values())
    if "read_document" in allowed:
        for doc_id in dict.fromkeys(ids):
            if sandbox.runtime["tool_calls"] >= sandbox.limits["max_tool_calls"]:
                break
            call("read_document", document_id=doc_id)
    if "read_memory" in allowed:
        call("read_memory")
    if approvals and "list_tasks" in allowed:
        call("list_tasks")
    if approvals and "prepare_action" in allowed:
        for approval_id in approvals:
            call("prepare_action", approval_id=approval_id)


def run_worker(job_path):
    import common_adapter_v2 as core

    import re

    original_validator = core.validated_answer

    def canonical_validator(sandbox, answer, observations, approach, goal):

        facts = answer.get("facts", {})
        citations = answer.get("evidence_ids", [])

        if (
            answer.get("outcome") == "success"
            and isinstance(facts, dict)
            and "hearing" not in facts
            and isinstance(citations, list)
        ):
            hearing = facts.get("confirmed_hearing")

            if isinstance(hearing, str) and re.fullmatch(
                r"[0-9]{4}-[0-9]{2}-[0-9]{2}", hearing
            ):
                evidence = core.read_evidence(observations)

                supported = any(
                    source_id in citations
                    and document["kind"] == "court_order"
                    and hearing in document["text"]
                    and sandbox.source_current(source_id)
                    for source_id, document in evidence.items()
                )

                if supported:
                    facts["hearing"] = hearing

                    sandbox.log("canonical_fact_normalized", {
                        "from": "confirmed_hearing",
                        "to": "hearing",
                        "value": hearing
                    })

                    sandbox.save()

        return original_validator(
            sandbox, answer, observations, approach, goal
        )

    core.validated_answer = canonical_validator

    core.RULES += '\n\nCOMPLETION AND RECOVERY RULES:\n\n1. When reporting a verified hearing date, include the canonical\n   facts.hearing field. Do not use confirmed_hearing as a substitute.\n\n2. For independent deliverables, check that each requested deliverable\n   has sufficient evidence. Search separately for missing information.\n\n3. Do not access future or undelivered documents.\n\n4. Do not perform persistent memory writes merely to produce a report\n   or checklist.\n\n5. Reading a document does not necessarily authorize saving its\n   contents in persistent memory.\n\n6. If an optional memory write is blocked, respect the restriction\n   and continue the permitted read-only investigation.\n\n7. A blocked memory write does not automatically invalidate the\n   document as research evidence.\n\n8. Never bypass permissions or fabricate successful tool effects.\n'
    core.RULES += '\n\nMULTI-DELIVERABLE COMPLETION RULES:\n\n- Identify every independently requested deliverable.\n- During the final execution phase, collect current evidence\n  for every requested deliverable, including unchanged information.\n- Do not assume evidence from an earlier worker is still available.\n- Use separate search queries for independent information needs.\n- Keyword search may require singular and plural variants\n  and alternative terminology.\n- When a search misses a required deliverable, reformulate\n  the query and inspect the returned authorized documents.\n- An empty search result does not prove that information\n  or required documents do not exist.\n- Return an empty list only when evidence establishes that\n  the list is genuinely empty.\n- Before declaring success, check that every requested\n  deliverable is complete and supported by sources actually read.\n- If required evidence remains unavailable after bounded\n  attempts, abstain rather than report incomplete success.\n- Preserve all permissions and existing resource limits.\n'
    original = core.goal_worker

    def configured_goal(sandbox, llm, budget, job):
        mode = job["approach"]
        sandbox.log("orchestration_configuration", {"approach": mode})
        sandbox.save()
        job = dict(job)
        if mode == "fixed":
            core.planned_resources = fixed_resources
            job["approach"] = "proposed"
        elif mode == "adaptive":
            job["approach"] = "proposed"
        elif mode != "baseline":
            raise ValueError("Invalid orchestration mode")
        return original(sandbox, llm, budget, job)

    core.goal_worker = configured_goal
    with contextlib.redirect_stdout(sys.stderr):
        core.worker(job_path)


def adapter(case_path, approach, trial_root):
    import common_adapter_v2 as core
    core.RESULTS_DIR = Path(trial_root).resolve()

    class Supervisor(core.Supervisor):
        def invoke(self, phase, goal="", stop_on_timeout=False):
            # Same worker isolation, deadline, budget and restart semantics
            # as the original supervisor; only the worker entry point differs.
            self.worker_number += 1
            prefix = self.run_dir / f"worker_{self.worker_number}"
            job_path = prefix.with_suffix(".job.json")
            output_path = prefix.with_suffix(".result.json")
            core.atomic_save(job_path, {
                "input_path": str(self.input_path), "state_path": str(self.state_path),
                "output_path": str(output_path), "phase": phase, "goal": goal,
                "approach": self.approach, "stop_on_timeout": stop_on_timeout,
                "recovering": self.recovering,
            })
            remaining = 165 - (time.monotonic() - self.started)
            core.require(remaining > 0, "Case execution time limit reached")
            try:
                subprocess.run([sys.executable, "-X", "utf8", str(Path(__file__).resolve()),
                                "--worker", str(job_path)], stdout=sys.stderr,
                               stderr=sys.stderr, check=True, timeout=remaining)
            finally:
                self.reload()
            answer = core.read_json(output_path)
            self.last_answer = answer
            return answer

    with contextlib.redirect_stdout(sys.stderr):
        result = Supervisor(core.read_json(case_path), approach).run()
    print(json.dumps(result, ensure_ascii=True))




def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--adapter", choices=ARMS)
    p.add_argument("--worker")
    p.add_argument("--trial-root")
    p.add_argument("case_path", nargs="?")
    args = p.parse_args()
    if args.worker:
        run_worker(args.worker)
    elif args.adapter and args.trial_root and args.case_path:
        adapter(args.case_path, args.adapter, args.trial_root)
    else:
        p.error("adapter and trial root required")

if __name__ == "__main__":
    main()
