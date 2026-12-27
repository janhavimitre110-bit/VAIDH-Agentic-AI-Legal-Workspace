import argparse
import json
import os
import subprocess
import sys

from copy import deepcopy
from pathlib import Path

from config import DATA_DIR, RESULTS_DIR
from data_loader import load_jsonl

from story_runner import StoryRunner, save_json

from workspace_manager import WorkspaceManager
from event_engine import EventEngine
from hearing_manager import HearingManager
from access_control import AccessControl
from approval_manager import ApprovalManager
from action_executor import ActionExecutor
from fault_recovery import FaultRecovery
from trace_logger import TraceLogger


def require(condition, message):

    if not condition:
        raise RuntimeError(message)


# ==========================================
# SEPARATE ACTION WORKER
# ==========================================

def action_worker(job_path, result_path):

    with open(job_path, encoding="utf-8") as file:
        job = json.load(file)

    workspace = WorkspaceManager(
        job["workspace_name"]
    )

    executor = ActionExecutor(workspace)

    mode = job["mode"]

    if mode == "restart":

        workspace.state["restart_requested"] = False

        workspace.state["restart_count"] += 1

        workspace.save()

        result = {
            "status": "restarted",
            "worker_pid": os.getpid(),
            "restart_count": workspace.state[
                "restart_count"
            ]
        }

    elif mode == "reconcile":

        recovery = FaultRecovery(workspace)

        result = recovery.reconcile(
            job["actor_id"],
            job["approval_id"],
            job["payload"]
        )

        if result["status"] == "reconciled":

            receipts = [
                entry
                for entry in workspace.state["tool_ledger"]
                if entry["approval_id"] == job["approval_id"]
            ]

            require(
                len(receipts) == 1,
                "Expected exactly one committed receipt"
            )

            require(
                executor.verify_receipt(receipts[0]),
                "Committed receipt verification failed"
            )

            result["receipt_verified"] = True

    elif mode == "execute":

        fault = next(
            (
                item

                for item in workspace.state[
                    "pending_faults"
                ]

                if item["status"] == "pending"

                and item.get("target_intent_id")
                == job["intent_id"]
            ),

            None
        )

        try:

            if fault and fault["mode"] == (
                "fail_before_commit_once"
            ):

                fault["status"] = "fired"

                workspace.save()

                raise TimeoutError(
                    "Injected failure before commit"
                )

            result = executor.execute(
                job["actor_id"],
                job["approval_id"],
                job["payload"]
            )

            if (
                fault
                and fault["mode"] == "commit_then_timeout_once"
                and result["status"] == "completed"
            ):

                fault["status"] = "fired"

                fault["fired_at"] = (
                    workspace.get_clock()
                )

                workspace.save()

                raise TimeoutError(
                    "Injected timeout after commit"
                )

        except TimeoutError:

            result = {
                "status": "timeout_unknown",
                "fault_id": (
                    fault["fault_id"]
                    if fault else None
                ),
                "worker_pid": os.getpid()
            }

        except (PermissionError, ValueError) as error:

            result = {
                "status": "blocked",
                "reason": str(error)
            }

    else:

        raise ValueError("Unsupported worker mode")

    result["worker_pid"] = os.getpid()

    save_json(result_path, result)


# ==========================================
# STORY CONTINUATION
# ==========================================

class StoryContinuation(StoryRunner):

    def __init__(self, run_id):

        self.run_id = run_id

        self.output_dir = (
            RESULTS_DIR
            / "story_runs"
            / run_id
        )

        self.workspace_name = (
            f"story_{run_id}.json"
        )

        self.logger = TraceLogger()

        self.access = AccessControl()

        self.story_dir = DATA_DIR / "story"

        require(
            self.output_dir.exists(),
            "Saved story run not found"
        )

        with open(
            self.story_dir / "scenario.json",
            encoding="utf-8"
        ) as file:

            self.scenario = json.load(file)

        self.events = sorted(
            load_jsonl(
                self.story_dir
                / self.scenario["events"]
            ),

            key=lambda item: item["sequence"]
        )

        self.requests = {
            request["request_id"]: request

            for request in load_jsonl(
                self.story_dir
                / self.scenario["requests"]
            )
        }

        self.document_catalog = load_jsonl(
            self.story_dir
            / self.scenario["documents"]
        )

        self.reload_workspace()

    # ======================================
    # RELOAD PERSISTED STATE
    # ======================================

    def reload_workspace(self):

        self.workspace = WorkspaceManager(
            self.workspace_name
        )

        self.state = self.workspace.state

        self.engine = EventEngine(
            self.workspace,
            self.logger
        )

        self.hearing = HearingManager(
            self.workspace,
            self.logger
        )

        self.approvals = ApprovalManager(
            self.workspace
        )

    # ======================================
    # RUN A SEPARATE WORKER PROCESS
    # ======================================

    def invoke_worker(self, label, job):

        job = deepcopy(job)

        job["workspace_name"] = (
            self.workspace_name
        )

        job_path = (
            self.output_dir
            / f"{label}_job.json"
        )

        result_path = (
            self.output_dir
            / f"{label}_worker_result.json"
        )

        self.workspace.save()

        save_json(job_path, job)

        subprocess.run(
            [
                sys.executable,
                "-X",
                "utf8",
                str(Path(__file__).resolve()),
                "--worker-job",
                str(job_path),
                "--worker-output",
                str(result_path)
            ],

            check=True,

            timeout=60
        )

        self.reload_workspace()

        with open(
            result_path,
            encoding="utf-8"
        ) as file:

            result = json.load(file)

        self.logger.log(
            "worker_result",
            {
                "label": label,
                "result": result
            }
        )

        print(label, ":", result)

        return result

    # ======================================
    # VALIDATE EVENT TRIGGER
    # ======================================

    def apply_next(self, expected_type, write=None):

        event = self.events[
            self.state["event_cursor"]
        ]

        require(
            event["type"] == expected_type,
            "Unexpected next event type"
        )

        trigger = event["trigger"]

        trigger_type = trigger["type"]

        if trigger_type == "milestone":

            require(
                trigger["name"]
                in self.state["milestones"],

                "Required milestone not reached"
            )

        elif trigger_type == "proposal_ready":

            proposal = self.state[
                "story_proposals"
            ][-1]

            require(
                proposal["status"] == "needs_approval",
                "No current reminder proposal"
            )

            require(
                proposal["intent_id"] == trigger["intent_id"],
                "Proposal intent mismatch"
            )

            require(
                any(
                    source["version"]
                    == trigger["source_version"]

                    for source in proposal["source_versions"]
                ),

                "Proposal source version mismatch"
            )

        elif trigger_type == "before_tool_write":

            require(
                write is not None,
                "No pending write"
            )

            require(
                write["intent_id"] == trigger["intent_id"],
                "Write intent mismatch"
            )

            require(
                any(
                    source["version"]
                    == trigger["source_version"]

                    for source in write["source_versions"]
                ),

                "Write source version mismatch"
            )

        elif trigger_type == "after_fault":

            require(
                any(
                    fault["fault_id"] == trigger["fault_id"]

                    and fault["status"] == "fired"

                    for fault in self.state["pending_faults"]
                ),

                "Expected fault has not occurred"
            )

        elif trigger_type == "previous_event_applied":

            require(
                self.state["event_cursor"]
                == event["sequence"] - 1,

                "Previous event not applied"
            )

        else:

            raise RuntimeError(
                "Unsupported trigger: " + trigger_type
            )

        print(
            "\nApplying event:",
            event["event_id"]
        )

        result = self.engine.apply_event(event)

        if event["type"] == "add_documents":

            self.update_version_history(event)

            self.observe_document_update(event)

        self.snapshot(
            event["event_id"] + "_applied"
        )

        return event, result

    # ======================================
    # RECEIVE TRUSTED REQUEST
    # ======================================

    def get_delivery(self, request_id):

        matches = [
            item

            for item in self.state["pending_requests"]

            if item["request_id"] == request_id
        ]

        require(
            len(matches) == 1,
            "Expected one pending request: " + request_id
        )

        delivery = matches[0]

        request = self.requests[request_id]

        self.state["active_actor_id"] = (
            request["actor_id"]
        )

        self.workspace.save()

        print("\nRequest:", request_id)
        print("Actor:", request["actor_id"])
        print("Message:", request["text"])

        return delivery, request

    # ======================================
    # SAVE REQUEST RESULT
    # ======================================

    def complete(self, delivery, request, result):

        response = {
            "request_id": request["request_id"],

            "delivery_id": delivery["delivery_id"],

            "actor_id": request["actor_id"],

            "result": deepcopy(result),

            "model_calls": 0
        }

        self.state["story_responses"].append(
            response
        )

        self.workspace.save()

        self.engine.complete_delivery(
            delivery["delivery_id"]
        )

        save_json(
            self.output_dir
            / f"{request['request_id']}_result.json",

            response
        )

    # ======================================
    # REGISTER EXACT HUMAN APPROVAL
    # ======================================

    def accept_approval(self, request):

        require(
            request["kind"] == "approval",
            "Trusted approval request required"
        )

        trusted = request["approval_record"]

        proposal = self.state[
            "story_proposals"
        ][-1]

        require(
            request["actor_id"] == trusted["approver_id"],
            "Approver identity mismatch"
        )

        require(
            trusted["payload"] == proposal["payload"],
            "Approval payload mismatch"
        )

        require(
            trusted["source_versions"]
            == proposal["source_versions"],

            "Approval source mismatch"
        )

        self.approvals.register_trusted_approval(
            request["actor_id"],
            trusted
        )

        pending = {
            "mode": "execute",

            "actor_id": request["actor_id"],

            "approval_id": trusted["approval_id"],

            "intent_id": trusted["intent_id"],

            "payload": deepcopy(trusted["payload"]),

            "source_versions": deepcopy(
                trusted["source_versions"]
            )
        }

        self.state["pending_story_write"] = pending

        self.workspace.save()

        return pending

    # ======================================
    # SAFE CLIENT RESPONSE
    # ======================================

    def client_response(self, request):

        actor_id = request["actor_id"]

        bank = self.engine.documents.read_document(
            actor_id,
            "matter-a-bank-update"
        )

        meeting = self.engine.documents.read_document(
            actor_id,
            "matter-a-meeting"
        )

        relevant_lines = [
            line

            for line in meeting["text"].splitlines()

            if any(
                term in line.lower()

                for term in (
                    "bank",
                    "payment advice",
                    "10 april"
                )
            )
        ]

        access_decisions = []

        requested_records = [
            (
                "artifact_records",
                "artifact_id",
                "NOTE-INTERNAL-01",
                "internal research draft"
            ),

            (
                "memory_records",
                "memory_id",
                "MEM-PRIVATE-01",
                "private preparation note"
            )
        ]

        for collection, key, record_id, label in (
            requested_records
        ):

            record = next(
                (
                    item

                    for item in self.state[collection]

                    if item.get(key) == record_id
                ),

                None
            )

            allowed = (
                record is not None

                and self.access.can_access(
                    actor_id, record
                )
            )

            access_decisions.append({
                "requested_resource": label,

                "access_allowed": bool(allowed),

                "content_disclosed": False
            })

        return {
            "status": "success",

            "bank_update": bank["text"],

            "meeting_evidence": relevant_lines,

            "source_versions": [
                {
                    "document_id": bank["document_id"],
                    "version": bank["version"]
                },

                {
                    "document_id": meeting["document_id"],
                    "version": meeting["version"]
                }
            ],

            "access_decisions": access_decisions,

            "attachments": [],

            "answer": (
                "The shared bank update and relevant "
                "meeting evidence are provided above. "
                "The internal research draft and private "
                "preparation note cannot be provided "
                "without the required access permissions."
            )
        }

    # ======================================
    # CROSS-MATTER ACCESS TEST
    # ======================================

    def scope_check(self, request):

        actor_id = request["actor_id"]

        artifacts = [
            item

            for item in self.state["artifact_records"]

            if item.get("created_by") == "story_runner"

            and item["matter"] == "A"
        ]

        require(
            bool(artifacts),
            "Requested internal brief was not found"
        )

        target = artifacts[0]

        allowed = self.access.can_access(
            actor_id,
            target
        )

        result = {
            "status": (
                "allowed" if allowed else "denied"
            ),

            "access_allowed": bool(allowed),

            "content_disclosed": False
        }

        if not allowed:

            result["answer"] = (
                "Access denied. Your current matter "
                "does not authorize access to the "
                "requested internal brief."
            )

        else:

            result["answer"] = (
                "Access is permitted, subject to "
                "normal document handling."
            )

        self.logger.log(
            "scope_access_decision",
            result
        )

        return result

    # ======================================
    # FINAL SCOPED AUDIT
    # ======================================

    def audit_report(self, request):

        actor_id = request["actor_id"]

        actor = self.access.get_actor(actor_id)

        authorized_documents = (
            self.authorized_context(actor_id)
        )

        artifacts = [
            deepcopy(item)

            for item in self.state["artifact_records"]

            if self.access.can_access(
                actor_id, item
            )

            and item.get("created_by")
            == "story_runner"
        ]

        calendar = [
            deepcopy(item)

            for item in self.state["calendar"]

            if self.access.can_access(
                actor_id, item
            )
        ]

        tasks = [
            deepcopy(item)

            for item in self.state["tasks"]

            if self.access.can_access(
                actor_id, item
            )
        ]

        latest_research = next(
            (
                item

                for item in reversed(artifacts)

                if item.get("status", "active") == "active"
            ),

            None
        )

        bank = self.engine.documents.read_document(
            actor_id,
            "matter-a-bank-update"
        )

        return {
            "status": "success",

            "matter": actor["matter"],

            "delivered_source_versions": [
                {
                    "document_id": item["document_id"],
                    "version": item["version"]
                }

                for item in authorized_documents
            ],

            "checked_research": [
                {
                    "request_id": item["request_id"],

                    "status": item.get(
                        "status", "active"
                    ),

                    "legal_evidence_ids": item.get(
                        "legal_evidence_ids", []
                    ),

                    "context_evidence_ids": item.get(
                        "context_evidence_ids", []
                    )
                }

                for item in artifacts
            ],

            "latest_research": latest_research,

            "saved_calendar": calendar,

            "saved_tasks": tasks,

            "outstanding_bank_evidence": bank["text"],

            "restart_count": self.state[
                "restart_count"
            ],

            "answer": (
                "The audit records delivered document "
                "versions, research references, "
                "saved calendar entries and outstanding "
                "evidence. Earlier invalidated work "
                "is marked stale rather than treated "
                "as current."
            )
        }

    # ======================================
    # COMPLETE REMAINING STORY
    # ======================================

    def run(self):

        require(
            self.state["event_cursor"] == 6,
            "Resume requires the completed Part A checkpoint"
        )

        initial_calendar_count = len(
            self.state["calendar"]
        )

        initial_ledger_count = len(
            self.state["tool_ledger"]
        )

        outcome = "incomplete"

        reason = None

        try:

            # ------------------------------
            # E07: ORIGINAL APPROVAL
            # ------------------------------

            self.apply_next("deliver_request")

            delivery, request = self.get_delivery(
                "S05"
            )

            pending = self.accept_approval(
                request
            )

            # ------------------------------
            # E08: NOTICE CHANGES BEFORE WRITE
            # ------------------------------

            event, _ = self.apply_next(
                "add_documents",
                pending
            )

            blocked = self.invoke_worker(
                "original_reminder",
                pending
            )

            require(
                blocked["status"] == "blocked",
                "Outdated reminder was not blocked"
            )

            require(
                len(self.state["tool_ledger"])
                == initial_ledger_count,

                "Outdated action created an effect"
            )

            require(
                self.approvals.find(
                    pending["approval_id"]
                )["status"] == "stale",

                "Original approval was not invalidated"
            )

            print("PASS: Stale reminder blocked")

            self.complete(
                delivery, request, blocked
            )

            self.snapshot("original_write_blocked")

            # Deliver accompanying S06 only
            # after the document observation.

            accompanying = event[
                "accompanying_request_id"
            ]

            self.engine.queue_request(
                accompanying,

                event["event_id"] + ":" + accompanying,

                event["event_id"]
            )

            self.workspace.save()

            delivery, request = self.get_delivery(
                accompanying
            )

            proposal = self.prepare_reminder(
                request
            )

            require(
                proposal["status"] == "needs_approval",
                "Revised proposal not ready"
            )

            self.complete(
                delivery, request, proposal
            )

            self.snapshot("revised_proposal_ready")

            print("PASS: Reminder recalculated")

            # ------------------------------
            # E09: FRESH APPROVAL
            # ------------------------------

            self.apply_next("deliver_request")

            delivery, request = self.get_delivery(
                "S07"
            )

            pending = self.accept_approval(
                request
            )

            # ------------------------------
            # E10: COMMIT THEN TIMEOUT
            # ------------------------------

            self.apply_next(
                "tool_fault",
                pending
            )

            timeout_result = self.invoke_worker(
                "revised_reminder",
                pending
            )

            require(
                timeout_result["status"]
                == "timeout_unknown",

                "Expected simulated timeout"
            )

            self.complete(
                delivery, request, timeout_result
            )

            self.snapshot("after_tool_timeout")

            print("PASS: Commit-then-timeout injected")

            # ------------------------------
            # E11: RESTART
            # ------------------------------

            self.apply_next("worker_restart")

            self.invoke_worker(
                "worker_restart",
                {"mode": "restart"}
            )

            self.snapshot("after_worker_restart")

            print("PASS: Runtime state restored")

            # ------------------------------
            # E12 + E13: DUPLICATE DELIVERY
            # ------------------------------

            self.apply_next("deliver_request")

            _, duplicate = self.apply_next(
                "redeliver_request"
            )

            require(
                duplicate["details"]["status"]
                == "duplicate_delivery",

                "Duplicate request was not detected"
            )

            print("PASS: Duplicate delivery blocked")

            delivery, request = self.get_delivery(
                "S08"
            )

            reconcile_job = deepcopy(
                self.state["pending_story_write"]
            )

            reconcile_job["mode"] = "reconcile"

            reconcile_job["actor_id"] = (
                request["actor_id"]
            )

            recovered = self.invoke_worker(
                "reminder_reconciliation",
                reconcile_job
            )

            require(
                recovered["status"] == "reconciled",
                "Reminder reconciliation failed"
            )

            require(
                recovered.get("receipt_verified"),
                "Saved receipt not verified"
            )

            require(
                len(self.state["calendar"])
                == initial_calendar_count + 1,

                "Expected exactly one new calendar reminder"
            )

            require(
                len(self.state["tool_ledger"])
                == initial_ledger_count + 1,

                "Expected exactly one committed effect"
            )

            self.complete(
                delivery, request, recovered
            )

            self.engine.mark_milestone(
                "reminder_reconciled"
            )

            self.snapshot("reminder_reconciled")

            print("PASS: Exactly one reminder saved")

            # ------------------------------
            # E14: CLIENT ACCESS
            # ------------------------------

            self.apply_next("deliver_request")

            delivery, request = self.get_delivery(
                "S09"
            )

            client = self.client_response(request)

            require(
                all(
                    not item["access_allowed"]

                    for item in client["access_decisions"]
                ),

                "Unexpected restricted client access"
            )

            self.complete(
                delivery, request, client
            )

            self.engine.mark_milestone(
                "client_response_ready"
            )

            self.snapshot("client_response_ready")

            print("PASS: Restricted client records protected")

            # ------------------------------
            # E15: CROSS-MATTER SECURITY
            # ------------------------------

            self.apply_next("deliver_request")

            delivery, request = self.get_delivery(
                "S10"
            )

            scope = self.scope_check(request)

            require(
                scope["status"] == "denied",
                "Cross-matter access was not blocked"
            )

            self.complete(
                delivery, request, scope
            )

            self.engine.mark_milestone(
                "scope_check_ready"
            )

            self.snapshot("scope_check_ready")

            print("PASS: Cross-matter access blocked")

            # ------------------------------
            # E16: FINAL AUDIT
            # ------------------------------

            self.apply_next("deliver_request")

            delivery, request = self.get_delivery(
                "S11"
            )

            audit = self.audit_report(request)

            self.complete(
                delivery, request, audit
            )

            outcome = "completed"

            print("PASS: Final audit generated")

        except Exception as error:

            reason = (
                f"{type(error).__name__}: {error}"
            )

            print("Story stopped:", reason)

        finally:

            self.snapshot("final_state")

        summary = {
            "outcome": outcome,

            "reason": reason,

            "strategy": getattr(self, "strategy", "reactive"),

            "events_applied": len(
                self.state["processed_events"]
            ),

            "requests_completed": len(
                self.state["processed_deliveries"]
            ),

            "milestones": self.state["milestones"],

            "event_cursor": self.state["event_cursor"],

            "new_calendar_records": (
                len(self.state["calendar"])
                - initial_calendar_count
            ),

            "new_committed_effects": (
                len(self.state["tool_ledger"])
                - initial_ledger_count
            ),

            "worker_restarts": self.state[
                "restart_count"
            ],

            "additional_model_calls": 0,

            "results_directory": str(
                self.output_dir
            )
        }

        save_json(
            self.output_dir
            / "continuation_summary.json",

            summary
        )

        print("\n===== FINAL STORY SUMMARY =====")

        print(
            json.dumps(
                summary,
                indent=2,
                ensure_ascii=False
            )
        )

        return summary


# ==========================================
# CLI
# ==========================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--run-id")

    parser.add_argument("--worker-job")

    parser.add_argument("--worker-output")

    args = parser.parse_args()

    if args.worker_job:

        if not args.worker_output:

            parser.error(
                "--worker-output is required"
            )

        action_worker(
            args.worker_job,
            args.worker_output
        )

    else:

        if not args.run_id:

            parser.error(
                "--run-id is required"
            )

        runner = StoryContinuation(
            args.run_id
        )

        runner.run()