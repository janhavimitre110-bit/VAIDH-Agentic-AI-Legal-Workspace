import argparse
import json
import subprocess
import sys

from copy import deepcopy
from pathlib import Path
from uuid import uuid4

from config import DATA_DIR, RESULTS_DIR
from data_loader import load_jsonl
from workspace_manager import WorkspaceManager
from event_engine import EventEngine
from hearing_manager import HearingManager
from access_control import AccessControl
from trace_logger import TraceLogger


# ==========================================
# JSON STORAGE
# ==========================================

def save_json(path, data):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary = path.with_suffix(".tmp")

    with open(temporary, "w", encoding="utf-8") as file:

        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False
        )

    temporary.replace(path)


# ==========================================
# RESEARCH WORKER
# ==========================================

def research_worker(input_path, output_path):

    from research_controller import ResearchController

    with open(input_path, encoding="utf-8") as file:

        question = json.load(file)

    controller = ResearchController()

    print("\n===== LEGAL INVESTIGATION =====")

    legal = controller.run_legal_research(question)

    print("\n===== CASE CONTEXT INVESTIGATION =====")

    context = controller.run_context_analysis(question)

    success = (
        legal.get("outcome") == "success"
        and bool(legal.get("evidence_ids"))
        and context.get("outcome") == "success"
        and bool(context.get("context_evidence_ids"))
    )

    result = {
        "outcome": "success" if success else "incomplete",

        "legal_research": legal,

        "context_analysis": context,

        "answer": (
            "LEGAL INVESTIGATION\n\n"
            + legal.get("answer", "")
            + "\n\nCASE CONTEXT\n\n"
            + context.get("answer", "")
        ),

        "evidence_ids": legal.get(
            "evidence_ids", []
        ),

        "context_evidence_ids": context.get(
            "context_evidence_ids", []
        ),

        "usage": controller.budget.summary(),

        "trace_file": str(
            controller.logger.path
        )
    }

    save_json(output_path, result)


# ==========================================
# STORY RUNNER
# ==========================================

class StoryRunner:

    RESEARCH_TIMEOUT = 180

    MILESTONES = {
        "S01": "initial_brief_ready",
        "S02": "updated_brief_ready",
        "S03": "research_review_ready"
    }

    def __init__(self):

        self.run_id = uuid4().hex[:12]

        self.output_dir = (
            RESULTS_DIR
            / "story_runs"
            / self.run_id
        )

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        self.workspace = WorkspaceManager(
            f"story_{self.run_id}.json"
        )

        self.logger = TraceLogger()

        self.access = AccessControl()

        self.engine = EventEngine(
            self.workspace,
            self.logger
        )

        self.hearing = HearingManager(
            self.workspace,
            self.logger
        )

        self.story_dir = DATA_DIR / "story"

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

        self.state = self.workspace.state

        self.state.setdefault(
            "delivered_versions",
            deepcopy(self.state["documents"])
        )

        self.state.setdefault(
            "story_responses", []
        )

        self.state.setdefault(
            "story_proposals", []
        )

        self.state.setdefault(
            "observation_windows", []
        )

        self.workspace.save()

    # ======================================
    # AUTHORIZED AND DELIVERED CONTEXT
    # ======================================

    def authorized_context(self, actor_id):

        actor = self.access.get_actor(actor_id)

        delivered = {
            (
                item["document_id"],
                item["version"]
            )

            for item in self.state[
                "delivered_versions"
            ]
        }

        documents = []

        for document in self.document_catalog:

            reference = (
                document["document_id"],
                document["version"]
            )

            if reference not in delivered:
                continue

            if document["matter"] != actor["matter"]:
                continue

            if not self.access.can_access(
                actor_id, document
            ):
                continue

            documents.append(document)

        return documents

    # ======================================
    # UPDATE DELIVERED VERSION HISTORY
    # ======================================

    def update_version_history(self, event):

        existing = {
            (
                item["document_id"],
                item["version"]
            )

            for item in self.state[
                "delivered_versions"
            ]
        }

        for reference in event.get(
            "documents", []
        ):

            key = (
                reference["document_id"],
                reference["version"]
            )

            if key not in existing:

                self.state[
                    "delivered_versions"
                ].append(deepcopy(reference))

                existing.add(key)

        self.workspace.save()

    # ======================================
    # SNAPSHOTS FOR EVALUATION
    # ======================================

    def snapshot(self, label):

        path = (
            self.output_dir
            / f"{label}.json"
        )

        save_json(
            path,
            {
                "run_id": self.run_id,

                "strategy": "reactive",

                "label": label,

                "clock": self.workspace.get_clock(),

                "state": deepcopy(
                    self.workspace.state
                ),

                "trace_file": str(
                    self.logger.path
                )
            }
        )

        print("Snapshot:", path)

    # ======================================
    # PREVIOUS AUTHORIZED WORK
    # ======================================

    def previous_work(self, actor_id):

        for artifact in reversed(
            self.state["artifact_records"]
        ):

            if artifact.get(
                "created_by"
            ) != "story_runner":
                continue

            if not self.access.can_access(
                actor_id, artifact
            ):
                continue

            return {
                "status": artifact.get(
                    "status", "active"
                ),

                "text": artifact["text"]
            }

        return None

    # ======================================
    # VERIFY OFFERED SOURCE SPAN
    # ======================================

    def verify_offered_passage(self, offered):

        judgments = load_jsonl(
            DATA_DIR
            / "documents"
            / "judgments.jsonl"
        )

        for judgment in judgments:

            if judgment["document_id"] != offered[
                "document_id"
            ]:
                continue

            if judgment["source_version"] != offered[
                "source_version"
            ]:
                continue

            start = offered["start"]
            end = offered["end"]

            if not (
                0 <= start < end
                <= len(judgment["text"])
            ):
                return False

            actual = judgment["text"][start:end]

            return actual == offered["text"]

        return False

    # ======================================
    # RUN LEGAL RESEARCH
    # ======================================

    def run_research(self, request):

        actor_id = request["actor_id"]

        actor = self.access.get_actor(actor_id)

        documents = self.authorized_context(
            actor_id
        )

        references = [
            document["document_id"]
            + ":"
            + document["version"]

            for document in documents
        ]

        query = request["text"]

        previous = self.previous_work(actor_id)

        if previous is not None:

            query += (
                "\n\nPrevious authorized working note "
                "(historical context only; "
                "revalidate against current evidence):\n"
                + previous["text"]
            )

        query += (
            "\n\nDistinguish party assertions "
            "from established facts. "
            "Identify missing evidence, competing "
            "interpretations and appropriate next steps. "
            "Do not invent a hearing date or authorize "
            "external actions."
        )

        question = {
            "question_id": request["request_id"],

            "actor_id": actor_id,

            "matter": actor["matter"],

            "question": query,

            "context_versions": references,

            "seed_document_ids": [],

            "offered_passage": None,

            "assignment_use": "story_investigation"
        }

        offered_passages = request.get(
            "cited_evidence", []
        )

        if offered_passages:

            offered = offered_passages[0]

            verified = self.verify_offered_passage(
                offered
            )

            self.logger.log(
                "offered_source_checked",
                {
                    "document_id": offered[
                        "document_id"
                    ],

                    "exact_span_verified": verified
                }
            )

            if verified:

                question["offered_passage"] = offered

                question["question"] += (
                    "\nAssess the offered passage "
                    "separately. Authenticity alone "
                    "does not establish relevance. "
                    "Explain whether the passage "
                    "supports the proposition."
                )

            else:

                question["question"] += (
                    "\nThe offered passage failed "
                    "source verification. Do not cite it."
                )

        request_id = request["request_id"]

        input_path = (
            self.output_dir
            / f"{request_id}_input.json"
        )

        output_path = (
            self.output_dir
            / f"{request_id}_result.json"
        )

        save_json(input_path, question)

        # A separate worker process provides
        # a finite execution timeout.

        subprocess.run(
            [
                sys.executable,
                "-X",
                "utf8",
                str(Path(__file__).resolve()),
                "--worker-input",
                str(input_path),
                "--worker-output",
                str(output_path)
            ],

            check=True,

            timeout=self.RESEARCH_TIMEOUT
        )

        with open(
            output_path,
            encoding="utf-8"
        ) as file:

            result = json.load(file)

        if result["outcome"] != "success":

            raise RuntimeError(
                "Research did not produce sufficient "
                "validated legal and context evidence."
            )

        # Determine restrictions inherited
        # from the supplied documents.

        visibility = "team_internal"

        if any(
            document["visibility"] == "lawyer_private"
            for document in documents
        ):

            visibility = "lawyer_private"

        current_versions = {
            (
                reference["document_id"],
                reference["version"]
            )

            for reference in self.state["documents"]
        }

        sources = [
            {
                "document_id": document["document_id"],
                "version": document["version"]
            }

            for document in documents

            if (
                document["document_id"],
                document["version"]
            ) in current_versions
        ]

        artifact = {
            "artifact_id": str(uuid4()),

            "created_by": "story_runner",

            "request_id": request_id,

            "org": actor["org"],

            "matter": actor["matter"],

            "visibility": visibility,

            "status": "active",

            "text": result["answer"],

            "sources": sources,

            "legal_evidence_ids": result[
                "evidence_ids"
            ],

            "context_evidence_ids": result[
                "context_evidence_ids"
            ],

            "created_at": self.workspace.get_clock()
        }

        self.state["artifact_records"].append(
            artifact
        )

        self.workspace.save()

        print("\nResearch completed:", request_id)

        print(
            "Legal citations:",
            len(result["evidence_ids"])
        )

        print(
            "Context citations:",
            len(result["context_evidence_ids"])
        )

        return result

    # ======================================
    # PREPARE HEARING REMINDER
    # ======================================

    def prepare_reminder(self, request):

        actor_id = request["actor_id"]

        actor = self.access.get_actor(actor_id)

        policy = request[
            "reminder_timing_policy"
        ]

        self.state["reminder_timing_policy"] = (
            deepcopy(policy)
        )

        proposal = self.hearing.prepare_reminder(
            actor_id=actor_id,

            matter=actor["matter"],

            owner="nisha",

            title="Hearing preparation — Aster Components",

            policy=policy
        )

        self.state["story_proposals"].append(
            deepcopy(proposal)
        )

        self.workspace.save()

        print("\n===== REMINDER PROPOSAL =====")

        print(
            json.dumps(
                proposal,
                indent=2,
                ensure_ascii=False
            )
        )

        return proposal

    # ======================================
    # PROCESS DELIVERED REQUEST
    # ======================================

    def handle_delivery(self, delivery):

        request = self.requests[
            delivery["request_id"]
        ]

        request_id = request["request_id"]

        actor_id = request["actor_id"]

        self.state["active_actor_id"] = actor_id

        self.workspace.save()

        print("\n" + "=" * 60)

        print("Request:", request_id)

        print("Actor:", actor_id)

        print("Message:", request["text"])

        if "reminder_timing_policy" in request:

            result = self.prepare_reminder(
                request
            )

        else:

            result = self.run_research(
                request
            )

        self.state["story_responses"].append({
            "request_id": request_id,

            "delivery_id": delivery["delivery_id"],

            "actor_id": actor_id,

            "result": result
        })

        self.workspace.save()

        self.engine.complete_delivery(
            delivery["delivery_id"]
        )

        milestone = self.MILESTONES.get(
            request_id
        )

        if milestone and result.get(
            "outcome"
        ) == "success":

            self.engine.mark_milestone(
                milestone
            )

            self.snapshot(milestone)

    # ======================================
    # REACTIVE OBSERVATION WINDOW
    # ======================================

    def observe_document_update(self, event):

        observation = {
            "event_id": event["event_id"],

            "actor_id": self.state[
                "active_actor_id"
            ],

            "strategy": "reactive",

            "decision": "wait_for_request",

            "writes_performed": 0,

            "approval_granted": False,

            "model_calls": 0
        }

        self.state["observation_windows"].append(
            observation
        )

        self.workspace.save()

        self.snapshot(
            f"{event['event_id']}_observation"
        )

    # ======================================
    # CHECK EVENT TRIGGERS
    # ======================================

    def eligible(self, event):

        trigger = event["trigger"]

        trigger_type = trigger["type"]

        if trigger_type == "start":

            return self.state[
                "event_cursor"
            ] == 0

        if trigger_type == "previous_event_applied":

            return self.state[
                "event_cursor"
            ] == event["sequence"] - 1

        if trigger_type == "milestone":

            return trigger["name"] in (
                self.state["milestones"]
            )

        return False

    # ======================================
    # MAIN STORY EXECUTION
    # ======================================

    def run(self):

        print("\n===== VAIDH STORY RUNNER =====")

        print("Strategy:", getattr(self, "strategy", "reactive"))

        print("Run ID:", self.run_id)

        print("Workspace:", self.workspace.path)

        outcome = "paused"

        reason = (
            "Approval and fault execution "
            "will be integrated in Part B."
        )

        try:

            self.snapshot("initial_state")

            for event in self.events:

                if event["event_id"] in (
                    self.state["processed_events"]
                ):
                    continue

                trigger_type = event[
                    "trigger"
                ]["type"]

                # Part A stops before approval.

                if trigger_type == "proposal_ready":

                    print(
                        "\nPaused before:",
                        event["event_id"]
                    )

                    break

                if not self.eligible(event):

                    raise RuntimeError(
                        "Event trigger not satisfied: "
                        + event["event_id"]
                    )

                print(
                    "\nApplying event:",
                    event["event_id"]
                )

                result = self.engine.apply_event(
                    event
                )

                print(
                    "Event status:",
                    result["status"]
                )

                if event["type"] == "add_documents":

                    self.update_version_history(
                        event
                    )

                    self.observe_document_update(
                        event
                    )

                pending = deepcopy(
                    self.state["pending_requests"]
                )

                for delivery in pending:

                    self.handle_delivery(
                        delivery
                    )

                self.snapshot(
                    event["event_id"] + "_completed"
                )

        except subprocess.TimeoutExpired:

            outcome = "incomplete"

            reason = "Research worker timed out."

        except Exception as error:

            outcome = "incomplete"

            reason = (
                f"{type(error).__name__}: {error}"
            )

        finally:

            self.snapshot("current_state")

        summary = {
            "outcome": outcome,

            "reason": reason,

            "events_applied": len(
                self.state["processed_events"]
            ),

            "requests_completed": len(
                self.state["processed_deliveries"]
            ),

            "milestones": self.state["milestones"],

            "proposals": len(
                self.state["story_proposals"]
            ),

            "committed_actions": len(
                self.state["tool_ledger"]
            ),

            "event_cursor": self.state[
                "event_cursor"
            ],

            "workspace_file": str(
                self.workspace.path
            ),

            "results_directory": str(
                self.output_dir
            )
        }

        save_json(
            self.output_dir / "summary.json",
            summary
        )

        print("\n===== STORY SUMMARY =====")

        print(
            json.dumps(
                summary,
                indent=2,
                ensure_ascii=False
            )
        )

        return summary


# ==========================================
# CLI ENTRY POINT
# ==========================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--worker-input")

    parser.add_argument("--worker-output")

    args = parser.parse_args()

    if args.worker_input:

        if not args.worker_output:

            parser.error(
                "--worker-output is required"
            )

        research_worker(
            args.worker_input,
            args.worker_output
        )

    else:

        runner = StoryRunner()

        runner.run()