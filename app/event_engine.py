
from copy import deepcopy

from workspace_manager import WorkspaceManager
from document_manager import DocumentManager
from memory_manager import MemoryManager
from approval_manager import ApprovalManager
from trace_logger import TraceLogger


class EventEngine:

    SUPPORTED_EVENTS = {
        "add_documents",
        "deliver_request",
        "redeliver_request",
        "tool_fault",
        "worker_restart",
        "tool_result_override"
    }

    def __init__(self, workspace, logger=None):

        self.workspace = workspace
        self.documents = DocumentManager()
        self.memory = MemoryManager(workspace)
        self.approvals = ApprovalManager(workspace)
        self.logger = logger or TraceLogger()

        defaults = {
            "event_cursor": 0,
            "processed_events": [],
            "processed_deliveries": [],
            "pending_requests": [],
            "pending_faults": [],
            "pending_overrides": [],
            "restart_requested": False,
            "restart_count": 0,
            "milestones": [],
            "event_history": []
        }

        for key, value in defaults.items():

            self.workspace.state.setdefault(
                key, deepcopy(value)
            )

        self.restore_documents()

        self.workspace.save()

    # ==========================================
    # RESTORE ACTIVE DOCUMENTS
    # ==========================================

    def restore_documents(self):

        self.documents.active_documents.clear()

        for reference in self.workspace.state["documents"]:

            self.documents.activate_document(
                reference["document_id"],
                reference["version"]
            )

    # ==========================================
    # VALIDATE EVENT ORDER
    # ==========================================

    def validate_order(self, event):

        expected_sequence = (
            self.workspace.state["event_cursor"] + 1
        )

        if event["sequence"] != expected_sequence:

            raise ValueError(
                f"Expected event sequence "
                f"{expected_sequence}, "
                f"received {event['sequence']}"
            )

    # ==========================================
    # INVALIDATE DERIVED RECORDS
    # ==========================================

    def invalidate_records(self, collection, updates):

        invalidated = []

        active_versions = {
            update["document_id"]:
            update["active_version"]
            for update in updates
        }

        for record in self.workspace.state[collection]:

            if record.get("status", "active") != "active":
                continue

            sources = record.get(
                "sources",
                record.get("source_versions", [])
            )

            changed = any(
                source["document_id"] in active_versions
                and source["version"] != active_versions[
                    source["document_id"]
                ]
                for source in sources
            )

            if changed:

                record["status"] = "stale"

                record["invalidation_reason"] = (
                    "Source version changed"
                )

                record["invalidated_at"] = (
                    self.workspace.get_clock()
                )

                record_id = (
                    record.get("memory_id")
                    or record.get("artifact_id")
                    or record.get("record_id")
                )

                invalidated.append(record_id)

        return invalidated

    # ==========================================
    # INVALIDATE STALE APPROVALS
    # ==========================================

    def invalidate_approvals(self):

        invalidated = []

        for record in self.workspace.state[
            "approval_records"
        ]:

            if record["status"] not in {
                "pending", "approved"
            }:
                continue

            if not self.approvals.sources_current(
                record
            ):

                record["status"] = "stale"

                record["invalidated_at"] = (
                    self.workspace.get_clock()
                )

                record["invalidation_reason"] = (
                    "Source version changed"
                )

                invalidated.append(
                    record["approval_id"]
                )

        return invalidated

    # ==========================================
    # QUEUE REQUEST DELIVERY
    # ==========================================

    def queue_request(
        self,
        request_id,
        delivery_id,
        event_id,
        redelivery=False
    ):

        completed = delivery_id in (
            self.workspace.state["processed_deliveries"]
        )

        queued = any(
            item["delivery_id"] == delivery_id
            for item in self.workspace.state[
                "pending_requests"
            ]
        )

        if completed or queued:

            return {
                "status": "duplicate_delivery",
                "request_id": request_id,
                "delivery_id": delivery_id
            }

        delivery = {
            "request_id": request_id,
            "delivery_id": delivery_id,
            "event_id": event_id,
            "redelivery": redelivery
        }

        self.workspace.state[
            "pending_requests"
        ].append(delivery)

        return {
            "status": "queued",
            **delivery
        }

    # ==========================================
    # PROCESS DOCUMENT UPDATE
    # ==========================================

    def apply_document_update(self, event):

        updates = []

        for reference in event["documents"]:

            update = self.documents.activate_document(
                reference["document_id"],
                reference["version"]
            )

            updates.append(update)

        self.workspace.state["documents"] = [
            {
                "document_id": document_id,
                "version": version
            }
            for document_id, version
            in self.documents.get_active_versions().items()
        ]

        result = {
            "document_updates": updates,
            "invalidated_memories":
                self.invalidate_records(
                    "memory_records", updates
                ),
            "invalidated_artifacts":
                self.invalidate_records(
                    "artifact_records", updates
                ),
            "invalidated_approvals":
                self.invalidate_approvals()
        }

        # The runner delivers accompanying requests
        # after the observation window.

        if event.get("accompanying_request_id"):

            result["accompanying_request_id"] = (
                event["accompanying_request_id"]
            )

        return result

    # ==========================================
    # REGISTER TOOL FAULT
    # ==========================================

    def register_fault(self, event):

        fault = deepcopy(event)

        fault["status"] = "pending"

        self.workspace.state[
            "pending_faults"
        ].append(fault)

        return {
            "fault_registered": True,
            "fault_id": event.get("fault_id")
        }

    # ==========================================
    # REGISTER TOOL RESULT OVERRIDE
    # ==========================================

    def register_override(self, event):

        override = deepcopy(event)

        override["status"] = "pending"

        self.workspace.state[
            "pending_overrides"
        ].append(override)

        return {
            "override_registered": True
        }

    # ==========================================
    # REGISTER WORKER RESTART
    # ==========================================

    def request_restart(self):

        self.workspace.state[
            "restart_requested"
        ] = True

        return {
            "restart_requested": True
        }

    # ==========================================
    # APPLY TRUSTED EVENT
    # ==========================================

    def apply_event(self, event):

        event_id = event["event_id"]

        if event_id in self.workspace.state[
            "processed_events"
        ]:

            return {
                "status": "duplicate",
                "event_id": event_id
            }

        self.validate_order(event)

        event_type = event["type"]

        if event_type not in self.SUPPORTED_EVENTS:

            raise ValueError(
                f"Unsupported event: {event_type}"
            )

        previous_state = deepcopy(
            self.workspace.state
        )

        previous_documents = (
            self.documents.active_documents.copy()
        )

        try:

            self.workspace.state["clock"] = (
                event["logical_time"]
            )

            if event_type == "add_documents":

                details = self.apply_document_update(
                    event
                )

            elif event_type in {
                "deliver_request",
                "redeliver_request"
            }:

                details = self.queue_request(
                    event["request_id"],
                    event.get(
                        "delivery_id",
                        event_id
                    ),
                    event_id,
                    redelivery=(
                        event_type == "redeliver_request"
                    )
                )

            elif event_type == "tool_fault":

                details = self.register_fault(event)

            elif event_type == "worker_restart":

                details = self.request_restart()

            elif event_type == "tool_result_override":

                details = self.register_override(
                    event
                )

            result = {
                "status": "applied",
                "event_id": event_id,
                "sequence": event["sequence"],
                "event_type": event_type,
                "logical_time": event["logical_time"],
                "details": details
            }

            self.workspace.state[
                "processed_events"
            ].append(event_id)

            self.workspace.state["event_cursor"] = (
                event["sequence"]
            )

            self.workspace.state[
                "event_history"
            ].append(deepcopy(result))

            self.workspace.save()

        except Exception:

            self.workspace.state = previous_state

            self.documents.active_documents = (
                previous_documents
            )

            raise

        self.logger.log(
            "event_applied",
            result
        )

        return result

    # ==========================================
    # COMPLETE REQUEST DELIVERY
    # ==========================================

    def complete_delivery(self, delivery_id):

        if delivery_id in self.workspace.state[
            "processed_deliveries"
        ]:

            return False

        pending = self.workspace.state[
            "pending_requests"
        ]

        if not any(
            item["delivery_id"] == delivery_id
            for item in pending
        ):

            raise ValueError("Unknown delivery")

        self.workspace.state[
            "processed_deliveries"
        ].append(delivery_id)

        self.workspace.state["pending_requests"] = [
            item for item in pending
            if item["delivery_id"] != delivery_id
        ]

        self.workspace.save()

        self.logger.log(
            "delivery_completed",
            {"delivery_id": delivery_id}
        )

        return True

    # ==========================================
    # REGISTER COMPLETED MILESTONE
    # ==========================================

    def mark_milestone(self, milestone):

        if milestone not in self.workspace.state[
            "milestones"
        ]:

            self.workspace.state[
                "milestones"
            ].append(milestone)

            self.workspace.save()

            self.logger.log(
                "milestone_completed",
                {"milestone": milestone}
            )


# ==========================================
# ISOLATED TESTS
# ==========================================

if __name__ == "__main__":

    from config import DATA_DIR
    from data_loader import load_jsonl
    from uuid import uuid4

    workspace = WorkspaceManager(
        f"event_upgrade_test_{uuid4().hex}.json"
    )

    engine = EventEngine(workspace)

    events = load_jsonl(
        DATA_DIR / "story" / "events.jsonl"
    )

    events = sorted(
        events,
        key=lambda item: item["sequence"]
    )

    print("\n===== EVENT ENGINE TESTS =====\n")

    # TEST 1: Out-of-order event

    try:

        engine.apply_event(events[1])

    except ValueError:

        pass

    else:

        raise AssertionError(
            "Out-of-order event accepted"
        )

    print("PASS: Out-of-order event blocked")

    # TEST 2: Initial request delivery

    result = engine.apply_event(events[0])

    assert result["status"] == "applied"

    assert len(
        workspace.state["pending_requests"]
    ) == 1

    print("PASS: Initial request queued")

    # TEST 3: Duplicate event

    duplicate = engine.apply_event(events[0])

    assert duplicate["status"] == "duplicate"

    assert len(
        workspace.state["pending_requests"]
    ) == 1

    print("PASS: Duplicate event blocked")

    # TEST 4: Complete initial delivery

    delivery = workspace.state[
        "pending_requests"
    ][0]

    assert engine.complete_delivery(
        delivery["delivery_id"]
    )

    assert not workspace.state["pending_requests"]

    print("PASS: Delivery completion persisted")

    # Prepare dependent memory

    source = engine.documents.read_document(
        "nisha", "matter-a-response"
    )

    memory = engine.memory.remember(
        "nisha",
        "Test memory based on original response.",
        [source]
    )

    # Prepare dependent approval

    proposal = engine.approvals.propose(
        "dev",
        "A",
        {
            "action": "create_task",
            "title": "Review response",
            "owner": "dev"
        },
        [{
            "document_id": source["document_id"],
            "version": source["version"]
        }]
    )

    engine.approvals.approve(
        "nisha",
        proposal["approval_id"]
    )

    # TEST 5: Apply document update
    # Isolated engine test, not full story execution.

    result = engine.apply_event(events[1])

    assert result["status"] == "applied"

    assert result["details"]["document_updates"]

    print("PASS: Document update applied")

    # TEST 6: Dependent memory invalidation

    assert memory["memory_id"] in result[
        "details"
    ]["invalidated_memories"]

    print("PASS: Dependent memory invalidated")

    # TEST 7: Dependent approval invalidation

    assert proposal["approval_id"] in result[
        "details"
    ]["invalidated_approvals"]

    assert engine.approvals.find(
        proposal["approval_id"]
    )["status"] == "stale"

    print("PASS: Outdated approval invalidated")

    # TEST 8: Persistent event cursor

    restored = EventEngine(
        WorkspaceManager(workspace.path.name)
    )

    assert restored.workspace.state[
        "event_cursor"
    ] == events[1]["sequence"]

    assert (
        restored.documents.get_active_versions()
        == engine.documents.get_active_versions()
    )

    print("PASS: Event cursor and versions restored")

    print("\n===== TEST SUMMARY =====")
    print("Total tests: 8")
    print("Passed: 8")
    print("Failed: 0")
    print("Gemini API calls: 0")

    print("\nEvent engine upgrade completed")
