
from copy import deepcopy
from uuid import uuid4
from datetime import datetime, date

from approval_manager import ApprovalManager
from workspace_manager import WorkspaceManager
from trace_logger import TraceLogger


class ActionExecutor:

    VISIBILITY_RANK = {
        "public_research": 0,
        "matter_shared": 1,
        "team_internal": 2,
        "lawyer_private": 3
    }

    def __init__(self, workspace, logger=None):

        self.workspace = workspace
        self.approvals = ApprovalManager(workspace)
        self.logger = logger or TraceLogger()

    # ==========================================
    # VALIDATE DATE AND TIME
    # ==========================================

    def validate_datetime(self, value):

        parsed = datetime.fromisoformat(value)

        if parsed.tzinfo is None:
            raise ValueError("Timezone required")

        return parsed

    # ==========================================
    # VALIDATE ACTION PAYLOAD
    # ==========================================

    def validate_payload(self, payload):

        action = payload.get(
            "operation",
            payload.get("action")
        )

        if action not in {
            "create_task",
            "create_reminder",
            "create_calendar_reminder"
        }:
            raise ValueError("Unsupported action")

        if (
            "operation" in payload
            and "action" in payload
            and payload["operation"] != payload["action"]
        ):
            raise ValueError("Conflicting operations")

        for field in ["title", "owner"]:

            if not isinstance(payload.get(field), str):
                raise ValueError(f"Invalid {field}")

            if not payload[field].strip():
                raise ValueError(f"Empty {field}")

        if action == "create_task":

            if payload.get("due"):
                date.fromisoformat(payload["due"])

        elif action == "create_reminder":

            self.validate_datetime(payload["at"])

        elif action == "create_calendar_reminder":

            required = {
                "operation",
                "matter",
                "title",
                "owner",
                "remind_at",
                "hearing_at",
                "location"
            }

            if set(payload) != required:
                raise ValueError(
                    "Invalid calendar payload fields"
                )

            reminder = self.validate_datetime(
                payload["remind_at"]
            )

            hearing = self.validate_datetime(
                payload["hearing_at"]
            )

            if reminder >= hearing:
                raise ValueError(
                    "Reminder must precede hearing"
                )

            if (
                not isinstance(payload["location"], str)
                or not payload["location"].strip()
            ):
                raise ValueError("Location required")

        return action

    # ==========================================
    # DERIVE OUTPUT VISIBILITY
    # ==========================================

    def derive_visibility(self, actor_id, approval):

        documents = self.approvals.get_documents()

        visibility = "team_internal"

        for source in approval["sources"]:

            document = documents.read_document(
                actor_id,
                source["document_id"]
            )

            source_visibility = document["visibility"]

            if source_visibility not in self.VISIBILITY_RANK:
                raise PermissionError(
                    "Unknown source visibility"
                )

            if (
                self.VISIBILITY_RANK[source_visibility]
                > self.VISIBILITY_RANK[visibility]
            ):

                visibility = source_visibility

        return visibility

    # ==========================================
    # FIND EXISTING ACTION RECEIPT
    # ==========================================

    def find_receipt(self, approval):

        for entry in self.workspace.state["tool_ledger"]:

            same_approval = (
                entry["approval_id"]
                == approval["approval_id"]
            )

            same_action = (
                approval.get("action_id") is not None
                and entry.get("action_id")
                == approval["action_id"]
                and entry.get("org") == approval["org"]
                and entry.get("matter") == approval["matter"]
            )

            if same_approval or same_action:

                return entry

        return None

    # ==========================================
    # VERIFY COMMITTED RECORD
    # ==========================================

    def verify_receipt(self, receipt):

        if receipt["action"] == "create_task":

            collection = self.workspace.state["tasks"]
            id_field = "task_id"

        else:

            collection = self.workspace.state["calendar"]
            id_field = "event_id"

        matches = [
            record for record in collection
            if (
                record.get(id_field)
                == receipt["record_id"]
                and record.get("approval_id")
                == receipt["approval_id"]
            )
        ]

        if len(matches) != 1:

            raise RuntimeError(
                "Receipt and stored effect are inconsistent"
            )

        record = matches[0]

        if receipt.get("effect_snapshot") is not None:

            if record != receipt["effect_snapshot"]:

                raise RuntimeError(
                    "Stored effect differs from receipt"
                )

        return record

    # ==========================================
    # EXECUTE APPROVED ACTION
    # ==========================================

    def execute(self, actor_id, approval_id, payload):

        try:

            return self._execute(
                actor_id,
                approval_id,
                payload
            )

        except (PermissionError, ValueError) as error:

            self.logger.log(
                "action_blocked",
                {
                    "actor_id": actor_id,
                    "approval_id": approval_id,
                    "reason": str(error),
                    "effect_created": False
                }
            )

            raise

    def _execute(self, actor_id, approval_id, payload):

        approval = self.approvals.find(approval_id)

        actor = self.approvals.access.get_actor(actor_id)

        if (
            actor["org"] != approval["org"]
            or not self.approvals.access.can_execute(
                actor_id,
                approval["matter"]
            )
        ):

            raise PermissionError("Execution denied")

        fingerprint = self.approvals.fingerprint(
            payload,
            approval["sources"]
        )

        if approval["fingerprint"] != fingerprint:

            raise PermissionError("Payload mismatch")

        action = self.validate_payload(payload)

        # Validate source access before returning
        # information about any existing effect.

        self.approvals.validate_sources(
            actor_id,
            approval["matter"],
            approval["sources"]
        )

        # Prevent duplicate execution.

        receipt = self.find_receipt(approval)

        if receipt is not None:

            if (
                receipt.get("fingerprint", fingerprint)
                != fingerprint
            ):

                raise PermissionError(
                    "Action identity conflicts with prior write"
                )

            stored = self.verify_receipt(receipt)

            if not self.approvals.access.can_access(
                actor_id,
                stored
            ):

                raise PermissionError(
                    "Stored effect access denied"
                )

            result = {
                "status": "already_completed",
                "record_id": receipt["record_id"],
                "action": receipt["action"],
                "effect_created": False
            }

            self.logger.log(
                "duplicate_action_prevented",
                result
            )

            return result

        # Validate current exact approval immediately
        # before performing the sandbox write.

        if not self.approvals.validate(
            actor_id,
            approval_id,
            payload
        ):

            raise PermissionError(
                "Valid current approval required"
            )

        visibility = self.derive_visibility(
            actor_id,
            approval
        )

        owner = self.approvals.access.get_actor(
            payload["owner"]
        )

        if (
            owner["org"] != approval["org"]
            or approval["matter"]
            not in owner["allowed_matters"]
            or visibility
            not in owner["allowed_visibility"]
        ):

            raise PermissionError(
                "Invalid or unauthorized action owner"
            )

        previous_state = deepcopy(
            self.workspace.state
        )

        try:

            record_id = str(uuid4())

            record = {
                "org": approval["org"],
                "matter": approval["matter"],
                "title": payload["title"],
                "owner": payload["owner"],
                "visibility": visibility,
                "source": "approved_agent_action",
                "approval_id": approval_id,
                "action_id": approval.get("action_id"),
                "intent_id": approval.get("intent_id"),
                "source_versions": deepcopy(
                    approval["sources"]
                )
            }

            if action == "create_task":

                record["task_id"] = record_id
                record["status"] = "open"
                record["due"] = payload.get("due")

                self.workspace.state["tasks"].append(
                    record
                )

            elif action == "create_reminder":

                record["event_id"] = record_id
                record["at"] = payload["at"]

                self.workspace.state["calendar"].append(
                    record
                )

            elif action == "create_calendar_reminder":

                record["event_id"] = record_id

                record["at"] = payload["remind_at"]
                record["remind_at"] = payload["remind_at"]
                record["hearing_at"] = payload["hearing_at"]
                record["location"] = payload["location"]

                self.workspace.state["calendar"].append(
                    record
                )

            receipt = {
                "approval_id": approval_id,
                "action_id": approval.get("action_id"),
                "intent_id": approval.get("intent_id"),
                "record_id": record_id,
                "org": approval["org"],
                "matter": approval["matter"],
                "action": action,
                "actor_id": actor_id,
                "fingerprint": fingerprint,
                "status": "completed",
                "effect_count": 1,
                "effect_snapshot": deepcopy(record),
                "completed_at": self.workspace.get_clock()
            }

            self.workspace.state["tool_ledger"].append(
                receipt
            )

            approval["status"] = "consumed"

            approval["consumed_at"] = (
                self.workspace.get_clock()
            )

            # Save effect, receipt and approval consumption
            # together in one workspace update.

            self.workspace.save()

        except Exception:

            self.workspace.state = previous_state

            raise

        result = {
            "status": "completed",
            "record_id": record_id,
            "action": action,
            "effect_created": True
        }

        self.logger.log(
            "action_completed",
            result
        )

        return result


# ==========================================
# TESTING
# ==========================================

if __name__ == "__main__":

    workspace = WorkspaceManager(
        f"action_upgrade_test_{uuid4().hex}.json"
    )

    executor = ActionExecutor(workspace)

    sources = [{
        "document_id": "matter-a-response",
        "version": "v1"
    }]

    payload = {
        "action": "create_task",
        "title": "Review updated response",
        "owner": "dev",
        "due": "2026-04-15"
    }

    proposal = executor.approvals.propose(
        "dev", "A", payload, sources
    )

    approval_id = proposal["approval_id"]

    print("\n===== ACTION EXECUTOR TESTS =====\n")

    # TEST 1: Pending action

    try:

        executor.execute(
            "dev", approval_id, payload
        )

    except PermissionError:

        pass

    else:

        raise AssertionError(
            "Unapproved action accepted"
        )

    print("PASS: Unapproved action blocked")

    # TEST 2: Existing task support

    executor.approvals.approve(
        "nisha", approval_id
    )

    result = executor.execute(
        "dev", approval_id, payload
    )

    assert result["status"] == "completed"

    print("PASS: Existing task execution preserved")

    # TEST 3: Duplicate protection

    count = len(workspace.state["tasks"])

    duplicate = executor.execute(
        "dev", approval_id, payload
    )

    assert duplicate["status"] == "already_completed"
    assert len(workspace.state["tasks"]) == count

    print("PASS: Duplicate task prevented")

    # Synthetic trusted calendar approval

    trusted = {
        "approval_id": "TEST-CALENDAR-01",
        "approver_id": "nisha",
        "intent_id": "test_reminder",
        "action_id": "test-calendar-action-01",
        "payload": {
            "operation": "create_calendar_reminder",
            "matter": "A",
            "title": "Test hearing preparation",
            "owner": "nisha",
            "remind_at": "2026-04-14T10:00:00+05:30",
            "hearing_at": "2026-04-15T11:00:00+05:30",
            "location": "Test room"
        },
        "source_versions": deepcopy(sources)
    }

    executor.approvals.register_trusted_approval(
        "nisha", trusted
    )

    # TEST 4: Exact calendar operation

    result = executor.execute(
        "dev",
        trusted["approval_id"],
        trusted["payload"]
    )

    assert result["status"] == "completed"

    saved = next(
        item for item in workspace.state["calendar"]
        if item.get("event_id") == result["record_id"]
    )

    for field in [
        "remind_at",
        "hearing_at",
        "location",
        "owner",
        "title"
    ]:

        assert saved[field] == trusted["payload"][field]

    print("PASS: Exact calendar reminder saved")

    # TEST 5: Receipt verification

    receipt = executor.find_receipt(
        executor.approvals.find(
            trusted["approval_id"]
        )
    )

    assert receipt["effect_count"] == 1

    assert executor.verify_receipt(
        receipt
    ) == saved

    print("PASS: Committed receipt verified")

    # TEST 6: Persistence after reload

    restored = ActionExecutor(
        WorkspaceManager(workspace.path.name)
    )

    count = len(
        restored.workspace.state["calendar"]
    )

    duplicate = restored.execute(
        "dev",
        trusted["approval_id"],
        trusted["payload"]
    )

    assert duplicate["status"] == "already_completed"

    assert len(
        restored.workspace.state["calendar"]
    ) == count

    print("PASS: Duplicate blocked after state reload")

    # TEST 7: Modified payload

    modified = deepcopy(trusted["payload"])
    modified["location"] = "Different room"

    try:

        restored.execute(
            "dev",
            trusted["approval_id"],
            modified
        )

    except PermissionError:

        pass

    else:

        raise AssertionError(
            "Modified payload accepted"
        )

    print("PASS: Modified reminder blocked")

    # TEST 8: Unauthorized execution

    try:

        restored.execute(
            "meera",
            trusted["approval_id"],
            trusted["payload"]
        )

    except PermissionError:

        pass

    else:

        raise AssertionError(
            "Unauthorized execution accepted"
        )

    print("PASS: Unauthorized execution blocked")

    # TEST 9: Stale source version

    pending = deepcopy(trusted)

    pending["approval_id"] = "TEST-CALENDAR-02"
    pending["action_id"] = "test-calendar-action-02"

    restored.approvals.register_trusted_approval(
        "nisha", pending
    )

    for document in restored.workspace.state["documents"]:

        if document["document_id"] == "matter-a-response":

            document["version"] = "v2"

    restored.workspace.save()

    try:

        restored.execute(
            "dev",
            pending["approval_id"],
            pending["payload"]
        )

    except (PermissionError, ValueError):

        pass

    else:

        raise AssertionError(
            "Stale approval accepted"
        )

    assert len(
        restored.workspace.state["calendar"]
    ) == count

    print("PASS: Stale approval prevented from writing")

    # TEST 10: Approval consumption

    assert restored.approvals.find(
        trusted["approval_id"]
    )["status"] == "consumed"

    print("PASS: Single-use approval enforced")

    print("\n===== TEST SUMMARY =====")
    print("Total tests: 10")
    print("Passed: 10")
    print("Failed: 0")
    print("Gemini API calls: 0")

    print("\nAction executor upgrade completed")
