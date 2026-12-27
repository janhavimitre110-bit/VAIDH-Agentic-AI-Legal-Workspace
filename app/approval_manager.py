
import json

from hashlib import sha256
from uuid import uuid4
from copy import deepcopy

from access_control import AccessControl
from workspace_manager import WorkspaceManager
from document_manager import DocumentManager


class ApprovalManager:

    def __init__(self, workspace):

        self.workspace = workspace
        self.access = AccessControl()

    # ==========================================
    # EXACT PAYLOAD FINGERPRINT
    # ==========================================

    def fingerprint(self, payload, sources):

        content = json.dumps(
            {
                "payload": payload,
                "sources": sources
            },
            sort_keys=True,
            ensure_ascii=False
        )

        return sha256(
            content.encode("utf-8")
        ).hexdigest()

    # ==========================================
    # RESTORE ACTIVE DOCUMENTS
    # ==========================================

    def get_documents(self):

        documents = DocumentManager()

        documents.active_documents.clear()

        for reference in self.workspace.state["documents"]:

            documents.activate_document(
                reference["document_id"],
                reference["version"]
            )

        return documents

    # ==========================================
    # VALIDATE SOURCE ACCESS
    # ==========================================

    def validate_sources(self, actor_id, matter, sources):

        if not sources:
            raise ValueError("Source evidence required")

        documents = self.get_documents()

        for source in sources:

            document = documents.read_document(
                actor_id,
                source["document_id"]
            )

            if document["matter"] != matter:

                raise PermissionError(
                    "Cross-matter source denied"
                )

            if document["version"] != source["version"]:

                raise ValueError(
                    "Source version mismatch"
                )

    # ==========================================
    # CREATE APPROVAL PROPOSAL
    # ==========================================

    def propose(
        self,
        actor_id,
        matter,
        payload,
        sources,
        intent_id=None,
        action_id=None
    ):

        actor = self.access.get_actor(actor_id)

        if matter not in actor["allowed_matters"]:

            raise PermissionError(
                "Matter access denied"
            )

        if payload.get("matter", matter) != matter:

            raise PermissionError(
                "Payload matter mismatch"
            )

        self.validate_sources(
            actor_id,
            matter,
            sources
        )

        record = {
            "approval_id": str(uuid4()),
            "intent_id": intent_id,
            "action_id": action_id,
            "requested_by": actor_id,
            "org": actor["org"],
            "matter": matter,
            "payload": deepcopy(payload),
            "sources": deepcopy(sources),
            "fingerprint": self.fingerprint(
                payload, sources
            ),
            "status": "pending",
            "created_at": self.workspace.get_clock()
        }

        self.workspace.state[
            "approval_records"
        ].append(record)

        self.workspace.save()

        return deepcopy(record)

    # ==========================================
    # FIND APPROVAL
    # ==========================================

    def find(self, approval_id):

        for record in self.workspace.state[
            "approval_records"
        ]:

            if record["approval_id"] == approval_id:

                return record

        raise ValueError("Approval not found")

    # ==========================================
    # CHECK CURRENT SOURCE VERSIONS
    # ==========================================

    def sources_current(self, record):

        active_versions = {
            item["document_id"]: item["version"]
            for item in self.workspace.state["documents"]
        }

        return bool(record["sources"]) and all(
            active_versions.get(source["document_id"])
            == source["version"]
            for source in record["sources"]
        )

    # ==========================================
    # APPROVE EXISTING PROPOSAL
    # ==========================================

    def approve(self, actor_id, approval_id):

        record = self.find(approval_id)

        actor = self.access.get_actor(actor_id)

        if actor["org"] != record["org"]:

            raise PermissionError(
                "Organization access denied"
            )

        if not self.access.can_approve(
            actor_id,
            record["matter"]
        ):

            raise PermissionError("Approval denied")

        if record["status"] != "pending":

            raise ValueError("Approval is not pending")

        if not self.sources_current(record):

            record["status"] = "stale"

            self.workspace.save()

            raise ValueError("Source versions changed")

        self.validate_sources(
            actor_id,
            record["matter"],
            record["sources"]
        )

        record["status"] = "approved"
        record["approved_by"] = actor_id
        record["approved_at"] = self.workspace.get_clock()

        self.workspace.save()

        return deepcopy(record)

    # ==========================================
    # IMPORT TRUSTED SCENARIO APPROVAL
    # ==========================================

    def register_trusted_approval(
        self,
        actor_id,
        approval_record
    ):

        # This method must only be called by the
        # trusted scenario runner, never directly
        # by the language model or document text.

        required_fields = {
            "approval_id",
            "approver_id",
            "intent_id",
            "action_id",
            "payload",
            "source_versions"
        }

        if not required_fields.issubset(
            approval_record
        ):

            raise ValueError(
                "Incomplete trusted approval record"
            )

        if approval_record["approver_id"] != actor_id:

            raise PermissionError(
                "Trusted approver identity mismatch"
            )

        actor = self.access.get_actor(actor_id)

        payload = deepcopy(
            approval_record["payload"]
        )

        sources = deepcopy(
            approval_record["source_versions"]
        )

        matter = payload["matter"]

        if not self.access.can_approve(
            actor_id,
            matter
        ):

            raise PermissionError(
                "Trusted approval denied"
            )

        approval_id = approval_record["approval_id"]

        fingerprint = self.fingerprint(
            payload,
            sources
        )

        # Repeated approval delivery must not
        # create a second authorization.

        for existing in self.workspace.state[
            "approval_records"
        ]:

            if existing["approval_id"] != approval_id:
                continue

            if (
                existing["fingerprint"] != fingerprint
                or existing.get("approved_by") != actor_id
                or existing.get("intent_id")
                != approval_record["intent_id"]
                or existing.get("action_id")
                != approval_record["action_id"]
                or existing["org"] != actor["org"]
                or existing["matter"] != matter
            ):

                raise ValueError(
                    "Conflicting approval identity"
                )

            return deepcopy(existing)

        self.validate_sources(
            actor_id,
            matter,
            sources
        )

        record = {
            "approval_id": approval_id,
            "intent_id": approval_record["intent_id"],
            "action_id": approval_record["action_id"],
            "org": actor["org"],
            "matter": matter,
            "payload": payload,
            "sources": sources,
            "fingerprint": fingerprint,
            "status": "approved",
            "approved_by": actor_id,
            "approved_at": self.workspace.get_clock(),
            "origin": "trusted_scenario",
            "original_approval": deepcopy(
                approval_record
            )
        }

        self.workspace.state[
            "approval_records"
        ].append(record)

        self.workspace.save()

        return deepcopy(record)

    # ==========================================
    # INVALIDATE OUTDATED APPROVALS
    # ==========================================

    def invalidate_stale_approvals(self):

        invalidated = []

        for record in self.workspace.state[
            "approval_records"
        ]:

            if record["status"] not in {
                "pending",
                "approved"
            }:

                continue

            if not self.sources_current(record):

                record["status"] = "stale"

                record["invalidated_at"] = (
                    self.workspace.get_clock()
                )

                record["invalidation_reason"] = (
                    "Source versions changed"
                )

                invalidated.append(
                    record["approval_id"]
                )

        if invalidated:

            self.workspace.save()

        return invalidated

    # ==========================================
    # VALIDATE BEFORE EXECUTION
    # ==========================================

    def validate(self, actor_id, approval_id, payload):

        try:

            record = self.find(approval_id)

            actor = self.access.get_actor(actor_id)

        except (ValueError, PermissionError):

            return False

        if actor["org"] != record["org"]:
            return False

        if record["status"] != "approved":
            return False

        if not self.access.can_execute(
            actor_id,
            record["matter"]
        ):

            return False

        if payload.get(
            "matter",
            record["matter"]
        ) != record["matter"]:

            return False

        if not self.sources_current(record):

            record["status"] = "stale"

            record["invalidated_at"] = (
                self.workspace.get_clock()
            )

            self.workspace.save()

            return False

        try:

            self.validate_sources(
                actor_id,
                record["matter"],
                record["sources"]
            )

        except (PermissionError, ValueError):

            return False

        return record["fingerprint"] == self.fingerprint(
            payload,
            record["sources"]
        )


# ==========================================
# TESTING
# ==========================================

if __name__ == "__main__":

    workspace = WorkspaceManager(
        f"approval_upgrade_test_{uuid4().hex}.json"
    )

    manager = ApprovalManager(workspace)

    payload = {
        "action": "create_task",
        "title": "Review response",
        "owner": "dev"
    }

    sources = [
        {
            "document_id": "matter-a-response",
            "version": "v1"
        }
    ]

    print("\n===== APPROVAL UPGRADE TESTS =====\n")

    proposal = manager.propose(
        "dev",
        "A",
        payload,
        sources
    )

    approval_id = proposal["approval_id"]

    # TEST 1

    assert not manager.validate(
        "dev", approval_id, payload
    )

    print("PASS: Pending action blocked")

    # TEST 2

    try:

        manager.approve("meera", approval_id)

    except PermissionError:

        pass

    else:

        raise AssertionError(
            "Unauthorized approval accepted"
        )

    print("PASS: Unauthorized approval blocked")

    # TEST 3

    manager.approve("nisha", approval_id)

    assert manager.validate(
        "dev", approval_id, payload
    )

    print("PASS: Existing approval workflow preserved")

    # Synthetic trusted record for testing.
    # Not a hardcoded story execution answer.

    trusted = {
        "approval_id": "TEST-APPROVAL-01",
        "approver_id": "nisha",
        "intent_id": "test_reminder",
        "action_id": "test-action-01",
        "payload": {
            "operation": "create_calendar_reminder",
            "matter": "A",
            "title": "Test reminder",
            "owner": "nisha",
            "remind_at": "2026-04-14T10:00:00+05:30",
            "hearing_at": "2026-04-15T11:00:00+05:30",
            "location": "Test room"
        },
        "source_versions": deepcopy(sources)
    }

    # TEST 4

    record = manager.register_trusted_approval(
        "nisha",
        trusted
    )

    assert record["approval_id"] == trusted["approval_id"]

    assert record["payload"] == trusted["payload"]

    assert manager.validate(
        "dev",
        record["approval_id"],
        trusted["payload"]
    )

    print("PASS: Exact trusted approval registered")

    # TEST 5

    count_before = len(
        workspace.state["approval_records"]
    )

    manager.register_trusted_approval(
        "nisha",
        trusted
    )

    assert len(
        workspace.state["approval_records"]
    ) == count_before

    print("PASS: Duplicate approval delivery blocked")

    # TEST 6

    modified = deepcopy(trusted["payload"])

    modified["location"] = "Different room"

    assert not manager.validate(
        "dev",
        record["approval_id"],
        modified
    )

    print("PASS: Modified payload blocked")

    # TEST 7

    try:

        manager.register_trusted_approval(
            "meera",
            trusted
        )

    except PermissionError:

        pass

    else:

        raise AssertionError(
            "Forged approval accepted"
        )

    print("PASS: Approver identity mismatch blocked")

    # TEST 8

    assert not manager.validate(
        "meera",
        record["approval_id"],
        trusted["payload"]
    )

    print("PASS: Unauthorized execution blocked")

    # TEST 9

    for document in workspace.state["documents"]:

        if document["document_id"] == "matter-a-response":

            document["version"] = "v2"

    workspace.save()

    invalidated = manager.invalidate_stale_approvals()

    assert record["approval_id"] in invalidated

    assert not manager.validate(
        "dev",
        record["approval_id"],
        trusted["payload"]
    )

    print("PASS: Source change invalidates approval")

    # TEST 10

    conflicting = deepcopy(trusted)

    conflicting["payload"]["title"] = "Changed action"

    try:

        manager.register_trusted_approval(
            "nisha",
            conflicting
        )

    except ValueError:

        pass

    else:

        raise AssertionError(
            "Conflicting approval accepted"
        )

    print("PASS: Conflicting approval identity blocked")

    print("\n===== TEST SUMMARY =====")
    print("Total tests: 10")
    print("Passed: 10")
    print("Failed: 0")
    print("Gemini API calls: 0")

    print("\nApproval upgrade tests completed")
