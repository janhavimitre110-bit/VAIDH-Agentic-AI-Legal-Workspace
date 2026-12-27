
from uuid import uuid4

from action_executor import ActionExecutor
from workspace_manager import WorkspaceManager
from trace_logger import TraceLogger


class FaultRecovery:

    def __init__(self, workspace):

        self.workspace = workspace
        self.executor = ActionExecutor(workspace)
        self.logger = TraceLogger()

    def execute_with_fault(
        self, actor_id, approval_id, payload
    ):

        result = self.executor.execute(
            actor_id, approval_id, payload
        )

        if result["status"] == "completed":

            self.logger.log(
                "tool_timeout",
                {
                    "approval_id": approval_id,
                    "mode": "commit_then_timeout_once"
                }
            )

            raise TimeoutError(
                "Simulated timeout after successful commit"
            )

        return result

    def reconcile(self, actor_id, approval_id, payload):

        approval = self.executor.approvals.find(
            approval_id
        )

        actor = self.executor.approvals.access.get_actor(
            actor_id
        )

        if (
            actor["org"] != approval["org"]
            or not self.executor.approvals.access.can_execute(
                actor_id, approval["matter"]
            )
        ):
            raise PermissionError("Reconciliation denied")

        fingerprint = self.executor.approvals.fingerprint(
            payload, approval["sources"]
        )

        if fingerprint != approval["fingerprint"]:

            raise PermissionError("Payload mismatch")

        for entry in self.workspace.state["tool_ledger"]:

            if entry["approval_id"] != approval_id:
                continue

            collection = (
                "tasks"
                if entry["action"] == "create_task"
                else "calendar"
            )

            id_field = (
                "task_id"
                if collection == "tasks"
                else "event_id"
            )

            record_exists = any(
                record[id_field] == entry["record_id"]
                and record.get("approval_id") == approval_id
                for record in self.workspace.state[collection]
            )

            if record_exists:

                result = {
                    "status": "reconciled",
                    "record_id": entry["record_id"],
                    "duplicate_created": False
                }

                self.logger.log(
                    "action_reconciled", result
                )

                return result

            return {
                "status": "inconsistent_state",
                "record_id": entry["record_id"]
            }

        return {
            "status": "not_committed",
            "retry_requires_validation": True
        }


if __name__ == "__main__":

    workspace = WorkspaceManager(
        f"recovery_test_{uuid4().hex}.json"
    )

    recovery = FaultRecovery(workspace)

    payload = {
        "action": "create_reminder",
        "title": "Test legal review reminder",
        "owner": "dev",
        "at": "2026-04-14T10:00:00+05:30"
    }

    proposal = recovery.executor.approvals.propose(
        "dev",
        "A",
        payload,
        [{
            "document_id": "matter-a-response",
            "version": "v1"
        }]
    )

    approval_id = proposal["approval_id"]

    recovery.executor.approvals.approve(
        "nisha", approval_id
    )

    initial_count = len(workspace.state["calendar"])

    try:

        recovery.execute_with_fault(
            "dev", approval_id, payload
        )

    except TimeoutError:

        print("PASS: Commit-then-timeout simulated")

    # Simulate worker restart

    restored_workspace = WorkspaceManager(
        workspace.path.name
    )

    restored = FaultRecovery(restored_workspace)

    print("PASS: Workspace restored after restart")

    result = restored.reconcile(
        "dev", approval_id, payload
    )

    assert result["status"] == "reconciled"

    print("PASS: Previously committed action recovered")

    assert len(
        restored_workspace.state["calendar"]
    ) == initial_count + 1

    print("PASS: Exactly one reminder exists")

    repeated = restored.reconcile(
        "dev", approval_id, payload
    )

    assert repeated["record_id"] == result["record_id"]

    assert len(
        restored_workspace.state["calendar"]
    ) == initial_count + 1

    print("PASS: Repeated reconciliation is safe")

    print("\nRecovery result:", result)

    print("\nAll 5 fault recovery tests passed")
