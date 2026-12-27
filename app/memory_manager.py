
from uuid import uuid4
from copy import deepcopy
from workspace_manager import WorkspaceManager
from access_control import AccessControl


class MemoryManager:

    def __init__(self, workspace):

        self.workspace = workspace
        self.access = AccessControl()

    def remember(self, actor_id, text, sources):

        actor = self.access.get_actor(actor_id)

        if not sources:
            raise ValueError("Memory requires source evidence")

        visibility_levels = {
            "public_research": 0,
            "matter_shared": 1,
            "team_internal": 2,
            "lawyer_private": 3
        }

        for source in sources:

            if not self.access.can_access(actor_id, source):
                raise PermissionError("Source access denied")

        visibility = max(
            ["matter_shared"] + [
                source["visibility"]
                for source in sources
            ],
            key=lambda item: visibility_levels[item]
        )

        record = {
            "memory_id": str(uuid4()),
            "actor_id": actor_id,
            "org": actor["org"],
            "matter": actor["matter"],
            "visibility": visibility,
            "text": text,
            "version": "v1",
            "status": "active",
            "created_at": self.workspace.get_clock(),
            "source": "derived_memory",
            "sources": [
                {
                    "document_id": source["document_id"],
                    "version": source["version"]
                }
                for source in sources
            ]
        }

        self.workspace.state["memory_records"].append(
            record
        )

        self.workspace.save()

        return deepcopy(record)

    def recall(self, actor_id):

        self.access.get_actor(actor_id)

        return deepcopy([
            record
            for record in self.workspace.state["memory_records"]
            if record.get("status", "active") == "active"
            and self.access.can_access(actor_id, record)
        ])

    def invalidate(self, document_id, new_version):

        invalidated = []

        for record in self.workspace.state["memory_records"]:

            if record.get("status", "active") != "active":
                continue

            for source in record.get("sources", []):

                if (
                    source["document_id"] == document_id
                    and source["version"] != new_version
                ):

                    record["status"] = "stale"

                    record["invalidation_reason"] = (
                        f"{document_id} changed to {new_version}"
                    )

                    invalidated.append(record["memory_id"])

                    break

        self.workspace.save()

        return invalidated


if __name__ == "__main__":

    from document_manager import DocumentManager

    workspace = WorkspaceManager(
        "memory_test_state.json"
    )

    memory = MemoryManager(workspace)
    documents = DocumentManager()

    response = documents.read_document(
        "nisha",
        "matter-a-response"
    )

    record = memory.remember(
        actor_id="nisha",
        text="Test memory derived from response v1.",
        sources=[response]
    )

    print("Memory saved:", record["memory_id"])
    print("Source references:", record["sources"])

    restored = MemoryManager(
        WorkspaceManager("memory_test_state.json")
    )

    assert any(
        item["memory_id"] == record["memory_id"]
        for item in restored.recall("nisha")
    )

    print("PASS: Memory restored after reload")

    assert not any(
        item["memory_id"] == record["memory_id"]
        for item in restored.recall("farah")
    )

    print("PASS: Cross-matter memory protected")

    documents.activate_document(
        "matter-a-response", "v2"
    )

    invalidated = restored.invalidate(
        "matter-a-response", "v2"
    )

    assert record["memory_id"] in invalidated

    print("PASS: Outdated memory invalidated")

    assert not any(
        item["memory_id"] == record["memory_id"]
        for item in restored.recall("nisha")
    )

    print("PASS: Stale memory excluded")

    assert any(
        item["memory_id"] == "MEM-PRIVATE-01"
        for item in restored.recall("nisha")
    )

    print("PASS: Unrelated memory preserved")

    print("\nMemory manager tests completed")
