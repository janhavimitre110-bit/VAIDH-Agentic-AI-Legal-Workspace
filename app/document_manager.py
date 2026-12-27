
from config import DATA_DIR
from data_loader import load_json, load_jsonl
from access_control import AccessControl


class DocumentManager:

    def __init__(self):

        self.access = AccessControl()

        documents = load_jsonl(
            DATA_DIR / "story" / "documents.jsonl"
        )

        self._catalog = {
            (doc["document_id"], doc["version"]): doc
            for doc in documents
        }

        workspace = load_json(
            DATA_DIR / "story" / "initial_workspace.json"
        )

        self.active_documents = {}

        for reference in workspace["documents"]:

            self.activate_document(
                reference["document_id"],
                reference["version"]
            )

    def activate_document(self, document_id, version):

        key = (document_id, version)

        if key not in self._catalog:
            raise ValueError("Unknown document version")

        document = self._catalog[key]

        previous = self.active_documents.get(document_id)

        self.active_documents[document_id] = document

        return {
            "document_id": document_id,
            "previous_version": (
                previous["version"] if previous else None
            ),
            "active_version": version
        }

    def list_documents(self, actor_id):

        self.access.get_actor(actor_id)

        allowed = self.access.filter_documents(
            actor_id,
            list(self.active_documents.values())
        )

        return [
            {
                "document_id": doc["document_id"],
                "matter": doc["matter"],
                "version": doc["version"],
                "visibility": doc["visibility"]
            }
            for doc in allowed
        ]

    def read_document(self, actor_id, document_id):

        self.access.get_actor(actor_id)

        document = self.active_documents.get(
            document_id
        )

        if document is None:
            raise PermissionError(
                "Document unavailable or access denied"
            )

        if not self.access.can_access(
            actor_id, document
        ):
            raise PermissionError(
                "Document unavailable or access denied"
            )

        return document.copy()

    def get_active_versions(self):

        return {
            document_id: document["version"]
            for document_id, document
            in self.active_documents.items()
        }


if __name__ == "__main__":

    manager = DocumentManager()

    print("===== INITIAL DOCUMENT TEST =====")

    for actor in ("nisha", "meera", "farah"):

        documents = manager.list_documents(actor)

        print("\nActor:", actor)

        for document in documents:

            print(
                document["document_id"],
                "| Version:", document["version"]
            )

        print("Accessible documents:", len(documents))

    print("\n===== SECURITY TEST =====")

    try:

        manager.read_document(
            "farah", "matter-a-petition"
        )

        print("FAIL: Unauthorized access allowed")

    except PermissionError:

        print("PASS: Cross-matter access blocked")

    print("\n===== FUTURE DOCUMENT TEST =====")

    try:

        manager.read_document(
            "nisha", "matter-a-court-notice"
        )

        print("FAIL: Future document accessible")

    except PermissionError:

        print("PASS: Future document blocked")

    print("\n===== VERSION UPDATE TEST =====")

    # Simulate a trusted document delivery event
    update = manager.activate_document(
        "matter-a-response", "v2"
    )

    print(update)

    document = manager.read_document(
        "nisha", "matter-a-response"
    )

    print("Current response version:", document["version"])

    print("\nDocument manager tests completed")
