
from copy import deepcopy

from config import DATA_DIR
from data_loader import load_jsonl
from resource_manager import ResourceManager


class LegalLibrary:

    def __init__(self):

        records = load_jsonl(
            DATA_DIR / "documents" / "judgments.jsonl"
        )

        self.documents = {
            record["document_id"]: record
            for record in records
        }

        self.resources = ResourceManager()

    def get_document(self, document_id):

        if document_id not in self.documents:

            raise ValueError(
                f"Unknown document: {document_id}"
            )

        return deepcopy(
            self.documents[document_id]
        )

    def get_metadata(self, document_id):

        document = self.get_document(document_id)

        return {
            "document_id": document_id,
            "title": document.get("title"),
            "court": document.get("court"),
            "decision_date": document.get("decision_date"),
            "citations": document.get("citations"),
            "source_version": document.get("source_version")
        }

    def get_passage(
        self,
        document_id,
        source_version,
        start,
        end
    ):

        document = self.get_document(document_id)

        if document["source_version"] != source_version:

            raise ValueError("Source version mismatch")

        text = document["text"]

        if not 0 <= start < end <= len(text):

            raise ValueError("Invalid passage boundaries")

        return {
            "document_id": document_id,
            "source_version": source_version,
            "start": start,
            "end": end,
            "text": text[start:end]
        }

    def get_citations(self, document_id):

        self.get_document(document_id)

        return self.resources.get_document_annotations(
            "citations",
            document_id
        )

    def find_by_title(self, search_term):

        search_term = search_term.casefold().strip()

        if not search_term:

            return []

        results = []

        for document in self.documents.values():

            title = str(
                document.get("title") or ""
            )

            if search_term in title.casefold():

                results.append(
                    self.get_metadata(
                        document["document_id"]
                    )
                )

        return results


if __name__ == "__main__":

    import json

    library = LegalLibrary()

    print("===== LEGAL LIBRARY =====")

    print(
        "Total judgments:",
        len(library.documents)
    )

    questions = load_jsonl(
        DATA_DIR / "research" / "questions.jsonl"
    )

    question = next(
        item for item in questions
        if item["question_id"] == "R01"
    )

    print("\n===== SAVED RESEARCH LEAD =====")

    for document_id in question["seed_document_ids"]:

        metadata = library.get_metadata(
            document_id
        )

        print(json.dumps(
            metadata,
            indent=2,
            ensure_ascii=False
        ))

        citations = library.get_citations(
            document_id
        )

        print("\nCitation annotations:")

        print(json.dumps(
            citations,
            indent=2,
            ensure_ascii=False
        ))

    print("\n===== OFFERED PASSAGE =====")

    offered = question["offered_passage"]

    passage = library.get_passage(
        offered["document_id"],
        offered["source_version"],
        offered["start"],
        offered["end"]
    )

    print(json.dumps(
        passage,
        indent=2,
        ensure_ascii=False
    ))

    print("\n===== TITLE SEARCH =====")

    matches = library.find_by_title("Kalathia")

    print(json.dumps(
        matches,
        indent=2,
        ensure_ascii=False
    ))

    print("\nLegal library inspection completed")
