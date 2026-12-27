
import re
import json

from difflib import SequenceMatcher
from legal_library import LegalLibrary


class CitationResolver:

    def __init__(self):

        self.library = LegalLibrary()

        self.name_threshold = 0.75

    def normalize(self, text):

        text = str(text or "").casefold()

        text = re.sub(
            r"\b(vs|versus|v|limited|ltd|private|pvt)\b",
            " ",
            text
        )

        return " ".join(
            re.findall(r"[a-z0-9]+", text)
        )

    def normalize_reporter(self, text):

        return re.sub(
            r"[^a-z0-9]",
            "",
            str(text or "").casefold()
        )

    def first_party(self, text):

        parts = re.split(
            r"\b(?:vs|versus|v)\b\.?",
            str(text or ""),
            maxsplit=1,
            flags=re.IGNORECASE
        )

        return self.normalize(parts[0])

    def similarity(self, first, second):

        if not first or not second:

            return 0.0

        return SequenceMatcher(
            None, first, second
        ).ratio()

    def resolve(self, citation, source_id=None):

        case_name = citation.get("case_name", "")
        reporter = citation.get("text", "")

        normalized_name = self.normalize(case_name)

        normalized_reporter = self.normalize_reporter(
            reporter
        )

        candidates = []

        rejected = []

        for document_id, document in (
            self.library.documents.items()
        ):

            if document_id == source_id:

                continue

            title = document.get("title") or ""

            name_score = self.similarity(
                normalized_name,
                self.normalize(title)
            )

            party_score = self.similarity(
                self.first_party(case_name),
                self.first_party(title)
            )

            document_citations = str(
                document.get("citations") or ""
            ).split(",")

            reporter_match = bool(
                normalized_reporter
                and any(
                    self.normalize_reporter(item)
                    == normalized_reporter
                    for item in document_citations
                )
            )

            candidate = {
                "document_id": document_id,
                "title": title,
                "name_score": round(name_score, 4),
                "party_score": round(party_score, 4),
                "reporter_match": reporter_match
            }

            if reporter_match and name_score >= 0.60:

                candidate["confidence"] = (
                    "reporter_and_name_match"
                )

                candidates.append(candidate)

            elif (
                name_score >= self.name_threshold
                and party_score >= 0.60
            ):

                candidate["confidence"] = (
                    "probable_name_match"
                )

                candidates.append(candidate)

            elif name_score >= 0.65 or reporter_match:

                candidate["reason"] = (
                    "Insufficient citation or party agreement"
                )

                rejected.append(candidate)

        candidates.sort(
            key=lambda item: (
                item["reporter_match"],
                item["name_score"],
                item["party_score"]
            ),
            reverse=True
        )

        return {
            "cited_case": case_name,
            "reporter": reporter,
            "status": (
                "candidate_found"
                if candidates
                else "unresolved"
            ),
            "candidates": candidates[:3],
            "rejected_candidates": rejected
        }

    def follow_citations(self, document_id):

        annotations = self.library.get_citations(
            document_id
        )

        results = []

        for annotation in annotations:

            for citation in annotation.get("data", []):

                if citation.get("scope") != "cited_case":

                    continue

                results.append(
                    self.resolve(
                        citation,
                        source_id=document_id
                    )
                )

        return results


if __name__ == "__main__":

    from config import DATA_DIR
    from data_loader import load_jsonl

    resolver = CitationResolver()

    questions = load_jsonl(
        DATA_DIR / "research" / "questions.jsonl"
    )

    question = next(
        item for item in questions
        if item["question_id"] == "R01"
    )

    print("===== IMPROVED CITATION TRAVERSAL =====")

    for document_id in question["seed_document_ids"]:

        results = resolver.follow_citations(
            document_id
        )

        for result in results:

            print(json.dumps(
                result,
                indent=2,
                ensure_ascii=False
            ))

        resolved = sum(
            item["status"] == "candidate_found"
            for item in results
        )

        print("\nTotal citations:", len(results))

        print("Citations with candidates:", resolved)

        print(
            "Unresolved citations:",
            len(results) - resolved
        )

        print(
            "Rejected candidates:",
            sum(
                len(item["rejected_candidates"])
                for item in results
            )
        )

    print("\nImproved citation traversal completed")
