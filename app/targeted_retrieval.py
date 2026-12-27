
import re
import json

from collections import Counter

from config import DATA_DIR
from data_loader import load_jsonl
from evidence_verifier import EvidenceVerifier


class TargetedRetriever:

    def __init__(self):

        self.chunks = load_jsonl(
            DATA_DIR / "rag" / "plain" / "chunks.jsonl"
        )

        self.verifier = EvidenceVerifier()

        self.document_index = {}

        for chunk in self.chunks:

            document_id = chunk["document_id"]

            self.document_index.setdefault(
                document_id, []
            ).append(chunk)

        self.stopwords = {
            "a", "an", "the", "is", "are",
            "of", "to", "in", "and", "or",
            "for", "by", "with", "on",
            "can", "does", "what", "when",
            "whether", "that", "it"
        }

    def tokenize(self, text):

        return [
            word
            for word in re.findall(
                r"\b\w+\b",
                text.casefold()
            )
            if word not in self.stopwords
        ]

    def search(
        self,
        document_id,
        query,
        top_k=3
    ):

        if top_k <= 0:

            return []

        query_words = set(
            self.tokenize(query)
        )

        if not query_words:

            return []

        chunks = self.document_index.get(
            document_id, []
        )

        results = []

        for chunk in chunks:

            counts = Counter(
                self.tokenize(chunk["text"])
            )

            score = sum(
                min(counts[word], 3)
                for word in query_words
            )

            if score <= 0:

                continue

            evidence = {
                "chunk_id": chunk["chunk_id"],
                "document_id": chunk["document_id"],
                "source_version": chunk["source_version"],
                "source_start": chunk["source_start"],
                "source_end": chunk["source_end"],
                "text": chunk["text"],
                "score": score
            }

            results.append(evidence)

        results.sort(
            key=lambda item: item["score"],
            reverse=True
        )

        selected = results[:top_k]

        verification = self.verifier.verify_all(
            selected
        )

        return verification["accepted"]


if __name__ == "__main__":

    from citation_resolver import CitationResolver

    retriever = TargetedRetriever()

    resolver = CitationResolver()

    questions = load_jsonl(
        DATA_DIR / "research" / "questions.jsonl"
    )

    question = next(
        item for item in questions
        if item["question_id"] == "R01"
    )

    query = (
        "no dues certificate full final settlement "
        "coercion arbitration payment claim"
    )

    document_ids = set(
        question["seed_document_ids"]
    )

    for seed_id in question["seed_document_ids"]:

        citations = resolver.follow_citations(
            seed_id
        )

        for citation in citations:

            if citation["candidates"]:

                document_ids.add(
                    citation["candidates"][0]["document_id"]
                )

    print("===== TARGETED RETRIEVAL =====")

    total = 0

    for document_id in sorted(document_ids):

        metadata = resolver.library.get_metadata(
            document_id
        )

        print("\nJudgment:", metadata["title"])

        results = retriever.search(
            document_id,
            query,
            top_k=3
        )

        for result in results:

            print("\nEvidence ID:", result["chunk_id"])

            print("Score:", result["score"])

            print("Passage:", result["text"][:500])

            assert result["document_id"] == document_id

        total += len(results)

        print("\nVerified passages:", len(results))

    print("\n===== SUMMARY =====")

    print("Judgments investigated:", len(document_ids))

    print("Total verified passages:", total)

    print("Targeted retrieval completed")
