import re
from collections import Counter
from data_loader import load_jsonl


class LegalRetriever:

    def __init__(self):
        self.chunks = load_jsonl("rag/plain/chunks.jsonl")

    def tokenize(self, text):
        return re.findall(r"\b\w+\b", text.lower())

    def search(self, query, top_k=5):
        query_words = set(self.tokenize(query))
        results = []

        for chunk in self.chunks:
            words = Counter(self.tokenize(chunk["text"]))

            score = sum(
                words[word] for word in query_words
            )

            if score > 0:
                results.append({
                    "chunk_id": chunk["chunk_id"],
                    "document_id": chunk["document_id"],
                    "source_version": chunk["source_version"],
                    "source_start": chunk["source_start"],
                    "source_end": chunk["source_end"],
                    "text": chunk["text"],
                    "score": score
                })

        results.sort(
            key=lambda item: item["score"],
            reverse=True
        )

        return results[:top_k]


if __name__ == "__main__":
    retriever = LegalRetriever()

    query = "contract breach compensation"

    results = retriever.search(query, top_k=3)

    print("Query:", query)

    for result in results:
        print("\nDocument:", result["document_id"])
        print("Chunk:", result["chunk_id"])
        print("Score:", result["score"])
        print("Passage:", result["text"][:300])