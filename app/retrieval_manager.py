from retrieval import LegalRetriever
from semantic_retrieval import SemanticRetriever
from time import perf_counter


class RetrievalManager:

    def __init__(self):
        self.retrievers = {}

    def search(self, query, strategy="keyword", top_k=5):

        if strategy not in ("keyword", "plain", "metadata"):
            raise ValueError("Unknown retrieval strategy")

        start = perf_counter()

        if strategy not in self.retrievers:

            if strategy == "keyword":
                self.retrievers[strategy] = LegalRetriever()

            else:
                self.retrievers[strategy] = SemanticRetriever(
                    strategy
                )

        results = self.retrievers[strategy].search(
            query, top_k=top_k
        )

        elapsed = perf_counter() - start

        return {
            "query": query,
            "strategy": strategy,
            "elapsed_seconds": round(elapsed, 4),
            "result_count": len(results),
            "results": results
        }


if __name__ == "__main__":

    manager = RetrievalManager()

    query = "contract breach compensation"

    for strategy in ["keyword", "plain", "metadata"]:

        response = manager.search(
            query, strategy, top_k=3
        )

        print("\nStrategy:", response["strategy"])
        print("Time:", response["elapsed_seconds"], "seconds")
        print("Results:", response["result_count"])

        for result in response["results"]:
            print(result["chunk_id"], result["score"])