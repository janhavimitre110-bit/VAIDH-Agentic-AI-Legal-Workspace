
import sys
import json
from pathlib import Path
from time import perf_counter
from statistics import mean

BASE_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(BASE_DIR / "app"))

from config import RESULTS_DIR
from retrieval_manager import RetrievalManager
from evidence_verifier import EvidenceVerifier


def main():

    manager = RetrievalManager()
    verifier = EvidenceVerifier()

    strategies = [
        "keyword",
        "plain",
        "metadata"
    ]

    questions = [
        "What remedies are available for breach of contract?",
        "When can a no-dues certificate prevent arbitration?",
        "When can a court award liquidated damages?"
    ]

    results = []

    # Warm up all retrieval strategies

    print("===== WARM-UP =====")

    for strategy in strategies:

        start = perf_counter()

        manager.search(
            questions[0],
            strategy=strategy,
            top_k=5
        )

        print(
            strategy,
            "| Warm-up seconds:",
            round(perf_counter() - start, 4)
        )

    print("\n===== RETRIEVAL EXPERIMENT =====")

    for question in questions:

        print("\nQuestion:", question)

        for strategy in strategies:

            start = perf_counter()

            response = manager.search(
                question,
                strategy=strategy,
                top_k=5
            )

            elapsed = perf_counter() - start

            passages = response["results"]

            verification = verifier.verify_all(
                passages
            )

            unique_documents = len({
                item["document_id"]
                for item in passages
            })

            result = {
                "question": question,
                "strategy": strategy,
                "elapsed_seconds": round(elapsed, 4),
                "retrieved_passages": len(passages),
                "unique_documents": unique_documents,
                "verified_passages": (
                    verification["accepted_count"]
                ),
                "evidence_ids": [
                    item["chunk_id"]
                    for item in passages
                ]
            }

            results.append(result)

            print(
                strategy,
                "| Time:", result["elapsed_seconds"],
                "| Passages:", len(passages),
                "| Documents:", unique_documents,
                "| Verified:", result["verified_passages"]
            )

    summary = []

    print("\n===== STRATEGY COMPARISON =====")

    for strategy in strategies:

        records = [
            item for item in results
            if item["strategy"] == strategy
        ]

        item = {
            "strategy": strategy,
            "average_seconds": round(
                mean(
                    r["elapsed_seconds"]
                    for r in records
                ), 4
            ),
            "average_unique_documents": round(
                mean(
                    r["unique_documents"]
                    for r in records
                ), 2
            ),
            "total_verified_passages": sum(
                r["verified_passages"]
                for r in records
            )
        }

        summary.append(item)

        print(json.dumps(item, indent=2))

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output = RESULTS_DIR / "retrieval_comparison.json"

    with open(output, "w", encoding="utf-8") as file:

        json.dump(
            {
                "experiment": "retrieval_comparison",
                "top_k": 5,
                "warm_up": True,
                "results": results,
                "summary": summary
            },
            file,
            indent=2,
            ensure_ascii=False
        )

    print("\nResults saved:", output)

    print("Total experiments:", len(results))

    print("Retrieval comparison completed")


if __name__ == "__main__":

    main()
