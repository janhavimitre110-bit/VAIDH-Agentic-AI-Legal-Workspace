
import json

from difflib import unified_diff
from collections import defaultdict

from trace_logger import TraceLogger


class ContextAnalyzer:

    def __init__(self, logger=None):

        self.logger = logger or TraceLogger()

    def analyze(self, context):

        grouped = defaultdict(list)

        for document in context:

            grouped[
                document["document_id"]
            ].append(document)

        current_documents = []
        historical_documents = []
        version_changes = []

        for document_id, versions in grouped.items():

            superseded_versions = set()

            for document in versions:

                previous = document.get("supersedes")

                if isinstance(previous, str):

                    superseded_versions.add(
                        previous.split(":")[-1]
                    )

            for document in versions:

                if document["version"] in superseded_versions:

                    historical_documents.append(document)

                else:

                    current_documents.append(document)

            for newer in versions:

                previous = newer.get("supersedes")

                if not isinstance(previous, str):

                    continue

                previous_version = previous.split(":")[-1]

                older = next(
                    (
                        item for item in versions
                        if item["version"] == previous_version
                    ),
                    None
                )

                if older is None:

                    continue

                differences = list(
                    unified_diff(
                        older["text"].splitlines(),
                        newer["text"].splitlines(),
                        fromfile=(
                            document_id
                            + ":"
                            + older["version"]
                        ),
                        tofile=(
                            document_id
                            + ":"
                            + newer["version"]
                        ),
                        lineterm=""
                    )
                )

                version_changes.append({
                    "document_id": document_id,
                    "previous_version": older["version"],
                    "current_version": newer["version"],
                    "changes": differences
                })

        result = {
            "current_documents": current_documents,
            "historical_documents": historical_documents,
            "version_changes": version_changes,
            "current_count": len(current_documents),
            "historical_count": len(historical_documents),
            "comparison_count": len(version_changes)
        }

        self.logger.log(
            "context_analysis_completed",
            {
                "current_count": result["current_count"],
                "historical_count": result["historical_count"],
                "comparison_count": result["comparison_count"]
            }
        )

        return result


# ==========================================
# TEST CONTEXT ANALYSIS
# ==========================================

if __name__ == "__main__":

    from config import DATA_DIR, RESULTS_DIR
    from data_loader import load_jsonl
    from access_control import AccessControl

    questions = load_jsonl(
        DATA_DIR / "research" / "questions.jsonl"
    )

    question = next(
        item for item in questions
        if item["question_id"] == "R03"
    )

    documents = load_jsonl(
        DATA_DIR / "story" / "documents.jsonl"
    )

    access = AccessControl()

    allowed_versions = set(
        question["context_versions"]
    )

    context = []

    for document in documents:

        reference = (
            document["document_id"]
            + ":"
            + document["version"]
        )

        if reference not in allowed_versions:

            continue

        if document["matter"] != question["matter"]:

            continue

        if not access.can_access(
            question["actor_id"],
            document
        ):

            continue

        context.append(document)

    analyzer = ContextAnalyzer()

    result = analyzer.analyze(context)

    print("\n===== CONTEXT ANALYSIS =====")

    print("\nCurrent documents:")

    for document in result["current_documents"]:

        print(
            document["document_id"],
            document["version"]
        )

    print("\nHistorical documents:")

    for document in result["historical_documents"]:

        print(
            document["document_id"],
            document["version"]
        )

    print("\n===== DOCUMENT CHANGES =====")

    for comparison in result["version_changes"]:

        print("\nDocument:", comparison["document_id"])

        print(
            "Previous version:",
            comparison["previous_version"]
        )

        print(
            "Current version:",
            comparison["current_version"]
        )

        for line in comparison["changes"]:

            print(line)

    print("\n===== SUMMARY =====")

    print(
        "Current documents:",
        result["current_count"]
    )

    print(
        "Historical documents:",
        result["historical_count"]
    )

    print(
        "Version comparisons:",
        result["comparison_count"]
    )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output = RESULTS_DIR / "context_analysis_R03.json"

    with open(output, "w", encoding="utf-8") as file:

        json.dump(
            result,
            file,
            indent=2,
            ensure_ascii=False
        )

    print("\nResults saved:", output)

    print("\nContext analysis completed")
