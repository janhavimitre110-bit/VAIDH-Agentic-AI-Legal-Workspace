
from trace_logger import TraceLogger


class StrategyEngine:

    VALID_STRATEGIES = {
        "reactive",
        "proactive",
        "adaptive"
    }

    def __init__(
        self,
        strategy="adaptive",
        logger=None
    ):

        if strategy not in self.VALID_STRATEGIES:
            raise ValueError(
                f"Unknown strategy: {strategy}"
            )

        self.strategy = strategy
        self.logger = logger or TraceLogger()

    def decide(
        self,
        document_updates,
        pending_sources=None,
        authorized=True
    ):

        pending_sources = pending_sources or []

        pending_versions = {
            item["document_id"]: item["version"]
            for item in pending_sources
        }

        changed_dependencies = []

        for update in document_updates:

            document_id = update["document_id"]

            active_version = update.get(
                "active_version"
            )

            previous_version = update.get(
                "previous_version"
            )

            if (
                document_id in pending_versions
                and active_version is not None
                and pending_versions[document_id]
                != active_version
            ):

                changed_dependencies.append(
                    document_id
                )

            elif (
                previous_version is not None
                and active_version != previous_version
            ):

                changed_dependencies.append(
                    document_id
                )

        changed_dependencies = sorted(
            set(changed_dependencies)
        )

        if not authorized:

            decision = "blocked"
            reason = "Actor lacks required access"

        elif not document_updates:

            decision = "wait"
            reason = "No document updates available"

        elif self.strategy == "reactive":

            decision = "wait"
            reason = "Await an explicit user request"

        elif self.strategy == "proactive":

            decision = "review"
            reason = "Review every authorized update"

        elif changed_dependencies:

            decision = "review"
            reason = (
                "Existing document versions or "
                "pending dependencies have changed"
            )

        else:

            decision = "wait"
            reason = (
                "No known changed dependency; "
                "defer until an explicit request"
            )

        result = {
            "strategy": self.strategy,
            "decision": decision,
            "reason": reason,
            "changed_dependencies":
                changed_dependencies,
            "requires_approval": True,
            "external_action_authorized": False
        }

        self.logger.log(
            "strategy_decision",
            result
        )

        return result


if __name__ == "__main__":

    updates = [
        {
            "document_id": "example-document",
            "previous_version": "v1",
            "active_version": "v2"
        }
    ]

    pending_sources = [
        {
            "document_id": "example-document",
            "version": "v1"
        }
    ]

    print("\n===== STRATEGY ENGINE TESTS =====\n")

    reactive = StrategyEngine("reactive")

    result = reactive.decide(
        updates,
        pending_sources
    )

    assert result["decision"] == "wait"

    print("PASS: Reactive waits for request")

    proactive = StrategyEngine("proactive")

    result = proactive.decide(updates)

    assert result["decision"] == "review"

    print("PASS: Proactive reviews update")

    adaptive = StrategyEngine("adaptive")

    result = adaptive.decide(
        updates,
        pending_sources
    )

    assert result["decision"] == "review"

    print("PASS: Adaptive detects changed dependency")

    result = adaptive.decide([])

    assert result["decision"] == "wait"

    print("PASS: Adaptive avoids unnecessary work")

    result = adaptive.decide(
        updates,
        authorized=False
    )

    assert result["decision"] == "blocked"

    print("PASS: Unauthorized review blocked")

    result = proactive.decide(updates)

    assert result["external_action_authorized"] is False

    print("PASS: Review does not grant action approval")

    print("\n===== TEST SUMMARY =====")
    print("Total tests: 6")
    print("Passed: 6")
    print("Failed: 0")
    print("Gemini API calls: 0")
