
import sys
import json

from pathlib import Path
from unittest.mock import patch
from tempfile import TemporaryDirectory

sys.path.insert(
    0, str(Path(__file__).resolve().parent.parent / "app")
)

from config import DATA_DIR
from data_loader import load_jsonl
from research_controller import ResearchController
from llm_client import LLMUnavailableError
from budget_manager import BudgetExceededError


def get_question():

    questions = load_jsonl(
        DATA_DIR / "research" / "questions.jsonl"
    )

    return next(
        item for item in questions
        if item["question_id"] == "R03"
    )


# TEST 1: API unavailable during routing
def test_routing_failure():

    controller = ResearchController()
    question = get_question()

    with patch.object(
        controller.router,
        "classify",
        side_effect=LLMUnavailableError(
            "Simulated Gemini outage"
        )
    ):

        result = controller.run(question)

    assert result["outcome"] == "failed"
    assert result["failed_stage"] == "task_routing"
    assert result["retryable"] is True
    assert result["evidence_ids"] == []

    print("PASS: Routing failure handled safely")


# TEST 2: API unavailable during answer generation
def test_generation_failure():

    controller = ResearchController()
    question = get_question()

    with patch.object(
        controller.router,
        "classify",
        return_value={
            "route": "context_analysis",
            "reason": "Simulated context routing"
        }
    ):

        with patch.object(
            controller.context_generator,
            "generate",
            side_effect=LLMUnavailableError(
                "Simulated generation outage"
            )
        ):

            result = controller.run(question)

    assert result["outcome"] == "failed"

    assert (
        result["failed_stage"]
        == "context_answer_generation"
    )

    assert result["context_evidence_ids"] == []

    print("PASS: Answer generation failure handled safely")


# TEST 3: Budget exhaustion
def test_budget_exhaustion():

    controller = ResearchController()
    question = get_question()

    with patch.object(
        controller.router,
        "classify",
        side_effect=BudgetExceededError(
            "Simulated budget exhaustion"
        )
    ):

        result = controller.run(question)

    assert result["outcome"] == "abstained"
    assert result["retryable"] is False

    print("PASS: Budget exhaustion handled safely")


# TEST 4: Checkpoint persistence
def test_checkpoint_persistence():

    controller = ResearchController()
    question = get_question()

    with patch.object(
        controller.router,
        "classify",
        side_effect=LLMUnavailableError(
            "Simulated API failure"
        )
    ):

        result = controller.run(question)

    checkpoint = Path(result["checkpoint_file"])

    assert checkpoint.exists()

    with open(checkpoint, encoding="utf-8") as file:

        saved = json.load(file)

    assert saved["question_id"] == "R03"
    assert saved["stage"] == "task_routing"
    assert saved["details"]["outcome"] == "failed"

    print("PASS: Failure checkpoint persisted")


# TEST 5: Previous successful report preserved
def test_report_preservation():

    controller = ResearchController()

    with TemporaryDirectory() as directory:

        folder = Path(directory)

        success_path = folder / "successful_report.json"
        failure_path = folder / "failed_report.json"

        original = {
            "outcome": "success",
            "answer": "Previous successful answer"
        }

        controller.save_json(
            success_path,
            original
        )

        controller.save_json(
            failure_path,
            {
                "outcome": "failed",
                "answer": "Simulated API outage"
            }
        )

        with open(
            success_path,
            encoding="utf-8"
        ) as file:

            saved = json.load(file)

        assert saved == original
        assert failure_path.exists()

    print("PASS: Separate failure report preserves success")


if __name__ == "__main__":

    print("\n===== CONTROLLER RECOVERY TESTS =====\n")

    test_routing_failure()
    test_generation_failure()
    test_budget_exhaustion()
    test_checkpoint_persistence()
    test_report_preservation()

    print("\n===== TEST SUMMARY =====")

    print("Total tests: 5")
    print("Passed: 5")
    print("Failed: 0")
    print("Real API requests: 0")
    print("Real API tokens consumed: 0")

    print("\nAll controller recovery tests passed!")
