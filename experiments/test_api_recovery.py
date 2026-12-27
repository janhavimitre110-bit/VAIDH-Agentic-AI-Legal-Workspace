
import sys
from pathlib import Path
from unittest.mock import Mock, patch
from types import SimpleNamespace

sys.path.insert(
    0, str(Path(__file__).resolve().parent.parent / "app")
)

from google.genai import errors
from llm_client import LLMClient, LLMUnavailableError
from budget_manager import BudgetManager


def create_error(code):
    return errors.APIError(
        code,
        {
            "error": {
                "code": code,
                "message": "Simulated API failure",
                "status": "UNAVAILABLE" if code == 503
                else "INVALID_ARGUMENT"
            }
        }
    )


def create_client(max_calls=20):
    budget = BudgetManager(
        max_model_calls=max_calls,
        max_tool_calls=40
    )

    # Bypass real API client initialization
    client = LLMClient.__new__(LLMClient)

    client.budget = budget
    client.model = "test-primary-model"
    client.fallback_model = ""
    client.max_attempts = 3
    client.base_delay = 5
    client.client = Mock()

    return client


def successful_response():
    return SimpleNamespace(
        text="Simulated successful response",
        usage_metadata=SimpleNamespace(
            prompt_token_count=10,
            candidates_token_count=20,
            total_token_count=30
        )
    )


# TEST 1: Temporary 503 recovery
def test_temporary_failure():
    client = create_client()

    client.client.models.generate_content.side_effect = [
        create_error(503),
        successful_response()
    ]

    with patch("llm_client.time.sleep"):
        result = client.generate("Test prompt")

    assert result["attempts"] == 2
    assert result["retry_count"] == 1
    assert client.budget.summary()["model_calls"] == 2
    assert result["total_tokens"] == 30

    print("PASS: Temporary 503 recovery")


# TEST 2: Repeated 503 failures
def test_repeated_failure():
    client = create_client()

    client.client.models.generate_content.side_effect = (
        create_error(503)
    )

    with patch("llm_client.time.sleep"):
        try:
            client.generate("Test prompt")
        except LLMUnavailableError:
            pass
        else:
            raise AssertionError("Expected controlled failure")

    assert client.budget.summary()["model_calls"] == 3

    print("PASS: Bounded retry termination")


# TEST 3: Budget protection
def test_budget_protection():
    client = create_client(max_calls=1)

    client.client.models.generate_content.side_effect = (
        create_error(503)
    )

    with patch("llm_client.time.sleep"):
        try:
            client.generate("Test prompt")
        except LLMUnavailableError:
            pass
        else:
            raise AssertionError("Expected budget failure")

    assert client.budget.summary()["model_calls"] == 1

    print("PASS: Model call budget protection")


# TEST 4: Non-retryable error
def test_non_retryable_error():
    client = create_client()

    client.client.models.generate_content.side_effect = (
        create_error(400)
    )

    with patch("llm_client.time.sleep"):
        try:
            client.generate("Test prompt")
        except errors.APIError as error:
            assert error.code == 400
        else:
            raise AssertionError("Expected API error")

    assert client.budget.summary()["model_calls"] == 1

    print("PASS: Non-retryable error handling")


# TEST 5: Fallback model
def test_fallback_model():
    client = create_client()

    client.fallback_model = "test-fallback-model"

    client.client.models.generate_content.side_effect = [
        create_error(503),
        create_error(503),
        successful_response()
    ]

    with patch("llm_client.time.sleep"):
        result = client.generate("Test prompt")

    assert result["fallback_used"] is True
    assert result["model"] == "test-fallback-model"
    assert result["attempts"] == 3

    print("PASS: Fallback model recovery")


if __name__ == "__main__":

    print("\n===== API RECOVERY TESTS =====\n")

    test_temporary_failure()
    test_repeated_failure()
    test_budget_protection()
    test_non_retryable_error()
    test_fallback_model()

    print("\n===== TEST SUMMARY =====")
    print("Total tests: 5")
    print("Passed: 5")
    print("Failed: 0")
    print("Real API requests: 0")
    print("Real API tokens consumed: 0")
    print("\nAll API recovery tests passed!")
