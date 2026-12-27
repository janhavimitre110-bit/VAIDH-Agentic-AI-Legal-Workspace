
import os
import time
import random
import logging

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from budget_manager import BudgetManager

load_dotenv()

logger = logging.getLogger(__name__)


class LLMUnavailableError(RuntimeError):
    """Raised when model generation cannot be completed."""
    pass


class LLMClient:

    def __init__(self, budget=None):

        self.budget = budget or BudgetManager()

        self.api_key = os.getenv("GEMINI_API_KEY")

        if not self.api_key:
            raise ValueError("GEMINI_API_KEY is missing")

        self.model = os.getenv(
            "GEMINI_MODEL",
            "gemini-3.5-flash-lite"
        )

        self.fallback_model = os.getenv(
            "GEMINI_FALLBACK_MODEL", ""
        ).strip()

        self.max_attempts = 3
        self.base_delay = 5

        self.client = genai.Client(
            api_key=self.api_key,
            http_options=types.HttpOptions(
                timeout=60000,
                retry_options=types.HttpRetryOptions(
                    attempts=1
                )
            )
        )

    # ==========================================
    # MODEL GENERATION WITH AUTOMATIC RETRIES
    # ==========================================

    def generate(self, prompt):

        start = time.perf_counter()
        last_error = None

        for attempt in range(1, self.max_attempts + 1):

            if self.budget.remaining()["model_calls"] <= 0:
                raise LLMUnavailableError(
                    "Model call budget exhausted"
                )

            selected_model = self.model

            if (
                attempt == self.max_attempts
                and self.fallback_model
            ):
                selected_model = self.fallback_model

            # Count every application-level attempt
            self.budget.consume_model_call()

            try:

                response = self.client.models.generate_content(
                    model=selected_model,
                    contents=prompt
                )

                usage = response.usage_metadata

                input_tokens = int(
                    getattr(usage, "prompt_token_count", 0) or 0
                )

                output_tokens = int(
                    getattr(usage, "candidates_token_count", 0) or 0
                )

                total_tokens = int(
                    getattr(usage, "total_token_count", 0)
                    or input_tokens + output_tokens
                )

                self.budget.record_tokens(
                    input_tokens,
                    output_tokens
                )

                text = response.text

                if not text or not text.strip():
                    raise LLMUnavailableError(
                        "Model returned an empty response"
                    )

                elapsed = time.perf_counter() - start

                return {
                    "text": text,
                    "model": selected_model,
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "total_tokens": total_tokens,
                    "elapsed_seconds": round(elapsed, 4),
                    "attempts": attempt,
                    "retry_count": attempt - 1,
                    "fallback_used": selected_model != self.model
                }

            except errors.APIError as error:

                last_error = error

                status_code = getattr(error, "code", None)

                retryable_codes = {
                    429, 500, 502, 503, 504
                }

                if status_code not in retryable_codes:
                    raise

                logger.warning(
                    "Gemini API error %s; model=%s; attempt=%s/%s",
                    status_code,
                    selected_model,
                    attempt,
                    self.max_attempts
                )

                if attempt >= self.max_attempts:
                    break

                if self.budget.remaining()["model_calls"] <= 0:
                    break

                delay = (
                    self.base_delay * (2 ** (attempt - 1))
                    + random.uniform(0, 1)
                )

                print(
                    f"Gemini API temporarily unavailable "
                    f"({status_code}). "
                    f"Retrying in {delay:.1f} seconds..."
                )

                time.sleep(delay)

        raise LLMUnavailableError(
            "Gemini generation failed after bounded retries "
            "or resource budget exhaustion."
        ) from last_error
