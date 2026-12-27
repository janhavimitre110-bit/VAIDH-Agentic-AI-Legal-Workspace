
from time import perf_counter


class BudgetExceededError(Exception):
    pass


class BudgetManager:

    def __init__(
        self,
        max_model_calls=20,
        max_tool_calls=40
    ):

        self.max_model_calls = max_model_calls
        self.max_tool_calls = max_tool_calls

        self.model_calls = 0
        self.tool_calls = 0

        self.input_tokens = 0
        self.output_tokens = 0

        self.start_time = perf_counter()

    def consume_model_call(self):

        if self.model_calls >= self.max_model_calls:

            raise BudgetExceededError(
                "Model call budget exhausted"
            )

        self.model_calls += 1

    def consume_tool_call(self):

        if self.tool_calls >= self.max_tool_calls:

            raise BudgetExceededError(
                "Tool call budget exhausted"
            )

        self.tool_calls += 1

    def record_tokens(
        self, input_tokens=0, output_tokens=0
    ):

        self.input_tokens += input_tokens or 0
        self.output_tokens += output_tokens or 0

    def remaining(self):

        return {
            "model_calls": (
                self.max_model_calls - self.model_calls
            ),
            "tool_calls": (
                self.max_tool_calls - self.tool_calls
            )
        }

    def summary(self):

        return {
            "model_calls": self.model_calls,
            "tool_calls": self.tool_calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": (
                self.input_tokens + self.output_tokens
            ),
            "remaining": self.remaining(),
            "elapsed_seconds": round(
                perf_counter() - self.start_time, 4
            ),
            "cost": None
        }


if __name__ == "__main__":

    budget = BudgetManager(
        max_model_calls=2,
        max_tool_calls=3
    )

    budget.consume_model_call()
    budget.consume_model_call()

    assert budget.model_calls == 2

    print("PASS: Model calls tracked")

    try:

        budget.consume_model_call()

        raise AssertionError("Model budget exceeded")

    except BudgetExceededError:

        print("PASS: Model budget enforced")

    for _ in range(3):

        budget.consume_tool_call()

    assert budget.tool_calls == 3

    print("PASS: Tool calls tracked")

    try:

        budget.consume_tool_call()

        raise AssertionError("Tool budget exceeded")

    except BudgetExceededError:

        print("PASS: Tool budget enforced")

    budget.record_tokens(100, 50)

    assert budget.summary()["total_tokens"] == 150

    print("PASS: Token usage tracked")

    print("\nBudget summary:", budget.summary())

    print("\nAll 5 budget tests passed")
