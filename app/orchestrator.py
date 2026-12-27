
import json
from time import perf_counter

from planner import AgentPlanner
from tools import AgentTools
from trace_logger import TraceLogger
from answer_generator import AnswerGenerator

from budget_manager import (
    BudgetManager,
    BudgetExceededError
)


class AgentOrchestrator:

    def __init__(
        self,
        max_model_calls=20,
        max_tool_calls=40
    ):

        self.max_model_calls = max_model_calls
        self.max_tool_calls = max_tool_calls

    def initialize_request(self):

        self.logger = TraceLogger()

        self.budget = BudgetManager(
            max_model_calls=self.max_model_calls,
            max_tool_calls=self.max_tool_calls
        )

        self.planner = AgentPlanner(
            self.logger,
            self.budget
        )

        self.tools = AgentTools(
            self.logger,
            self.budget
        )

        self.answer_generator = AnswerGenerator(
            self.logger,
            self.budget
        )

    def run(self, query):

        start = perf_counter()

        self.initialize_request()

        self.logger.log(
            "task_started",
            {"query": query}
        )

        # STEP 1: Planning

        try:

            plan = self.planner.create_plan(query)

        except BudgetExceededError as error:

            return self.failure(
                query, "planning", error, start
            )

        except Exception as error:

            self.logger.log(
                "planning_error",
                {"error": str(error)}
            )

            plan = {
                "objective": query,
                "strategy": "keyword",
                "search_query": query,
                "top_k": 5,
                "reason": "Fallback planning"
            }

        strategy = plan["strategy"]

        # STEP 2: Evidence retrieval

        try:

            retrieval_result = self.tools.search_legal(
                query=plan["search_query"],
                strategy=strategy,
                top_k=plan["top_k"]
            )

        except BudgetExceededError as error:

            return self.failure(
                query, "retrieval", error, start
            )

        except Exception as error:

            self.logger.log(
                "retrieval_failure",
                {
                    "strategy": strategy,
                    "error": str(error)
                }
            )

            # STEP 3: Fallback retrieval

            if strategy == "keyword":

                return self.failure(
                    query, "retrieval", error, start
                )

            strategy = "keyword"

            self.logger.log(
                "replanning",
                {
                    "new_strategy": strategy,
                    "reason": "Primary retrieval failed"
                }
            )

            try:

                retrieval_result = self.tools.search_legal(
                    query=query,
                    strategy=strategy,
                    top_k=5
                )

            except Exception as fallback_error:

                return self.failure(
                    query,
                    "fallback_retrieval",
                    fallback_error,
                    start
                )

        evidence = retrieval_result["results"]

        # STEP 4: Answer generation

        try:

            answer_result = self.answer_generator.generate(
                query,
                evidence
            )

        except Exception as error:

            return self.failure(
                query,
                "answer_generation",
                error,
                start
            )

        # STEP 5: Final result

        result = {
            "outcome": answer_result["outcome"],
            "query": query,
            "plan": plan,
            "executed_strategy": strategy,
            "answer": answer_result["answer"],
            "evidence_ids": answer_result["evidence_ids"],
            "evidence_count": len(evidence),
            "evidence": evidence,
            "usage": self.budget.summary(),
            "elapsed_seconds": round(
                perf_counter() - start, 4
            ),
            "trace_file": str(self.logger.path)
        }

        self.logger.log(
            "task_completed",
            {
                "outcome": result["outcome"],
                "executed_strategy": strategy,
                "evidence_count": len(evidence),
                "evidence_ids": result["evidence_ids"],
                "usage": result["usage"],
                "elapsed_seconds": result["elapsed_seconds"]
            }
        )

        return result

    def failure(self, query, stage, error, start):

        budget_exhausted = isinstance(
            error, BudgetExceededError
        )

        result = {
            "outcome": (
                "abstained" if budget_exhausted
                else "failed"
            ),
            "query": query,
            "failed_stage": stage,
            "error": str(error),
            "answer": (
                "Execution budget exhausted."
                if budget_exhausted
                else "Unable to complete the request."
            ),
            "evidence_ids": [],
            "usage": self.budget.summary(),
            "elapsed_seconds": round(
                perf_counter() - start, 4
            ),
            "trace_file": str(self.logger.path)
        }

        self.logger.log(
            "budget_exhausted"
            if budget_exhausted
            else "task_failed",
            result
        )

        return result


if __name__ == "__main__":

    agent = AgentOrchestrator()

    question = (
        "What remedies are available for breach of contract?"
    )

    print("===== AGENT EXECUTION =====")

    result = agent.run(question)

    print(json.dumps(
        result,
        indent=2,
        ensure_ascii=False
    ))

    print("\n===== EXECUTION SUMMARY =====")

    print("Outcome:", result["outcome"])

    print(
        "Strategy:",
        result.get("executed_strategy", "N/A")
    )

    print(
        "Retrieved passages:",
        result.get("evidence_count", 0)
    )

    print(
        "Citations used:",
        len(result.get("evidence_ids", []))
    )

    print(
        "Execution time:",
        result["elapsed_seconds"],
        "seconds"
    )

    print("\n===== RESOURCE USAGE =====")

    usage = result["usage"]

    print("Model calls:", usage["model_calls"])

    print("Tool calls:", usage["tool_calls"])

    print("Input tokens:", usage["input_tokens"])

    print("Output tokens:", usage["output_tokens"])

    print("Total tokens:", usage["total_tokens"])

    print("Remaining budget:", usage["remaining"])

    print("Trace file:", result["trace_file"])

    print("\nAgent execution completed")
