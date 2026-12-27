
import json
import argparse
import os

from config import DATA_DIR, RESULTS_DIR
from data_loader import load_jsonl
from trace_logger import TraceLogger
from budget_manager import BudgetManager, BudgetExceededError
from access_control import AccessControl

from google.genai import errors
from llm_client import LLMUnavailableError

from task_router import TaskRouter
from context_analyzer import ContextAnalyzer
from context_answer_generator import ContextAnswerGenerator
from research_agent import ResearchAgent


class ResearchController:

    def __init__(self):

        self.logger = TraceLogger()
        self.budget = BudgetManager()
        self.access = AccessControl()

        self.stage = "initialization"

        self.router = TaskRouter(
            self.logger,
            self.budget
        )

        self.analyzer = ContextAnalyzer(
            self.logger
        )

        self.context_generator = ContextAnswerGenerator(
            self.logger,
            self.budget
        )

    # ==========================================
    # SAVE JSON SAFELY
    # ==========================================

    def save_json(self, path, data):

        path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        temporary_path = path.with_suffix(".tmp")

        with open(
            temporary_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                data,
                file,
                indent=2,
                ensure_ascii=False
            )

            file.flush()
            os.fsync(file.fileno())

        os.replace(temporary_path, path)

        return path

    # ==========================================
    # SAVE EXECUTION CHECKPOINT
    # ==========================================

    def checkpoint(self, question, details=None):

        data = {
            "question_id": question["question_id"],
            "actor_id": question["actor_id"],
            "matter": question["matter"],
            "stage": self.stage,
            "details": details or {},
            "usage": self.budget.summary(),
            "trace_file": str(self.logger.path)
        }

        path = (
            RESULTS_DIR
            / "checkpoints"
            / (
                f"{question['question_id']}_"
                f"{self.logger.path.stem}.json"
            )
        )

        self.save_json(path, data)

        self.logger.log(
            "checkpoint_saved",
            {
                "stage": self.stage,
                "path": str(path)
            }
        )

        return str(path)

    # ==========================================
    # LOAD AUTHORIZED DOCUMENTS
    # ==========================================

    def load_context(self, question):

        self.budget.consume_tool_call()

        documents = load_jsonl(
            DATA_DIR / "story" / "documents.jsonl"
        )

        allowed_versions = set(
            question.get("context_versions", [])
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

            if not self.access.can_access(
                question["actor_id"],
                document
            ):
                continue

            context.append({
                "document_id": document["document_id"],
                "version": document["version"],
                "supersedes": document.get("supersedes"),
                "text": document["text"]
            })

        self.logger.log(
            "authorized_context_loaded",
            {
                "actor_id": question["actor_id"],
                "document_count": len(context),
                "references": [
                    item["document_id"]
                    + ":"
                    + item["version"]
                    for item in context
                ]
            }
        )

        return context

    # ==========================================
    # CONTEXT ANALYSIS WORKFLOW
    # ==========================================

    def run_context_analysis(self, question):

        self.stage = "context_loading"

        context = self.load_context(question)

        self.stage = "context_analysis"

        analysis = self.analyzer.analyze(context)

        self.checkpoint(
            question,
            {
                "current_documents":
                    analysis["current_count"],

                "historical_documents":
                    analysis["historical_count"],

                "version_comparisons":
                    analysis["comparison_count"]
            }
        )

        self.stage = "context_answer_generation"

        answer = self.context_generator.generate(
            question["question"],
            analysis
        )

        return {
            "outcome": answer["outcome"],
            "answer": answer["answer"],

            "evidence_ids": [],

            "context_evidence_ids": answer.get(
                "context_evidence_ids", []
            ),

            "validation_error": answer.get(
                "validation_error"
            ),

            "retrieved_count": 0,

            "current_documents":
                analysis["current_count"],

            "historical_documents":
                analysis["historical_count"],

            "version_comparisons":
                analysis["comparison_count"],

            "version_changes":
                analysis["version_changes"]
        }

    # ==========================================
    # LEGAL RESEARCH WORKFLOW
    # ==========================================

    def run_legal_research(self, question):

        self.stage = "legal_research"

        agent = ResearchAgent()

        # Share budget and execution trace.

        agent.budget = self.budget
        agent.logger = self.logger

        agent.competing.budget = self.budget
        agent.competing.logger = self.logger
        agent.competing.llm.budget = self.budget

        agent.competing.tools.budget = self.budget
        agent.competing.tools.logger = self.logger

        agent.assessor.budget = self.budget
        agent.assessor.logger = self.logger
        agent.assessor.llm.budget = self.budget

        agent.generator.budget = self.budget
        agent.generator.logger = self.logger
        agent.generator.llm.budget = self.budget

        return agent.investigate(question)

    # ==========================================
    # STRUCTURED FAILURE REPORT
    # ==========================================

    def failure_result(
        self,
        question,
        error,
        route,
        routing_reason,
        workflow
    ):

        error_type = type(error).__name__

        status_code = getattr(error, "code", None)

        budget_exhausted = (
            isinstance(error, BudgetExceededError)
            or self.budget.remaining()["model_calls"] <= 0
        )

        if budget_exhausted:

            outcome = "abstained"

            message = (
                "The available resource budget was exhausted. "
                "No unsupported answer has been generated."
            )

            retryable = False

        elif isinstance(error, LLMUnavailableError):

            outcome = "failed"

            message = (
                "The language model could not complete generation. "
                "The workflow stopped safely without inventing "
                "an answer."
            )

            retryable = True

        elif isinstance(error, errors.APIError):

            outcome = "failed"

            message = (
                "The model provider returned an API error. "
                "The workflow stopped safely."
            )

            retryable = status_code in {
                429, 500, 502, 503, 504
            }

        else:

            outcome = "failed"

            message = (
                "An unexpected execution error occurred. "
                "The workflow stopped safely."
            )

            retryable = False

        result = {
            "outcome": outcome,
            "answer": message,

            "question_id": question["question_id"],
            "question": question["question"],
            "actor_id": question["actor_id"],
            "matter": question["matter"],

            "route": route,
            "routing_reason": routing_reason,
            "executed_workflow": workflow,

            "failed_stage": self.stage,
            "error_type": error_type,
            "status_code": status_code,
            "retryable": retryable,

            "evidence_ids": [],
            "context_evidence_ids": [],
            "retrieved_count": 0,
            "version_comparisons": 0,

            "usage": self.budget.summary(),
            "trace_file": str(self.logger.path)
        }

        self.logger.log(
            "controller_failed",
            {
                "question_id": question["question_id"],
                "stage": self.stage,
                "error_type": error_type,
                "status_code": status_code,
                "outcome": outcome,
                "retryable": retryable
            }
        )

        result["checkpoint_file"] = self.checkpoint(
            question,
            {
                "outcome": outcome,
                "error_type": error_type,
                "status_code": status_code,
                "retryable": retryable
            }
        )

        return result

    # ==========================================
    # MAIN ROUTING AND EXECUTION
    # ==========================================

    def run(self, question):

        route = None
        routing_reason = None
        workflow = None

        try:

            self.stage = "task_routing"

            self.logger.log(
                "controller_started",
                {
                    "question_id": question["question_id"],
                    "actor_id": question["actor_id"],
                    "matter": question["matter"]
                }
            )

            routing = self.router.classify(
                question["question"]
            )

            route = routing["route"]
            routing_reason = routing["reason"]

            print("\n===== TASK ROUTING =====")
            print("Selected route:", route)
            print("Reason:", routing_reason)

            self.checkpoint(
                question,
                {
                    "route": route,
                    "routing_reason": routing_reason
                }
            )

            if route == "context_analysis":

                workflow = "context_analysis"

                result = self.run_context_analysis(
                    question
                )

            else:

                workflow = "integrated_legal_research"

                result = self.run_legal_research(
                    question
                )

            result["question_id"] = question["question_id"]
            result["question"] = question["question"]
            result["actor_id"] = question["actor_id"]
            result["matter"] = question["matter"]

            result["route"] = route
            result["routing_reason"] = routing_reason
            result["executed_workflow"] = workflow

            result["usage"] = self.budget.summary()

            result["trace_file"] = str(
                self.logger.path
            )

            self.stage = "finished"

            result["checkpoint_file"] = self.checkpoint(
                question,
                {
                    "outcome": result["outcome"],
                    "route": route,
                    "workflow": workflow
                }
            )

            self.logger.log(
                "controller_completed",
                {
                    "question_id": question["question_id"],
                    "route": route,
                    "workflow": workflow,
                    "outcome": result["outcome"],
                    "usage": result["usage"]
                }
            )

            return result

        except (
            LLMUnavailableError,
            BudgetExceededError,
            errors.APIError
        ) as error:

            return self.failure_result(
                question,
                error,
                route,
                routing_reason,
                workflow
            )

        except Exception as error:

            return self.failure_result(
                question,
                error,
                route,
                routing_reason,
                workflow
            )


# ==============================================
# COMMAND-LINE EXECUTION
# ==============================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--question",
        default="R03",
        choices=["R01", "R02", "R03"]
    )

    args = parser.parse_args()

    questions = load_jsonl(
        DATA_DIR / "research" / "questions.jsonl"
    )

    question = next(
        item for item in questions
        if item["question_id"] == args.question
    )

    controller = ResearchController()

    result = controller.run(question)

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    if result["outcome"] == "success":

        output = (
            RESULTS_DIR
            / f"unified_research_{args.question}.json"
        )

    else:

        output = (
            RESULTS_DIR
            / (
                f"unified_research_{args.question}_"
                f"{result['outcome']}_"
                f"{controller.logger.path.stem}.json"
            )
        )

    controller.save_json(output, result)

    print("\n===== UNIFIED RESEARCH REPORT =====")

    print("Question:", result["question_id"])
    print("Route:", result["route"])
    print("Workflow:", result["executed_workflow"])
    print("Outcome:", result["outcome"])

    print("\n", result["answer"])

    if "failed_stage" in result:

        print("\nFailed stage:", result["failed_stage"])
        print("Error type:", result["error_type"])
        print("Retryable:", result["retryable"])

    print("\n===== EXECUTION SUMMARY =====")

    print(
        "Retrieved legal passages:",
        result.get("retrieved_count", 0)
    )

    print(
        "Legal citations:",
        result.get("evidence_ids", [])
    )

    print(
        "Context citations:",
        result.get("context_evidence_ids", [])
    )

    print(
        "Version comparisons:",
        result.get("version_comparisons", 0)
    )

    print("\nUsage:", result["usage"])

    print("\nResults saved:", output)

    print(
        "\nCheckpoint:",
        result.get("checkpoint_file")
    )

    print("\nTrace:", result["trace_file"])

    print("\nUnified research finished")
