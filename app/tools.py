
from retrieval_manager import RetrievalManager
from resource_manager import ResourceManager
from trace_logger import TraceLogger
from budget_manager import BudgetManager


class AgentTools:

    def __init__(self, logger=None, budget=None):

        self.logger = logger or TraceLogger()

        self.retrieval = RetrievalManager()

        self.resources = ResourceManager()

        self.budget = (
            budget if budget is not None
            else BudgetManager()
        )

    def search_legal(
        self,
        query,
        strategy="keyword",
        top_k=5
    ):

        self.budget.consume_tool_call()

        self.logger.log(
            "tool_call",
            {
                "tool": "search_legal",
                "query": query,
                "strategy": strategy,
                "top_k": top_k
            }
        )

        try:

            result = self.retrieval.search(
                query,
                strategy=strategy,
                top_k=top_k
            )

            self.logger.log(
                "tool_result",
                {
                    "tool": "search_legal",
                    "status": "success",
                    "strategy": strategy,
                    "elapsed_seconds": result["elapsed_seconds"],
                    "result_count": result["result_count"],
                    "evidence_ids": [
                        item["chunk_id"]
                        for item in result["results"]
                    ]
                }
            )

            return result

        except Exception as error:

            self.logger.log(
                "tool_error",
                {
                    "tool": "search_legal",
                    "error": str(error)
                }
            )

            raise

    def list_resources(self):

        self.budget.consume_tool_call()

        self.logger.log(
            "tool_call",
            {"tool": "list_resources"}
        )

        resources = self.resources.list_resources()

        self.logger.log(
            "tool_result",
            {
                "tool": "list_resources",
                "status": "success",
                "resource_count": len(resources)
            }
        )

        return resources

    def read_annotation(
        self, resource_name, document_id
    ):

        self.budget.consume_tool_call()

        self.logger.log(
            "tool_call",
            {
                "tool": "read_annotation",
                "resource": resource_name,
                "document_id": document_id
            }
        )

        try:

            records = (
                self.resources.get_document_annotations(
                    resource_name,
                    document_id
                )
            )

            result = {
                "resource": resource_name,
                "document_id": document_id,
                "status": (
                    "success" if records
                    else "not_found"
                ),
                "record_count": len(records),
                "records": records
            }

            self.logger.log(
                "tool_result",
                {
                    "tool": "read_annotation",
                    "resource": resource_name,
                    "status": result["status"],
                    "record_count": len(records)
                }
            )

            return result

        except Exception as error:

            self.logger.log(
                "tool_error",
                {
                    "tool": "read_annotation",
                    "error": str(error)
                }
            )

            raise


if __name__ == "__main__":

    tools = AgentTools()

    resources = tools.list_resources()

    print("Available resources:", resources)

    document_id = "sc-012e230ed552c956"

    for resource in resources:

        result = tools.read_annotation(
            resource,
            document_id
        )

        print(
            resource,
            "| Status:", result["status"],
            "| Records:", result["record_count"]
        )

    print("\nBudget summary:")

    print(tools.budget.summary())
