
import json
from datetime import datetime, timezone
from uuid import uuid4
from config import TRACES_DIR


class TraceLogger:

    def __init__(self, run_id=None):

        self.run_id = run_id or str(uuid4())

        TRACES_DIR.mkdir(parents=True, exist_ok=True)

        self.path = TRACES_DIR / f"{self.run_id}.jsonl"

    def log(self, event_type, details):

        record = {
            "run_id": self.run_id,
            "timestamp": datetime.now(
                timezone.utc
            ).isoformat(),
            "event_type": event_type,
            "details": details
        }

        with self.path.open(
            "a", encoding="utf-8"
        ) as file:

            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False
                ) + "\n"
            )

        return record


if __name__ == "__main__":

    logger = TraceLogger()

    logger.log("plan", {
        "objective": "Test legal retrieval"
    })

    logger.log("tool_call", {
        "tool": "retrieval",
        "strategy": "keyword",
        "query": "contract breach compensation"
    })

    logger.log("completed", {
        "status": "logger_test_successful"
    })

    print("Trace logger working successfully")
    print("Trace saved to:", logger.path)
