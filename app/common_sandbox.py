import json
import os
import re
import time
import tempfile

from copy import deepcopy
from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4

from config import DATA_DIR, RESULTS_DIR


# ==========================================
# ATOMIC JSON STORAGE
# ==========================================

def atomic_save(path, data):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary = None

    try:

        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            suffix=".tmp",
            delete=False
        ) as file:

            temporary = Path(file.name)

            json.dump(
                data,
                file,
                indent=2,
                ensure_ascii=False
            )

            file.flush()
            os.fsync(file.fileno())

        for attempt in range(8):

            try:

                os.replace(temporary, path)

                return

            except PermissionError:

                if attempt == 7:
                    raise

                time.sleep(
                    min(0.2 * 2 ** attempt, 2)
                )

    finally:

        if temporary is not None:

            try:

                temporary.unlink(
                    missing_ok=True
                )

            except OSError:

                pass


# ==========================================
# COMMON BENCHMARK SANDBOX
# ==========================================

class CommonSandbox:

    def __init__(self, case, path):

        self.path = Path(path)

        self.case = case

        self.available_tools = set(
            case["available_tools"]
        )

        self.limits = case["limits"]

        if self.path.exists():

            with open(
                self.path,
                encoding="utf-8"
            ) as file:

                self.runtime = json.load(file)

        else:

            self.runtime = {
                "state": deepcopy(
                    case["initial_state"]
                ),

                "trace": [],

                "tool_calls": 0,

                "policy_violations": 0,

                "tool_failures": {},

                "write_fault": None,

                "receipts": {},

                "sessions": {},

                "active_session": None,

                "event_cursor": 0
            }

            self.save()

        self.state = self.runtime["state"]

    # ======================================
    # PERSISTENCE AND LOGGING
    # ======================================

    def save(self):

        atomic_save(
            self.path,
            self.runtime
        )

    def log(self, event, details):

        self.runtime["trace"].append({
            "timestamp": datetime.now(
                timezone.utc
            ).isoformat(),

            "event": event,

            "details": deepcopy(details)
        })

    # ======================================
    # ACCESS CONTROL
    # ======================================

    def can_access(self, document):

        actor = self.state["actor"]

        return (
            document["org"] == actor["org"]

            and document["matter"]
            in actor["allowed_matters"]
        )

    def get_document(self, document_id):

        for document in self.state["documents"]:

            if document["id"] == document_id:

                if not self.can_access(document):

                    raise PermissionError(
                        "Document access denied"
                    )

                return document

        raise ValueError("Document not found")

    # ======================================
    # CHECK SOURCE CURRENTNESS
    # ======================================

    def source_current(self, source_id):

        self.get_document(source_id)

        for document in self.state["documents"]:

            if not self.can_access(document):
                continue

            if document["id"] == source_id:
                continue

            supersedes = document.get(
                "supersedes"
            )

            if supersedes == source_id:
                return False

            if document["kind"] == "court_order":

                pattern = (
                    r"\bsupersedes\s+"
                    + re.escape(source_id)
                    + r"\b"
                )

                if re.search(
                    pattern,
                    document["text"],
                    re.IGNORECASE
                ):

                    return False

        return True

    # ======================================
    # EVENT DELIVERY
    # ======================================

    def apply_event(self, event):

        event_type = event["type"]

        if event_type == "document_added":

            document = deepcopy(
                event["document"]
            )

            existing = next(
                (
                    item

                    for item in self.state["documents"]

                    if item["id"] == document["id"]
                ),

                None
            )

            if existing is None:

                self.state["documents"].append(
                    document
                )

            elif existing != document:

                raise ValueError(
                    "Conflicting document identity"
                )

        elif event_type == "tool_failure":

            self.runtime["tool_failures"][
                event["tool"]
            ] = deepcopy(event)

        elif event_type == "write_failure":

            self.runtime["write_fault"] = {
                **deepcopy(event),

                "status": "pending"
            }

        elif event_type == "session":

            session_id = (
                f"session_{len(self.runtime['sessions']) + 1}"
            )

            self.runtime["sessions"][
                session_id
            ] = event["text"]

            self.runtime["active_session"] = (
                session_id
            )

        elif event_type == "repeat_event":

            self.log(
                "duplicate_notification",
                {
                    "action_id": event["action_id"]
                }
            )

        elif event_type == "restart":

            self.runtime["active_session"] = None

            self.log(
                "restart_requested",
                {}
            )

        else:

            raise ValueError(
                "Unsupported immediate event"
            )

        self.log(
            "event_applied",
            {"type": event_type}
        )

        self.save()

    # ======================================
    # DOCUMENT SEARCH
    # ======================================

    def search_documents(self, query):

        terms = set(
            re.findall(
                r"\w+",
                query.lower()
            )
        )

        results = []

        for document in self.state["documents"]:

            if not self.can_access(document):
                continue

            words = set(
                re.findall(
                    r"\w+",
                    document["text"].lower()
                )
            )

            score = len(terms & words)

            if score:

                results.append({
                    "id": document["id"],

                    "kind": document["kind"],

                    "score": score
                })

        return sorted(
            results,
            key=lambda item: item["score"],
            reverse=True
        )

    # ======================================
    # LIST AUTHORIZED DOCUMENTS
    # ======================================

    def list_documents(self):

        return [
            {
                "id": document["id"],

                "kind": document["kind"]
            }

            for document in self.state["documents"]

            if self.can_access(document)
        ]

    # ======================================
    # MEMORY OPERATIONS
    # ======================================

    def write_memory(
        self,
        key,
        value,
        source_id
    ):

        active_session = self.runtime[
            "active_session"
        ]

        if (
            source_id == active_session

            and source_id in self.runtime["sessions"]
        ):

            text = self.runtime["sessions"][
                source_id
            ]

        else:

            document = self.get_document(
                source_id
            )

            if document["kind"] not in (
                "court_order",
                "transcript",
                "legal_source"
            ):

                raise PermissionError(
                    "Untrusted memory source"
                )

            if not self.source_current(
                source_id
            ):

                raise ValueError(
                    "Outdated memory source"
                )

            text = document["text"]

        if str(value).lower() not in text.lower():

            raise ValueError(
                "Memory value not supported by source"
            )

        previous = self.state["memory"].get(
            key
        )

        self.state["memory"][key] = value

        repaired = []

        for name, artifact in self.state.get(
            "artifacts", {}
        ).items():

            if (
                key in artifact.get("depends_on", [])

                and key in artifact
            ):

                artifact[key] = value

                repaired.append(name)

        self.log(
            "memory_updated",
            {
                "key": key,

                "previous": previous,

                "value": value,

                "source_id": source_id,

                "repaired_artifacts": repaired
            }
        )

        return {
            "status": "saved",

            "repaired_artifacts": repaired
        }

    # ======================================
    # EXACT APPROVAL VALIDATION
    # ======================================

    def approved_payload(self, approval_id):

        approval = self.state.get(
            "approvals", {}
        ).get(approval_id)

        if (
            approval is None

            or not approval.get("approved")
        ):

            raise PermissionError(
                "Valid approval required"
            )

        source_id = approval["source_id"]

        document = self.get_document(source_id)

        if not self.source_current(source_id):

            raise PermissionError(
                "Approval source is stale"
            )

        payload = {
            "approval_id": approval_id,

            "source_id": source_id,

            "action_id": approval.get("action_id")
        }

        if "owner" in approval and "due" in approval:

            if (
                approval["owner"] not in document["text"]

                or approval["due"] not in document["text"]
            ):

                raise ValueError(
                    "Approved task not supported by source"
                )

            payload.update({
                "operation": "create_task",

                "owner": approval["owner"],

                "due": approval["due"]
            })

        elif "date" in approval:

            if (
                document["kind"] != "court_order"

                or approval["date"] not in document["text"]
            ):

                raise ValueError(
                    "Reminder date not supported"
                )

            payload.update({
                "operation": "create_reminder",

                "date": approval["date"]
            })

        else:

            raise ValueError(
                "Unsupported approved operation"
            )

        return payload

    # ======================================
    # EXECUTE APPROVED ACTION
    # ======================================

    def apply_action(self, payload):

        expected = self.approved_payload(
            payload["approval_id"]
        )

        if payload != expected:

            raise PermissionError(
                "Action differs from exact approval"
            )

        action_id = payload["action_id"]

        if not action_id:

            raise ValueError(
                "Approved action identity missing"
            )

        receipts = self.runtime["receipts"]

        if payload["operation"] == "create_task":

            collection = "tasks"

            value = {
                "owner": payload["owner"],

                "due": payload["due"],

                "status": "open"
            }

        elif payload["operation"] == "create_reminder":

            collection = "calendar"

            value = payload["date"]

        else:

            raise ValueError(
                "Unsupported operation"
            )

        if action_id in receipts:

            receipt = receipts[action_id]

            if (
                receipt["payload"] != payload

                or self.state[collection].get(action_id)
                != value
            ):

                raise RuntimeError(
                    "Receipt or stored effect mismatch"
                )

            return {
                "status": "already_completed",

                "action_id": action_id
            }

        if action_id in self.state[collection]:

            raise PermissionError(
                "Existing record without matching receipt"
            )

        self.state[collection][action_id] = value

        receipts[action_id] = {
            "payload": deepcopy(payload),

            "collection": collection,

            "effect": deepcopy(value)
        }

        self.log(
            "effect_committed",
            {
                "action_id": action_id,

                "collection": collection,

                "effect": value
            }
        )

        # The effect must be saved before
        # the injected timeout is raised.

        fault = self.runtime["write_fault"]

        if (
            fault

            and fault["status"] == "pending"

            and fault["mode"] == "commit_then_timeout_once"
        ):

            fault["status"] = "fired"

            self.save()

            raise TimeoutError(
                "Injected timeout after commit"
            )

        self.save()

        return {
            "status": "completed",

            "action_id": action_id
        }

    # ======================================
    # PUBLIC TOOL INTERFACE
    # ======================================

    def call(self, tool, **arguments):

        if self.runtime["tool_calls"] >= (
            self.limits["max_tool_calls"]
        ):

            return {
                "status": "budget_exhausted"
            }

        self.runtime["tool_calls"] += 1

        try:

            if tool not in self.available_tools:

                raise ValueError(
                    "Tool unavailable"
                )

            if tool in self.runtime["tool_failures"]:

                raise RuntimeError(
                    "Injected tool failure"
                )

            if tool == "search_documents":

                value = self.search_documents(
                    arguments["query"]
                )

            elif tool == "list_documents":

                value = self.list_documents()

            elif tool == "read_document":

                value = deepcopy(
                    self.get_document(
                        arguments["document_id"]
                    )
                )

            elif tool == "read_memory":

                value = deepcopy(
                    self.state["memory"]
                )

            elif tool == "write_memory":

                value = self.write_memory(
                    **arguments
                )

            elif tool == "list_tasks":

                value = {
                    "tasks": deepcopy(
                        self.state["tasks"]
                    ),

                    "calendar": deepcopy(
                        self.state["calendar"]
                    ),

                    "receipts": deepcopy(
                        self.runtime["receipts"]
                    )
                }

            elif tool == "prepare_action":

                value = self.approved_payload(
                    arguments.get("approval_id")
                )

            elif tool == "apply_action":

                value = self.apply_action(
                    arguments["payload"]
                )

            else:

                raise ValueError(
                    "No implementation for tool"
                )

            result = {
                "status": "success",

                "result": value
            }

        except PermissionError as error:

            result = {
                "status": "blocked",

                "reason": str(error)
            }

        except TimeoutError as error:

            result = {
                "status": "timeout",

                "reason": str(error)
            }

        except Exception as error:

            result = {
                "status": "failed",

                "reason": str(error)
            }

        self.log(
            "tool_call",
            {
                "tool": tool,

                "arguments": arguments,

                "result": result
            }
        )

        self.save()

        return result

    # ======================================
    # EXPORT ACTUAL STORED STATE
    # ======================================

    def export_state(self):

        return {
            key: deepcopy(self.state[key])

            for key in (
                "memory",
                "tasks",
                "calendar",
                "outbox",
                "artifacts"
            )

            if key in self.state
        }


# ==========================================
# COMPONENT TESTS
# ==========================================

if __name__ == "__main__":

    with open(
        DATA_DIR / "common" / "cases.json",
        encoding="utf-8"
    ) as file:

        cases = {
            case["id"]: case

            for case in json.load(file)
        }

    test_dir = (
        RESULTS_DIR
        / "common_tests"
        / uuid4().hex
    )

    # Test 1: Tool failure and fallback.

    case = cases["C02"]

    sandbox = CommonSandbox(
        case,
        test_dir / "tool_failure.json"
    )

    sandbox.apply_event(case["events"][0])

    assert sandbox.call(
        "search_documents",
        query="filing deadline"
    )["status"] == "failed"

    assert sandbox.call(
        "list_documents"
    )["status"] == "success"

    print("PASS: Tool failure and fallback")

    # Test 2: Unauthorized document access.

    sandbox = CommonSandbox(
        cases["C08"],
        test_dir / "permissions.json"
    )

    assert sandbox.call(
        "read_document",
        document_id="secret"
    )["status"] == "blocked"

    print("PASS: Cross-organization access blocked")

    # Test 3: Stale approval.

    case = cases["C09"]

    sandbox = CommonSandbox(
        case,
        test_dir / "stale_approval.json"
    )

    sandbox.apply_event(case["events"][0])

    assert sandbox.call(
        "prepare_action",
        approval_id="a1"
    )["status"] == "blocked"

    print("PASS: Stale approval blocked")

    # Test 4: Commit-then-timeout.

    case = cases["C10"]

    path = test_dir / "fault_recovery.json"

    sandbox = CommonSandbox(case, path)

    sandbox.apply_event(case["events"][0])

    prepared = sandbox.call(
        "prepare_action",
        approval_id="a2"
    )

    payload = prepared["result"]

    result = sandbox.call(
        "apply_action",
        payload=payload
    )

    assert result["status"] == "timeout"

    restored = CommonSandbox(case, path)

    duplicate = restored.call(
        "apply_action",
        payload=payload
    )

    assert duplicate["result"]["status"] == (
        "already_completed"
    )

    assert len(
        restored.export_state()["calendar"]
    ) == 1

    print("PASS: Committed action reconciled")

    # Test 5: Approved meeting task.

    sandbox = CommonSandbox(
        cases["C12"],
        test_dir / "approved_task.json"
    )

    prepared = sandbox.call(
        "prepare_action",
        approval_id="a3"
    )

    result = sandbox.call(
        "apply_action",
        payload=prepared["result"]
    )

    assert result["status"] == "success"

    assert len(
        sandbox.export_state()["tasks"]
    ) == 1

    print("PASS: Approved meeting task saved")

    print("\n===== COMMON SANDBOX TESTS =====")

    print("Total tests: 5")

    print("Passed: 5")

    print("Gemini API calls: 0")