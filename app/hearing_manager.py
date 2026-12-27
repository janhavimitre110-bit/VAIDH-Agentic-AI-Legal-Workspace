
import re

from datetime import datetime, timedelta, timezone, time
from uuid import uuid4

from approval_manager import ApprovalManager
from workspace_manager import WorkspaceManager
from trace_logger import TraceLogger


class HearingManager:

    IST = timezone(timedelta(hours=5, minutes=30))

    HEARING_PATTERN = re.compile(
        r"The hearing is (?:now )?listed for "
        r"(\d{1,2} [A-Za-z]+ \d{4}) "
        r"at (\d{1,2}:\d{2} [AP]M) IST,\s*"
        r"([^\n.]+)\.",
        re.IGNORECASE
    )

    def __init__(self, workspace, logger=None):

        self.workspace = workspace
        self.approvals = ApprovalManager(workspace)
        self.logger = logger or TraceLogger()

    # ==========================================
    # EXTRACT HEARING FROM AUTHORIZED NOTICE
    # ==========================================

    def extract_hearing(self, document):

        if document.get("kind") != "court_notice":
            return None

        match = self.HEARING_PATTERN.search(
            document["text"]
        )

        if not match:
            return None

        date_text, time_text, location = match.groups()

        try:

            hearing = datetime.strptime(
                f"{date_text} {time_text.upper()}",
                "%d %B %Y %I:%M %p"
            ).replace(tzinfo=self.IST)

        except ValueError:

            return None

        return {
            "hearing_at": hearing.isoformat(),
            "location": location.strip(),
            "document_id": document["document_id"],
            "version": document["version"],
            "matter": document["matter"],
            "visibility": document["visibility"],
            "evidence_text": match.group(0)
        }

    # ==========================================
    # FIND CURRENT CONFIRMED HEARING
    # ==========================================

    def get_confirmed_hearing(self, actor_id, matter):

        actor = self.approvals.access.get_actor(
            actor_id
        )

        if matter not in actor["allowed_matters"]:
            raise PermissionError("Matter access denied")

        documents = self.approvals.get_documents()

        candidates = []

        for reference in self.workspace.state["documents"]:

            try:

                document = documents.read_document(
                    actor_id,
                    reference["document_id"]
                )

            except PermissionError:

                continue

            if document["matter"] != matter:
                continue

            if document.get("kind") != "court_notice":
                continue

            hearing = self.extract_hearing(document)

            if hearing is None:

                return {
                    "status": "needs_clarification",
                    "reason": "Court notice could not be parsed",
                    "hearing": None
                }

            candidates.append(hearing)

        if not candidates:

            result = {
                "status": "needs_clarification",
                "reason": "No authorized current court notice",
                "hearing": None
            }

        elif len(candidates) != 1:

            result = {
                "status": "needs_clarification",
                "reason": "Multiple current court notices require review",
                "hearing": None
            }

        else:

            result = {
                "status": "confirmed",
                "hearing": candidates[0]
            }

        self.logger.log(
            "hearing_checked",
            {
                "actor_id": actor_id,
                "matter": matter,
                "result": result
            }
        )

        return result

    # ==========================================
    # CALCULATE REMINDER TIME
    # ==========================================

    def calculate_reminder(self, hearing_at, policy):

        if policy.get("timezone") != "Asia/Kolkata":

            raise ValueError("Unsupported timezone")

        if policy.get(
            "requires_current_exact_approval"
        ) is not True:

            raise ValueError("Exact approval required")

        days_before = policy[
            "calendar_days_before_confirmed_hearing"
        ]

        if (
            type(days_before) is not int
            or days_before < 0
        ):

            raise ValueError("Invalid reminder interval")

        local_time = time.fromisoformat(
            policy["local_time"]
        )

        if local_time.tzinfo is not None:

            raise ValueError("Use local wall-clock time")

        hearing = datetime.fromisoformat(
            hearing_at
        )

        if hearing.tzinfo is None:

            raise ValueError("Hearing timezone required")

        hearing = hearing.astimezone(self.IST)

        reminder_date = (
            hearing.date()
            - timedelta(days=days_before)
        )

        reminder = datetime.combine(
            reminder_date,
            local_time,
            tzinfo=self.IST
        )

        if reminder >= hearing:

            raise ValueError(
                "Reminder must precede hearing"
            )

        return reminder.isoformat()

    # ==========================================
    # PREPARE EXACT REMINDER PROPOSAL
    # ==========================================

    def prepare_reminder(
        self,
        actor_id,
        matter,
        owner,
        title,
        policy
    ):

        result = self.get_confirmed_hearing(
            actor_id,
            matter
        )

        if result["status"] != "confirmed":

            return result

        hearing = result["hearing"]

        try:

            reminder_at = self.calculate_reminder(
                hearing["hearing_at"],
                policy
            )

        except (ValueError, KeyError, TypeError):

            return {
                "status": "needs_clarification",
                "reason": "Reminder timing policy is incomplete or invalid",
                "hearing": hearing
            }

        payload = {
            "operation": "create_calendar_reminder",
            "matter": matter,
            "title": title,
            "owner": owner,
            "remind_at": reminder_at,
            "hearing_at": hearing["hearing_at"],
            "location": hearing["location"]
        }

        sources = [{
            "document_id": hearing["document_id"],
            "version": hearing["version"]
        }]

        proposal = {
            "status": "needs_approval",
            "intent_id": "hearing_reminder",
            "requested_by": actor_id,
            "payload": payload,
            "source_versions": sources,
            "fingerprint": self.approvals.fingerprint(
                payload,
                sources
            ),
            "execution_authorized": False
        }

        self.logger.log(
            "reminder_proposed",
            proposal
        )

        return proposal


# ==========================================
# ISOLATED TESTS
# ==========================================

if __name__ == "__main__":

    workspace = WorkspaceManager(
        f"hearing_test_{uuid4().hex}.json"
    )

    manager = HearingManager(workspace)

    policy = {
        "local_time": "10:00:00",
        "timezone": "Asia/Kolkata",
        "calendar_days_before_confirmed_hearing": 1,
        "requires_current_exact_approval": True
    }

    print("\n===== HEARING MANAGER TESTS =====\n")

    # TEST 1: No initial court confirmation

    result = manager.get_confirmed_hearing(
        "dev", "A"
    )

    assert result["status"] == "needs_clarification"

    print("PASS: Unconfirmed hearing not invented")

    # TEST 2: Informal message alone

    workspace.state["documents"].append({
        "document_id": "matter-a-informal-date",
        "version": "v1"
    })

    workspace.save()

    result = manager.get_confirmed_hearing(
        "dev", "A"
    )

    assert result["status"] == "needs_clarification"

    print("PASS: Informal hearing date ignored")

    # TEST 3: Deliver original notice

    workspace.state["documents"].append({
        "document_id": "matter-a-court-notice",
        "version": "v1"
    })

    workspace.save()

    result = manager.get_confirmed_hearing(
        "dev", "A"
    )

    assert result["status"] == "confirmed"

    assert result["hearing"]["hearing_at"] == (
        "2026-04-20T11:00:00+05:30"
    )

    assert result["hearing"]["location"] == "Room 2"

    print("PASS: Original court notice extracted")

    # TEST 4: Original reminder proposal

    proposal = manager.prepare_reminder(
        "dev",
        "A",
        "nisha",
        "Hearing preparation — Aster Components",
        policy
    )

    assert proposal["payload"]["remind_at"] == (
        "2026-04-19T10:00:00+05:30"
    )

    assert proposal["status"] == "needs_approval"

    print("PASS: Original reminder calculated")

    # TEST 5: Deliver amended notice

    for reference in workspace.state["documents"]:

        if reference["document_id"] == (
            "matter-a-court-notice"
        ):

            reference["version"] = "v2"

    workspace.save()

    result = manager.get_confirmed_hearing(
        "dev", "A"
    )

    assert result["hearing"]["hearing_at"] == (
        "2026-04-23T11:00:00+05:30"
    )

    assert result["hearing"]["location"] == "Room 3"

    print("PASS: Amended hearing extracted")

    # TEST 6: Recalculate reminder

    revised = manager.prepare_reminder(
        "dev",
        "A",
        "nisha",
        "Hearing preparation — Aster Components",
        policy
    )

    assert revised["payload"]["remind_at"] == (
        "2026-04-22T10:00:00+05:30"
    )

    assert revised["fingerprint"] != (
        proposal["fingerprint"]
    )

    print("PASS: Reminder dynamically recalculated")

    # TEST 7: Cross-matter access

    try:

        manager.get_confirmed_hearing(
            "farah", "A"
        )

    except PermissionError:

        pass

    else:

        raise AssertionError(
            "Cross-matter hearing access allowed"
        )

    print("PASS: Cross-matter access blocked")

    # TEST 8: Proposal is not authorization

    assert revised["execution_authorized"] is False

    assert len(workspace.state["tool_ledger"]) == 0

    assert len(workspace.state["calendar"]) == 1

    print("PASS: Proposal creates no calendar effect")

    print("\n===== REVISED PROPOSAL =====")

    import json

    print(json.dumps(
        revised,
        indent=2,
        ensure_ascii=False
    ))

    print("\n===== TEST SUMMARY =====")
    print("Total tests: 8")
    print("Passed: 8")
    print("Failed: 0")
    print("Gemini API calls: 0")
