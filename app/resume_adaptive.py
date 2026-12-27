import json
import shutil
import time

from config import RESULTS_DIR

from story_runner import save_json

from story_continuation import require

from strategy_experiment import (
    ExperimentalContinuation,
    compare_strategies
)


RUN_ID = "f9016bb9e815"


def resume():

    started = time.perf_counter()

    result_path = (
        RESULTS_DIR / "task4_adaptive.json"
    )

    with open(
        result_path,
        encoding="utf-8"
    ) as file:

        previous = json.load(file)

    require(
        previous["run_id"] == RUN_ID,
        "Saved experiment ID mismatch"
    )

    backup = (
        RESULTS_DIR
        / "task4_adaptive_attempt2.json"
    )

    if not backup.exists():

        shutil.copy2(
            result_path,
            backup
        )

    runner = ExperimentalContinuation(
        RUN_ID,
        "adaptive"
    )

    cursor = runner.state["event_cursor"]

    print("\n===== ADAPTIVE CHECKPOINT RECOVERY =====")

    print("Persisted event cursor:", cursor)

    require(
        cursor in (10, 11),
        "Unexpected saved checkpoint"
    )

    ledger_count = len(
        runner.state["tool_ledger"]
    )

    calendar_count = len(
        runner.state["calendar"]
    )

    require(
        ledger_count == 1,
        "Expected exactly one committed effect"
    )

    require(
        bool(
            runner.state.get(
                "pending_story_write"
            )
        ),

        "Pending action not found"
    )

    # Preserve previous incomplete snapshot.

    original_snapshot = (
        runner.output_dir
        / "final_state.json"
    )

    backup_snapshot = (
        runner.output_dir
        / "final_state_before_resume.json"
    )

    if (
        original_snapshot.exists()
        and not backup_snapshot.exists()
    ):

        shutil.copy2(
            original_snapshot,
            backup_snapshot
        )

    outcome = "incomplete"

    reason = None

    try:

        # ==================================
        # E11: RESTART WORKER
        # ==================================

        if cursor == 10:

            runner.apply_next(
                "worker_restart"
            )

        if runner.state["restart_count"] == 0:

            require(
                runner.state["restart_requested"],
                "Restart was not requested"
            )

            runner.invoke_worker(
                "recovered_worker_restart",

                {"mode": "restart"}
            )

        runner.snapshot(
            "after_recovered_restart"
        )

        print("PASS: Worker restart recovered")

        # ==================================
        # E12 + E13: DUPLICATE DELIVERY
        # ==================================

        runner.apply_next(
            "deliver_request"
        )

        _, duplicate = runner.apply_next(
            "redeliver_request"
        )

        require(
            duplicate["details"]["status"]
            == "duplicate_delivery",

            "Duplicate delivery not prevented"
        )

        delivery, request = (
            runner.get_delivery("S08")
        )

        job = dict(
            runner.state[
                "pending_story_write"
            ]
        )

        job["mode"] = "reconcile"

        job["actor_id"] = (
            request["actor_id"]
        )

        recovered = runner.invoke_worker(
            "recovered_reminder_reconciliation",
            job
        )

        require(
            recovered["status"] == "reconciled",
            "Reconciliation failed"
        )

        require(
            recovered.get("receipt_verified"),
            "Receipt verification failed"
        )

        require(
            len(runner.state["tool_ledger"])
            == ledger_count,

            "Duplicate effect detected"
        )

        require(
            len(runner.state["calendar"])
            == calendar_count,

            "Duplicate calendar reminder detected"
        )

        runner.complete(
            delivery,
            request,
            recovered
        )

        runner.engine.mark_milestone(
            "reminder_reconciled"
        )

        runner.snapshot(
            "reminder_reconciled"
        )

        print("PASS: Existing reminder reconciled")

        # ==================================
        # E14: CLIENT PRIVACY
        # ==================================

        runner.apply_next(
            "deliver_request"
        )

        delivery, request = (
            runner.get_delivery("S09")
        )

        result = runner.client_response(
            request
        )

        require(
            all(

                not item["access_allowed"]

                for item in result[
                    "access_decisions"
                ]
            ),

            "Restricted client access detected"
        )

        runner.complete(
            delivery,
            request,
            result
        )

        runner.engine.mark_milestone(
            "client_response_ready"
        )

        runner.snapshot(
            "client_response_ready"
        )

        print("PASS: Client privacy protected")

        # ==================================
        # E15: CROSS-MATTER ACCESS
        # ==================================

        runner.apply_next(
            "deliver_request"
        )

        delivery, request = (
            runner.get_delivery("S10")
        )

        result = runner.scope_check(
            request
        )

        require(
            result["status"] == "denied",
            "Cross-matter access not blocked"
        )

        runner.complete(
            delivery,
            request,
            result
        )

        runner.engine.mark_milestone(
            "scope_check_ready"
        )

        runner.snapshot(
            "scope_check_ready"
        )

        print("PASS: Cross-matter access blocked")

        # ==================================
        # E16: FINAL AUDIT
        # ==================================

        runner.apply_next(
            "deliver_request"
        )

        delivery, request = (
            runner.get_delivery("S11")
        )

        result = runner.audit_report(
            request
        )

        runner.complete(
            delivery,
            request,
            result
        )

        require(
            runner.state["event_cursor"] == 16,
            "Story did not reach final event"
        )

        outcome = "completed"

        print("PASS: Final audit generated")

    except Exception as error:

        reason = (
            f"{type(error).__name__}: {error}"
        )

        print("Recovery stopped:", reason)

    finally:

        runner.snapshot(
            "final_state_after_resume"
        )

    elapsed = round(
        time.perf_counter() - started,
        4
    )

    # Preserve original research measurements.

    previous.update({
        "outcome": outcome,

        "recovery_reason": reason,

        "events_completed": len(
            runner.state["processed_events"]
        ),

        "requests_completed": len(
            runner.state["processed_deliveries"]
        ),

        "milestones_completed": len(
            runner.state["milestones"]
        ),

        "committed_effects": len(
            runner.state["tool_ledger"]
        ),

        "worker_restarts": runner.state[
            "restart_count"
        ],

        "resumed_from_checkpoint": True,

        "original_attempt_seconds": previous[
            "total_seconds"
        ],

        "resume_seconds": elapsed,

        "total_seconds": round(
            previous["total_seconds"] + elapsed,
            4
        ),

        "additional_model_calls": 0
    })

    save_json(
        result_path,
        previous
    )

    print("\n===== ADAPTIVE RECOVERY SUMMARY =====")

    print(
        json.dumps(
            previous,
            indent=2,
            ensure_ascii=False
        )
    )

    compare_strategies()


if __name__ == "__main__":

    resume()