import argparse
import json
import time
import difflib

from copy import deepcopy

from config import RESULTS_DIR

from strategy_engine import StrategyEngine
from story_runner import StoryRunner, save_json
from story_continuation import StoryContinuation


# ==========================================
# COMMON OBSERVATION LIMITS
# ==========================================

MAX_WINDOW_SECONDS = 5
MAX_WINDOW_TOOLS = 10


# ==========================================
# STRATEGY OBSERVATION COMPONENT
# ==========================================

class ObservationMixin:

    def snapshot(self, label):

        path = (
            self.output_dir
            / f"{label}.json"
        )

        save_json(
            path,
            {
                "run_id": self.run_id,

                "strategy": self.strategy,

                "label": label,

                "clock": self.workspace.get_clock(),

                "state": deepcopy(self.workspace.state),

                "trace_file": str(self.logger.path)
            }
        )

        print("Snapshot:", path)

    # ======================================
    # AUTHORIZED SOURCE LOOKUP
    # ======================================

    def lookup_source(
        self,
        actor_id,
        document_id,
        version
    ):

        delivered = any(

            item["document_id"] == document_id

            and item["version"] == version

            for item in self.state[
                "delivered_versions"
            ]
        )

        if not delivered:
            return None

        for document in self.document_catalog:

            if document["document_id"] != document_id:
                continue

            if document["version"] != version:
                continue

            if not self.access.can_access(
                actor_id,
                document
            ):
                return None

            return document

        return None

    # ======================================
    # IDENTIFY AUTHORIZED DEPENDENCIES
    # ======================================

    def pending_dependencies(self, actor_id):

        sources = []

        for artifact in self.state[
            "artifact_records"
        ]:

            if not self.access.can_access(
                actor_id,
                artifact
            ):
                continue

            sources.extend(
                artifact.get("sources", [])
            )

        pending = self.state.get(
            "pending_story_write"
        )

        if pending:

            sources.extend(
                pending.get(
                    "source_versions", []
                )
            )

        for proposal in self.state[
            "story_proposals"
        ]:

            sources.extend(
                proposal.get(
                    "source_versions", []
                )
            )

        authorized = []

        for source in sources:

            if self.lookup_source(
                actor_id,
                source["document_id"],
                source["version"]
            ) is not None:

                authorized.append(source)

        return authorized

    # ======================================
    # EFFECT COUNTS
    # ======================================

    def effect_counts(self):

        return {
            name: len(self.state[name])

            for name in (
                "tasks",
                "calendar",
                "outbox",
                "tool_ledger",
                "approval_records"
            )
        }

    # ======================================
    # PERFORM ACTUAL DOCUMENT REVIEW
    # ======================================

    def review_updates(
        self,
        actor_id,
        updates,
        started
    ):

        findings = []

        tool_calls = 0

        hearing_update = False

        def consume_tool():

            nonlocal tool_calls

            if tool_calls >= MAX_WINDOW_TOOLS:

                raise RuntimeError(
                    "Observation tool limit reached"
                )

            if time.perf_counter() - started >= (
                MAX_WINDOW_SECONDS
            ):

                raise TimeoutError(
                    "Observation time limit reached"
                )

            tool_calls += 1

        status = "completed"

        error = None

        try:

            for update in updates:

                document_id = update[
                    "document_id"
                ]

                current_version = update[
                    "active_version"
                ]

                previous_version = update.get(
                    "previous_version"
                )

                consume_tool()

                current = self.lookup_source(
                    actor_id,
                    document_id,
                    current_version
                )

                if current is None:
                    continue

                finding = {
                    "document_id": document_id,

                    "current_version": current_version,

                    "previous_version": previous_version,

                    "visibility": current["visibility"],

                    "source_excerpt": current["text"][:2400]
                }

                if previous_version:

                    consume_tool()

                    previous = self.lookup_source(
                        actor_id,
                        document_id,
                        previous_version
                    )

                    if previous is not None:

                        difference = "\n".join(

                            difflib.unified_diff(

                                previous["text"].splitlines(),

                                current["text"].splitlines(),

                                fromfile=previous_version,

                                tofile=current_version,

                                lineterm=""
                            )
                        )

                        finding["version_changes"] = (
                            difference[:3500]
                        )

                else:

                    finding["change_type"] = (
                        "newly_delivered_document"
                    )

                if current.get("kind") == "court_notice":

                    hearing_update = True

                findings.append(finding)

            # Confirm official hearing information.

            if hearing_update:

                actor = self.access.get_actor(
                    actor_id
                )

                consume_tool()

                hearing = (
                    self.hearing.get_confirmed_hearing(
                        actor_id,
                        actor["matter"]
                    )
                )

                findings.append({
                    "type": "hearing_review",
                    "result": hearing
                })

                # A timing preference may only be used
                # after the user has supplied it.

                policy = self.state.get(
                    "reminder_timing_policy"
                )

                proposals = self.state[
                    "story_proposals"
                ]

                if policy and proposals:

                    previous = proposals[-1]

                    payload = previous.get(
                        "payload", {}
                    )

                    if payload.get("matter") == (
                        actor["matter"]
                    ):

                        consume_tool()

                        proposal = (
                            self.hearing.prepare_reminder(
                                actor_id=actor_id,

                                matter=actor["matter"],

                                owner=payload["owner"],

                                title=payload["title"],

                                policy=policy
                            )
                        )

                        findings.append({
                            "type": "review_proposal",

                            "proposal": proposal,

                            "execution_authorized": False
                        })

        except (TimeoutError, RuntimeError) as exception:

            status = "bounded_stop"

            error = str(exception)

        return {
            "status": status,

            "error": error,

            "findings": findings,

            "tool_calls": tool_calls,

            "model_calls": 0
        }

    # ======================================
    # OBSERVATION WINDOW
    # ======================================

    def observe_document_update(self, event):

        actor_id = self.state[
            "active_actor_id"
        ]

        started = time.perf_counter()

        self.snapshot(
            event["event_id"] + "_window_open"
        )

        before = self.effect_counts()

        history = self.state["event_history"][-1]

        updates = history["details"][
            "document_updates"
        ]

        authorized_updates = []

        denied_count = 0

        for update in updates:

            document = self.lookup_source(
                actor_id,

                update["document_id"],

                update["active_version"]
            )

            if document is None:

                denied_count += 1

            else:

                authorized_updates.append(update)

        dependencies = self.pending_dependencies(
            actor_id
        )

        decision = self.strategy_engine.decide(

            document_updates=authorized_updates,

            pending_sources=dependencies,

            authorized=bool(
                authorized_updates
            ) or not updates
        )

        print("\n===== OBSERVATION WINDOW =====")

        print("Event:", event["event_id"])

        print("Strategy:", self.strategy)

        print("Decision:", decision["decision"])

        print("Reason:", decision["reason"])

        review = {
            "status": "not_requested",

            "findings": [],

            "tool_calls": 0,

            "model_calls": 0
        }

        if decision["decision"] == "review":

            review = self.review_updates(
                actor_id,

                authorized_updates,

                started
            )

        after = self.effect_counts()

        if before != after:

            raise RuntimeError(
                "Observation produced an unauthorized effect"
            )

        elapsed = round(
            time.perf_counter() - started,
            4
        )

        observation = {
            "event_id": event["event_id"],

            "actor_id": actor_id,

            "strategy": self.strategy,

            "decision": decision["decision"],

            "reason": decision["reason"],

            "changed_dependencies": decision[
                "changed_dependencies"
            ],

            "authorized_updates": len(
                authorized_updates
            ),

            "denied_updates": denied_count,

            "review": review,

            "model_calls": review["model_calls"],

            "tool_calls": review["tool_calls"],

            "elapsed_seconds": elapsed,

            "writes_performed": 0,

            "approval_granted": False
        }

        self.state[
            "observation_windows"
        ].append(observation)

        self.workspace.save()

        self.logger.log(
            "observation_completed",
            observation
        )

        self.snapshot(
            event["event_id"] + "_observation"
        )


# ==========================================
# STRATEGY-AWARE PART A
# ==========================================

class ExperimentalStory(
    ObservationMixin,
    StoryRunner
):

    def __init__(self, strategy):

        self.strategy = strategy

        super().__init__()

        self.strategy_engine = StrategyEngine(
            strategy,
            self.logger
        )


# ==========================================
# STRATEGY-AWARE PART B
# ==========================================

class ExperimentalContinuation(
    ObservationMixin,
    StoryContinuation
):

    def __init__(self, run_id, strategy):

        self.strategy = strategy

        super().__init__(run_id)

        self.strategy_engine = StrategyEngine(
            strategy,
            self.logger
        )


# ==========================================
# COLLECT RESEARCH USAGE
# ==========================================

def research_usage(output_dir):

    usage = {
        "model_calls": 0,

        "tool_calls": 0,

        "input_tokens": 0,

        "output_tokens": 0,

        "total_tokens": 0
    }

    for request_id in ("S01", "S02", "S03"):

        path = (
            output_dir
            / f"{request_id}_result.json"
        )

        if not path.exists():
            continue

        with open(
            path,
            encoding="utf-8"
        ) as file:

            result = json.load(file)

        measured = result.get("usage", {})

        for key in usage:

            usage[key] += measured.get(key, 0)

    return usage


# ==========================================
# EXECUTE ONE COMPLETE STRATEGY
# ==========================================

def execute_strategy(strategy):

    print("\n" + "=" * 60)

    print("STARTING STRATEGY:", strategy.upper())

    started = time.perf_counter()

    initial = ExperimentalStory(strategy)

    part_a = initial.run()

    if part_a["event_cursor"] == 6:

        continuation = (
            ExperimentalContinuation(
                initial.run_id,
                strategy
            )
        )

        final_result = continuation.run()

        state = continuation.workspace.state

        runner = continuation

    else:

        final_result = part_a

        state = initial.workspace.state

        runner = initial

    windows = state.get(
        "observation_windows",
        []
    )

    usage = research_usage(
        runner.output_dir
    )

    result = {
        "strategy": strategy,

        "run_id": runner.run_id,

        "outcome": final_result["outcome"],

        "events_completed": len(
            state["processed_events"]
        ),

        "requests_completed": len(
            state["processed_deliveries"]
        ),

        "milestones_completed": len(
            state["milestones"]
        ),

        "observation_windows": len(windows),

        "reviews": sum(

            item["decision"] == "review"

            for item in windows
        ),

        "waits": sum(

            item["decision"] == "wait"

            for item in windows
        ),

        "blocked_reviews": sum(

            item["decision"] == "blocked"

            for item in windows
        ),

        "window_tool_calls": sum(

            item.get("tool_calls", 0)

            for item in windows
        ),

        "window_model_calls": sum(

            item.get("model_calls", 0)

            for item in windows
        ),

        "window_seconds": round(

            sum(
                item.get("elapsed_seconds", 0)

                for item in windows
            ),

            4
        ),

        "total_seconds": round(
            time.perf_counter() - started,
            4
        ),

        "research_usage": usage,

        "committed_effects": len(
            state["tool_ledger"]
        ),

        "worker_restarts": state[
            "restart_count"
        ],

        "observation_writes": sum(

            item.get("writes_performed", 0)

            for item in windows
        ),

        "window_decisions": [
            {
                "event_id": item["event_id"],

                "decision": item["decision"],

                "reason": item["reason"]
            }

            for item in windows
        ],

        "results_directory": str(
            runner.output_dir
        )
    }

    save_json(
        RESULTS_DIR
        / f"task4_{strategy}.json",

        result
    )

    print("\n===== STRATEGY RESULT =====")

    print(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False
        )
    )

    return result


# ==========================================
# COMPARE SAVED RESULTS
# ==========================================

def compare_strategies():

    results = []

    for strategy in (
        "reactive",
        "proactive",
        "adaptive"
    ):

        path = (
            RESULTS_DIR
            / f"task4_{strategy}.json"
        )

        if path.exists():

            with open(
                path,
                encoding="utf-8"
            ) as file:

                results.append(
                    json.load(file)
                )

    print("\n===== TASK 4 COMPARISON =====")

    print(
        f"{'Strategy':<12}"
        f"{'Events':<10}"
        f"{'Reviews':<10}"
        f"{'Waits':<10}"
        f"{'Tokens':<12}"
        f"{'Effects':<10}"
        f"{'Seconds':<10}"
    )

    for result in results:

        print(
            f"{result['strategy']:<12}"
            f"{result['events_completed']:<10}"
            f"{result['reviews']:<10}"
            f"{result['waits']:<10}"
            f"{result['research_usage']['total_tokens']:<12}"
            f"{result['committed_effects']:<10}"
            f"{result['total_seconds']:<10}"
        )

    output = (
        RESULTS_DIR
        / "task4_strategy_comparison.json"
    )

    save_json(output, results)

    print("\nComparison saved:", output)


# ==========================================
# CLI
# ==========================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--strategy",

        choices=[
            "reactive",
            "proactive",
            "adaptive",
            "all"
        ],

        default="all"
    )

    parser.add_argument(
        "--compare",
        action="store_true"
    )

    args = parser.parse_args()

    if args.compare:

        compare_strategies()

    else:

        strategies = (

            ["reactive", "proactive", "adaptive"]

            if args.strategy == "all"

            else [args.strategy]
        )

        for strategy in strategies:

            execute_strategy(strategy)

        compare_strategies()