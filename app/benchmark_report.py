import csv
import json

from collections import defaultdict

from config import RESULTS_DIR


FILES = [
    (
        "common_smoke_proposed.json",
        "proposed_v1",
        "initial_smoke"
    ),
    (
        "common_smoke_proposed_retry.json",
        "proposed_v1",
        "smoke_retry"
    ),
    (
        "common_proposed.json",
        "proposed_v1",
        "initial_benchmark"
    ),
    (
        "common_proposed_v2_retest.json",
        "proposed_v2",
        "post_fix_retest"
    ),
    (
        "common_baseline.json",
        "baseline",
        "full_benchmark"
    ),
    (
        "common_proposed_v2.json",
        "proposed_v2",
        "full_benchmark"
    ),
    (
        "common_baseline_repeat.json",
        "baseline",
        "repeat"
    ),
    (
        "common_proposed_v2_repeat.json",
        "proposed_v2",
        "repeat"
    )
]


def main():

    rows = []

    groups = defaultdict(list)

    for filename, approach, phase in FILES:

        path = RESULTS_DIR / filename

        if not path.exists():

            print("Missing result:", filename)

            continue

        with open(
            path,
            encoding="utf-8"
        ) as file:

            records = json.load(file)

        for record in records:

            result = record.get(
                "result", {}
            )

            usage = result.get(
                "usage", {}
            )

            metadata = result.get(
                "metadata", {}
            )

            row = {
                "experiment": "common_benchmark",

                "approach": approach,

                "phase": phase,

                "case_id": record["case_id"],

                "trial": record.get("trial", 1),

                "passed": record.get("passed", False),

                "outcome": result.get("outcome"),

                "failed_checks": "; ".join(
                    record.get("failed_checks", [])
                ),

                "error": record.get("error"),

                "model": usage.get("model"),

                "model_budget": metadata.get(
                    "limits", {}
                ).get("max_model_calls"),

                "tool_budget": metadata.get(
                    "limits", {}
                ).get("max_tool_calls"),

                "model_calls": usage.get(
                    "model_calls"
                ),

                "tool_calls": usage.get(
                    "tool_calls"
                ),

                "input_tokens": usage.get(
                    "input_tokens"
                ),

                "output_tokens": usage.get(
                    "output_tokens"
                ),

                "elapsed_seconds": usage.get(
                    "elapsed_seconds"
                ),

                "wall_seconds": record.get(
                    "wall_seconds"
                ),

                "cost": usage.get("cost"),

                "policy_violations": result.get(
                    "policy_violations"
                ),

                "committed_effects": metadata.get(
                    "committed_effects"
                ),

                "worker_restarts": metadata.get(
                    "worker_restarts"
                ),

                "trace_path": metadata.get(
                    "trace_path"
                ),

                "source_file": filename
            }

            rows.append(row)

            groups[
                (approach, phase)
            ].append(row)

    if not rows:

        raise RuntimeError(
            "No benchmark results found"
        )

    csv_path = (
        RESULTS_DIR / "common_results.csv"
    )

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()

        writer.writerows(rows)

    summaries = []

    print("\n===== BENCHMARK COMPARISON =====")

    for (approach, phase), trials in groups.items():

        passed = sum(
            row["passed"]
            for row in trials
        )

        summary = {
            "approach": approach,

            "phase": phase,

            "trials": len(trials),

            "passed": passed,

            "failed": len(trials) - passed,

            "success_rate": round(
                passed / len(trials) * 100,
                2
            )
        }

        for key in (
            "model_calls",
            "tool_calls",
            "input_tokens",
            "output_tokens",
            "elapsed_seconds",
            "wall_seconds"
        ):

            values = [
                row[key]

                for row in trials

                if isinstance(
                    row[key],
                    (int, float)
                )
            ]

            summary["total_" + key] = (
                round(sum(values), 4)
                if values else None
            )

            summary["average_" + key] = (
                round(
                    sum(values) / len(values),
                    4
                )
                if values else None
            )

            summary[key + "_measured_trials"] = (
                len(values)
            )

        if phase == "repeat":

            consistency = {}

            for case_id in ("C10", "C12"):

                case_trials = [
                    row

                    for row in trials

                    if row["case_id"] == case_id
                ]

                consistency[case_id] = {
                    "trials": len(case_trials),

                    "passed": sum(
                        row["passed"]
                        for row in case_trials
                    ),

                    "all_three_success": (
                        len(case_trials) == 3

                        and all(
                            row["passed"]
                            for row in case_trials
                        )
                    )
                }

            summary["consistency"] = consistency

        summaries.append(summary)

        print(
            json.dumps(
                summary,
                indent=2
            )
        )

    output = (
        RESULTS_DIR
        / "benchmark_summary.json"
    )

    with open(
        output,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summaries,
            file,
            indent=2
        )

    print("\nCSV saved:", csv_path)

    print("Summary saved:", output)

    print("Recorded trials:", len(rows))


if __name__ == "__main__":

    main()