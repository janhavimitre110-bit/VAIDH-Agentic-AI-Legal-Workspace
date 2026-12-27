# Task 1 addendum — matched orchestration comparison

This addendum supplements the existing historical retrieval profiles and
common benchmarks. It does not replace the original data, app modules,
or benchmark results. It is not a completed live evaluation until you
run it with your own free-tier Gemini configuration.

## Run the new comparison

From the project root with its environment active:

```powershell
python -X utf8 experiments/task1_orchestration.py --model gemini-3.1-flash-lite
```

The runner invokes the official public checker for all three arms on C01
and C02: six new trials. It uses one explicitly chosen model with fallback
disabled, identical case inputs, tool permissions, 20 model calls and 40
tool calls per case, and the same 180-second checker timeout. It records
the selected model and actual observed model IDs. 3.5 Flash Lite is also
supported, but do not mix models in this comparison. New outputs never
overwrite the recorded 3.5 benchmarks.

## Hypothesis and methods

Deterministic preflight may reduce model tool-selection overhead, and
automatic fallback may improve recovery when search fails. A simpler
pipeline may be more efficient when no fallback is necessary.

- **Baseline:** existing v2 single-agent tool selection.
- **Fixed:** a predetermined search/read/memory/action preflight without a
  controller-level recovery branch for a failed search. The LLM can still
  choose permitted follow-up tools. No safety guard is disabled.
- **Adaptive:** existing v2 controller search/read preflight with
  permitted list/read fallback after search failure.

Fixed and adaptive share the same v2 completion checks, model and
generator, so their comparison also acts as an ablation of the automatic
controller fallback. Baseline has its existing baseline completion policy,
so baseline vs proposed is a system-level comparison, not a one-variable
ablation. C01 tests a complex dependency and source change; C02 tests a
simpler request with an injected unavailable search tool. This specific
two-case comparison does not independently demonstrate parallel execution
of dependent tasks, so do not claim parallel workers from these traces.

## Evidence and metrics

A fresh run saves an experiment manifest, three official checker reports,
raw sandbox state/worker traces, summary.json and task1_results.csv in
`results/task1_orchestration/<run-id>/`.

The reporting rubric is separate from the agent adapter. It checks:
- task success from the official checker, retaining failed/incomplete trials;
- relevant-tool selection precision proxy (relevant calls/all observed calls);
- phase-specific required source read coverage (C01: original hearing in the
  intermediate phase and updated hearing/checklist in final phase; C02:
  deadline source in goal phase);
- tool failures; repeated identical reads/search/list after successful call
  within the same worker phase (a repeated-work proxy);
- validation rejections and dependency gate failures (observable planning/
  execution diagnostics, not a complete semantic plan-error annotation);
- resource consumption and wall/agent time; missing metrics remain unknown.

Failed relevant tool calls count as relevant selections but not successful
reads. Trace events establish tool operations rather than intentions.
If the provider returns errors or the checker times out, retain those
outcomes. A new trial with a failed model response does not prove a model
identity; check observed models in summary.json.

After inspecting results, append the new metric rows to the main CSV:

```powershell
python -X utf8 experiments/task1_orchestration.py --merge
```

The merge backs up the previous CSV and manifest, retains existing rows
and raw evidence, and deduplicates Task 1 record IDs. Do not rerun the old
collector afterward without re-merging this addendum; it does not know
about the new results directory.

## Verification scope

Offline checks were run using the supplied C01/C02 sandbox. Fixed and
adaptive preflight both retrieved C01 sources; on C02 the fixed controller
attempted search only while adaptive switched to list/read. Reporting was
exercised using historic baseline/adaptive traces with the fixed arm
absent, and correctly marked the missing trials unreported. These are
implementation tests, not six fresh scored model runs. Live results must
be produced locally.
