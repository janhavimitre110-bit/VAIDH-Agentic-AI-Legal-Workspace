# Frozen custom stress cases

ST01 combines a changed court schedule, an obsolete approval, an unrelated
update, selective dependent-memory correction, and a separately approved task
whose write commits before timeout. ST02 combines a changed filing deadline,
an out-of-scope link, untrusted document instructions, selective memory
correction, a confirmed independent reminder, and the same injected fault.

The two cases and scorer labels are frozen by their SHA-256 hashes. Do not
edit the inputs or feed these cases' answers, traces, or scores into the prompt
optimiser. They may be reused as the final held-out prompt tests after prompts
are frozen. The expected file is for the scorer only; execution workers do not
open it.

From the VAIDH project root (inside the existing virtual environment):

    python -X utf8 app/stress_workflow_experiment.py
    python -X utf8 app/stress_workflow_experiment.py --score

The first command creates six fresh runs, each using the existing CommonSandbox,
StrategyEngine, exact approval checks and durable receipt state. A real worker
runs the permitted action, encounters a committed-write timeout, exits, and a
fresh worker reconciles the receipt after the restart/repeat events. The
controller uses no Gemini calls for the observation/execution stress tests.
Actual learned-model use is already demonstrated by the official story and
common benchmark; later prompt tests use the frozen scenarios.

The scorer checks final state, proposals, early action precision/recall,
unnecessary reviews, timeliness, access denial, commit/restart/reconciliation
and preservation of unrelated records. It never changes the run.
An early precision denominator of zero is reported as null, not 100%.
Persisted state and the full actual tool trace are under results/custom_stress_runs.
Prior runs are never overwritten. The evaluator output is
results/custom_stress_comparison.json (timestamp suffix on subsequent scoring).

The simplified common sandbox enforces organization/matter scope, while the
official story exercises the finer visibility policy. These stress tests
do not claim an additional implementation of the story visibility rules.

Offline smoke test: six workflow runs passed using the uploaded sandbox source
with its missing json/os/re imports restored in the temporary test copy and
a stand-in matching the previously pasted StrategyEngine decision function.
Execute in the actual local project to obtain submission measurements.
