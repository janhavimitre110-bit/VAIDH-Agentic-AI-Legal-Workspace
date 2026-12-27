# VAIDH — Agentic Legal Workspace

Janhavi Mitre | IIT Gandhinagar Exploration Lab internship assignment

VAIDH is a local research and sandbox-workflow prototype using the supplied
synthetic matter and legal corpus. It combines retrieval, citation provenance
checks, version-aware memory, access controls, approval-bound actions,
recovery after interruptions, and separate evaluation. It is not legal advice,
a real multi-user authentication system, or connected to real email/calendar accounts.

## 1. Setup

Keep the original verified assignment dataset beside the project:

```text
Documents/
  VAIDH_Agentic_AI_Data_230/
    common/
    documents/
    rag/
    research/
    story/
  VAIDH_Project/
    app/
      vaidh_ui.py
    experiments/
    results/
    requirements.txt
    results.csv
    results_manifest.json
    README.md
```

Tested project environment reported by the author: Windows 11, Python 3.13.5,
CPU retrieval, Gemini API free tier. No dedicated GPU or paid API is required.
From PowerShell in the project directory, activate the existing environment:

```powershell
cd "$HOME\OneDrive\Documents\VAIDH_Project"
& "..\vaidh_env\Scripts\Activate.ps1"
python --version
```

For a fresh environment, instead use:

```powershell
python -m venv .venv
& ".\.venv\Scripts\Activate.ps1"
python -m pip install -r requirements.txt
```

If activation is blocked by the execution policy, invoke the environment's Python
directly, e.g. `..\vaidh_env\Scripts\python.exe -m streamlit run app/vaidh_ui.py`.
The pinned requirements reflect the author's environment; install them and
confirm compatibility on the evaluator's machine. The first semantic search may
need to download the dataset-specified BAAI/bge-m3 query encoder. The dataset's
precomputed embeddings remain the source for semantic retrieval.

Create a private local `.env` from `.env.example` if necessary:

```dotenv
GEMINI_API_KEY=
GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_FALLBACK_MODEL=
```

Enter your own API key locally. Do not commit or include the key, private
`.env`, virtual environment or temporary files in a submission. Keep
`.env.example` with empty secrets. Never send keys in chat or screenshots.
The archive-only view does not require a Gemini API key.

## 2. Launch the unified interface

```powershell
python -m streamlit run app/vaidh_ui.py
```

Open the local URL printed by Streamlit (usually http://localhost:8501).
The three views are now available in one file:

- **Legal investigation:** original R01/R02/R03 fixtures, authorized context,
  quick/competing/deep live modes, or a prior validated report with zero API
  calls. The limited retrieval modes may abstain. R03's fast mode applies only
  to the original context-only question. A saved report is explicitly labelled
  as historical; it is never substituted for a failed live run.
- **Sandbox workflow:** C01–C12; choose baseline or proposed. Each execution
  starts from a fresh fixture and stores its results independently. The UI uses
  the existing baseline adapter and proposed v2 completion-check adapter.
  A reported success alone is not an official checker pass.
- **Experiment results:** read-only summaries from prior experiments; no new
  LLM calls. Opens reports of retrieval, memory, investigation, workflow,
  prompt and evaluator comparisons.

Live model defaults: **Gemini 3.1 Flash Lite** for research and sandbox. Both
also support selecting **Gemini 3.5 Flash Lite**. The selected model is passed
to the child process explicitly, and automatic fallback is disabled for UI
runs. Use the same chosen model for baseline and proposed runs in any matched
comparison. CLI experiments still use their configured environment/model.
Live research opts in to the frozen automatic answer-formatting rule; the
evidence validator and source permissions are unchanged.

### Model and experiment provenance

| Component | Model / execution |
|---|---|
| Recorded common benchmark, baseline and proposed v2 | Gemini 3.5 Flash Lite, as observed in stored common-run traces |
| Historical research, memory, workflow and prompt experiments | Originally run under the project's Gemini 3.5 Flash Lite configuration; individual trace metadata is authoritative |
| Local live research and context generation | Selectable Gemini 3.1 or 3.5 Flash Lite; 3.1 is the new UI default |
| Local live sandbox baseline and proposed | Shared selectable Gemini model; 3.1 default |
| Semantic retrieval | Dataset-compatible BAAI/bge-m3 encoder, CPU |
| Deterministic guards, fixture replay, state/receipt checks and saved summaries | Python; no LLM required for those operations |

A selected model is not proof of the model used. The UI reports observed or
reported model identifiers where recorded; missing historical metadata is
explicitly unknown. It does not relabel old reports as Gemini 3.1.
Five archived 3.1 sandbox smoke runs were inspected: four pass the official
checks and C01 baseline fails the checklist/evidence checks. This is not a
complete 24-run cross-model study. Do not combine those runs with the original
3.5 benchmark comparison.

Quota or temporary server errors can still occur. The client has bounded
retries and budget checks; it cannot guarantee provider availability.
The UI shows recorded failures and never reports an uncertain write as a
confirmed success. For a timed-out write, inspect the isolated sandbox's
persisted receipts before retrying. Use the saved view during quota exhaustion.
Deep live investigations may take several minutes.

## 3. Reproduce experiments

Run from the project root with the environment active. Preserve all supplied
historical outputs; run commands that overwrite fixed result filenames in a
separate working copy if reproducing them. Keep the dataset as a sibling of
that copy. Do not expose evaluator labels to agent prompts.

For a matched reproduction of historical model-based benchmarks, use the
original model when available:

```powershell
$env:GEMINI_MODEL = "gemini-3.5-flash-lite"
$env:GEMINI_FALLBACK_MODEL = ""
Remove-Item Env:VAIDH_ANSWER_PROMPT -ErrorAction SilentlyContinue
$common = (Resolve-Path "..\VAIDH_Agentic_AI_Data_230\common").Path
$python = (Get-Command python).Source
```

New checker outputs have separate filenames:

```powershell
python -X utf8 "$common\check.py" --cases "$common\cases.json" --expected "$common\expected.json" --output results/recheck_baseline.json --agent "$python" -X utf8 app/common_adapter.py --approach baseline
python -X utf8 "$common\check.py" --cases "$common\cases.json" --expected "$common\expected.json" --output results/recheck_proposed.json --agent "$python" -X utf8 app/common_adapter_v2.py --approach proposed
```

Repeat C10/C12 with `--only C10 C12 --repeat 3` and distinct output names.
If switching to 3.1 for a new experiment, select it explicitly, label the
new output separately, and use the same model for both arms.

Task 1 — Retrieval profiles:
```powershell
python -X utf8 experiments/compare_retrieval.py
```

Task 2 — Memory policies (C03, C04, C05):
```powershell
foreach ($policy in @("recent_history","full_history","structured","version_aware")) {
    python -X utf8 "$common\check.py" --cases "$common\cases.json" --expected "$common\expected.json" --only C03 C04 C05 --output "results/recheck_memory_$policy.json" --agent "$python" -X utf8 app/memory_experiment.py --policy $policy
}
python -X utf8 "$common\check.py" --cases "$common\cases.json" --expected "$common\expected.json" --only C03 C04 C05 --output results/recheck_memory_compact.json --agent "$python" -X utf8 app/memory_experiment.py --policy version_aware --context-mode compact
```

Task 3 — Research strategy comparison:
```powershell
foreach ($approach in @("single_pass","competing","adaptive")) {
    foreach ($q in @("R01","R02")) {
        python -X utf8 app/investigation_experiment.py --approach $approach --question $q
    }
}
python -X utf8 app/research_evaluator_v2.py
```
The evaluator is separate from the candidate agent. Exact authority coverage
and semantic support are different metrics.

Task 4 — Official staged story replay (all three observation-window strategies):
```powershell
python -X utf8 app/strategy_experiment.py --strategy all
```
For custom stress cases and independent scoring:
```powershell
python -X utf8 app/stress_workflow_experiment.py --strategy all --case all
python -X utf8 app/stress_workflow_experiment.py --score
```
The staged runner saves event cursors, observation windows, proposals,
approval and effect histories, worker restarts, reconciliation, milestones
and final snapshots. It can report a bounded incomplete run instead of
skipping milestones. The adaptive archived run resumed from a checkpoint.

Task 5 — Prompt optimisation and separate evaluator experiments:
```powershell
python -X utf8 app/prompt_experiment.py --stage develop
python -X utf8 app/prompt_experiment.py --stage final --run-id latest
python -X utf8 app/evaluator_experiment.py --stage freeze
python -X utf8 app/evaluator_experiment.py --stage evaluate --run-id latest
```
Development freezes the retained prompt before held-out scoring. A degraded
probe tests rejection of incompatible output format. The evaluator freeze
uses recorded traces, not a replacement for the official checker.

Run consolidated export in the copy:
```powershell
python -X utf8 app/collect_results.py
```

## 4. Recorded results and limitations

These are the archived project results, not new runs from the final UI.

| Evaluation | Recorded outcome |
|---|---|
| Common baseline | 8/12, 66.67% |
| Common proposed v2 | 11/12, 91.67% |
| C10/C12 repeated baseline | 5/6 |
| C10/C12 repeated proposed v2 | 6/6 |
| Memory history vs compact version-aware | 1/3 each history policy vs 3/3 compact |
| Research single pass / competing / adaptive | 1/2 / 2/2 / 2/2 validated answers |
| Official staged story | All three strategies reached 16 events, one calendar effect, one restart |
| Custom stress | All three strategies passed both ST01 and ST02; adaptive reviewed fewer updates than proactive |
| Frozen automatic prompt | 2/2 held-out cases, 14/14 facts, two first-valid answers |
| Trace/state evaluator | 96 traces, 100% precision, 74.07% recall, 92.71% agreement |

The full proposed run still has one failure; the repeat pass is not a reason
to erase that failed trial. Research coverage is incomplete: adaptive cited
2/9 reference-court targets, while competing cited 0/9 despite better
model-assisted issue coverage. Neither is comprehensive legal research.
Adaptive also used more tokens and its issue coverage had one unresolved
finding. The deterministic evaluator missed seven labelled failures.
Small samples and nondeterministic API outputs limit generalization.
Compact memory did not reduce tokens in the recorded trial comparison.
The consolidated original export contains 9,235 metric rows from 63 sources.

## 5. Inspect outputs

- `results/benchmark_summary.json`: common checker comparison and repeat trials.
- `results/retrieval_comparison.json`, `results/memory_comparison.json`:
  retrieval and memory comparisons.
- `results/investigation_comparison/` and `results/research_evaluation_v2_judged/`:
  original legal investigations and separately judged outputs.
- `results/task4_strategy_comparison.json`, `results/story_runs/<run-id>/`:
  story strategy summary and saved milestone/window/final snapshots.
- `results/custom_stress_runs/`: stress effects, decisions, and trace evidence.
- `results/prompt_experiments/`, `results/evaluator_experiments/`:
  frozen development/held-out and evaluator evidence.
- `results/ui_runs/<run-id>/`: fresh job and result files, provider diagnostics,
  UI model metadata and nested sandbox records. UI-only metadata does not
  change the backend's original result.
- `traces/`: research event logs when included in the local project.
- `results.csv`, `results_manifest.json`: consolidated experimental evidence.

Use the original sandbox state/effect ledger to distinguish a blocked access
attempt from a committed effect or an actual disclosure. Source identity
validation does not prove semantic support of every legal statement. Export
review evidence without secrets, and preserve failed/interrupted attempts.

## 6. Final reviewer UI verification

The replacement file was compiled and exercised offline against the supplied
project archive and dataset: all three saved reports opened with permitted
context citations, all 12 sandbox fixtures loaded, and historical quota
errors were recognized. A fresh live Streamlit/Gemini end-to-end run still
needs the author's local environment with dependencies and a valid API key.
No new paid API usage was used to prepare this release patch.
