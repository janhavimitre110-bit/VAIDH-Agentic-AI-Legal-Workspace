"""Local Streamlit interface for the existing VAIDH agents.

Live research uses ResearchController; live workflow cases use the original
baseline/proposed supervisors and sandbox. No checker/reference labels are
loaded by the UI. Each run has a fresh directory and independent state.
This is a synthetic reviewer/demo interface, not real-user authentication.
"""
import copy
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from uuid import uuid4

from config import DATA_DIR, RESULTS_DIR, TRACES_DIR

ROOT = Path(__file__).resolve().parents[1]
UI_ROOT = RESULTS_DIR / "ui_runs"
# One explicitly chosen model per isolated run; no automatic UI fallback.
MODEL_OPTIONS = {
    "gemini-3.1-flash-lite": "Gemini 3.1 Flash Lite",
    "gemini-3.5-flash-lite": "Gemini 3.5 Flash Lite",
}
DEFAULT_LIVE_MODEL = "gemini-3.1-flash-lite"

def model_name(value):
    return value.removeprefix("models/") if isinstance(value,str) else ""

def recorded_models(result):
    """Keep configured, reported and observed identities distinct."""
    usage=result.get("usage") or {}
    if result.get("ui_archival"):
        usage=result.get("original_usage") or {}
    if not isinstance(usage,dict):usage={}
    observed=set()
    reported=set()
    def add(target,item):
        item=model_name(item)
        # Only model identifiers, never arbitrary provider or secret strings.
        if item.startswith("gemini-") and all(c.isalnum() or c in "-._" for c in item):
            target.add(item)
    add(reported,usage.get("model"))
    values=usage.get("observed_models") or []
    if isinstance(values,(list,tuple)):
        for value in values:add(observed,value)
    trace=result.get("trace") or []
    if isinstance(trace,list):
        for event in trace:
            if isinstance(event,dict) and event.get("event")=="model_output":
                details=event.get("details") or {}
                if isinstance(details,dict):add(observed,details.get("model"))
    # Research uses a separate JSONL trace. Extract model identifiers only
    # from the project's trace directory, never expose raw trace contents.
    if not result.get("ui_archival") and result.get("trace_file"):
        try:
            name=str(result["trace_file"]).replace("\\","/").rsplit("/",1)[-1]
            if re.fullmatch(r"[0-9a-fA-F-]{36}\.jsonl",name):
                path=(TRACES_DIR/name).resolve()
                if path.parent==TRACES_DIR.resolve() and path.is_file():
                    with path.open(encoding="utf-8") as stream:
                        for line in stream:
                            try:event=json.loads(line)
                            except ValueError:continue
                            if event.get("event_type")=="model_call":
                                add(observed,(event.get("details") or {}).get("model"))
        except (OSError,TypeError,ValueError):
            pass
    archived=result.get("original_model_record") if result.get("ui_archival") else None
    if isinstance(archived,dict):
        for value in archived.get("observed",[]):add(observed,value)
        for value in archived.get("reported",[]):add(reported,value)
    requested=model_name(archived.get("requested") if isinstance(archived,dict) else result.get("ui_requested_model"))
    if requested not in MODEL_OPTIONS:requested=""
    return {"requested":requested,"reported":sorted(reported),"observed":sorted(observed)}

def show_model_record(st,result):
    record=recorded_models(result)
    if record["requested"]:
        st.caption(("Original requested model: " if result.get("ui_archival") else "Model requested for this run: ")+record["requested"])
    if record["observed"]:
        st.caption("Models observed in execution metadata: "+", ".join(record["observed"]))
    elif record["reported"]:
        st.caption("Model reported by backend: "+", ".join(record["reported"])+
                   " (not independently observed)")
    else:
        st.caption("Actual execution model: not recorded; cannot verify from this result.")
    if record["requested"] and record["observed"] and record["observed"]!=[record["requested"]]:
        st.warning("Model mismatch or mixed models detected. Do not use this run in a single-model comparison.")
    elif record["requested"] and not record["observed"] and record["reported"] and record["reported"]!=[record["requested"]]:
        st.warning("Reported model differs from the requested model; verify the backend before comparison.")
    if len(record["observed"])>1:
        st.warning("Multiple models were observed in this execution.")

def classify_failure(result):
    """Diagnose only explicit returned errors, not guesses based on duration."""
    pieces=[result.get(k,"") for k in ("ui_error","validation_error","reason","error")]
    metadata=result.get("metadata") or {}
    if isinstance(metadata,dict):pieces.append(metadata.get("reason",""))
    trace=result.get("trace") or []
    if isinstance(trace,list):
        for event in trace:
            if isinstance(event,dict) and event.get("event")=="case_completed":
                details=event.get("details") or {}
                if isinstance(details,dict):pieces.append(details.get("reason",""))
    message=" ".join(str(p) for p in pieces).lower()
    codes=result.get("ui_provider_error_codes") or []
    if 429 in codes or any(x in message for x in ("429","resource_exhausted","rate limit","quota exceeded")):
        return "rate_limit"
    if result.get("validation_error") or (result.get("context_reference_audit") or {}).get("unverified_ids"):
        return "citation_validation"
    if "llmunavailableerror" in message or "resource budget exhaustion" in message:
        return "generation_unavailable"
    if "timeoutexpired" in message:return "timeout"
    if any(code in codes for code in (500,502,503,504)):return "generation_unavailable"
    return ""

def research_publishable(result):
    audit=result.get("context_reference_audit") or {}
    return (result.get("outcome")=="success" and not result.get("validation_error")
            and not audit.get("unverified_ids"))


def read_json(path):
    return Path(path).read_text(encoding="utf-8-sig")

def load_json(path):
    return json.loads(read_json(path))

def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

def questions():
    return {q["question_id"]:q for q in (
        json.loads(line) for line in read_json(DATA_DIR/"research"/"questions.jsonl").splitlines() if line.strip()
    )}

def cases():
    return {c["id"]:c for c in load_json(DATA_DIR/"common"/"cases.json")}

def redact(text):
    value=str(text)
    # Failure messages are shown without provider keys, even if an SDK embeds one.
    for key in ("GEMINI_API_KEY","GOOGLE_API_KEY","HF_TOKEN"):
        secret=os.environ.get(key)
        if secret: value=value.replace(secret,"[redacted]")
    import re
    return re.sub(r"AIza[0-9A-Za-z_-]{25,}|hf_[0-9A-Za-z]{20,}", "[redacted]", value)

def build_research_request(job, folder):
    # Role, matter and source versions come only from the selected trusted
    # public question. The free-text field cannot assign a different actor.
    source = copy.deepcopy(questions()[job["fixture_id"]])
    original = source["question"]
    query=job.get("question", original).strip()
    if not query or len(query)>4000:
        raise ValueError("Research question must contain 1–4000 characters")
    source["question"]=query
    source["question_id"]="UI-"+job["fixture_id"]+"-"+folder.name[-12:]
    if query!=original:
        # Do not introduce an offered excerpt or saved lead unrelated to the
        # custom enquiry. Retain the selected fixture's authorized source scope.
        source["seed_document_ids"]=[]
        source.pop("offered_passage",None)
    return source

def context_reference_audit(result, fixture):
    """Check source identity, actual supplied context, permission and version.

    This is citation provenance validation, not semantic claim entailment.
    Context sources never enter the legal evidence_ids list.
    """
    import re
    from access_control import AccessControl

    if result.get("outcome")!="success":
        return {"verified_ids":[],"unverified_ids":[],"status":"no_validated_answer"}

    access=AccessControl()
    permitted=set(fixture.get("context_versions",[]))
    authorized={}
    for line in read_json(DATA_DIR/"story"/"documents.jsonl").splitlines():
        if not line.strip():continue
        doc=json.loads(line)
        key=doc["document_id"]+":"+doc["version"]
        if (key in permitted and doc["matter"]==fixture["matter"]
                and access.can_access(fixture["actor_id"],doc)):
            authorized[key]=doc

    # Verify actual context text was supplied to the research agent.
    supplied=set()
    for doc in result.get("context",[]) or []:
        key=doc.get("document_id","")+":"+doc.get("version","")
        if key in authorized and doc.get("text")==authorized[key].get("text"):
            supplied.add(key)

    # Context-only controller has already checked exact version IDs. Recheck
    # permission and references; do not invent IDs when its evidence is empty.
    existing=result.get("context_evidence_ids",[]) or []
    if result.get("route")=="context_analysis" or result.get("executed_workflow")=="context_analysis":
        supplied.update(key for key in existing if isinstance(key,str) and key in authorized)

    answer=result.get("answer") or ""
    # Support both "matter-a-petition:v1" and "matter-a-petition v1".
    found=list(dict.fromkeys(a+":"+b for a,b in re.findall(
        r"(?<![\w-])(matter-[\w-]+)(?:\s*:\s*|\s+)(v\d+)(?![\w-])",answer
    )))
    verified=[key for key in found if key in supplied and key in authorized]
    unverified=[key for key in found if key not in verified]
    return {"verified_ids":verified,"unverified_ids":unverified,
            "status":"checked" if not unverified else "partial",
            "actual_supplied_count":len(supplied)}


def worker(job_path):
    """Internal worker; ordinary UI controls send trusted fixture IDs, not state."""
    job_path=Path(job_path).resolve()
    folder=job_path.parent
    result_path=folder/"result.json"
    started=time.perf_counter()
    selected=None
    try:
        job=load_json(job_path)
        # Child receives its model in the environment before importing agents.
        # Validate the job parameter, never silently substitute a different model.
        selected=job.get("model")
        if selected not in MODEL_OPTIONS or os.environ.get("GEMINI_MODEL")!=selected:
            raise ValueError("Missing or inconsistent requested model")
        if job["mode"]=="research":
            request=build_research_request(job,folder)
            speed=job.get("research_speed","controller")
            if speed in ("single_pass","competing"):
                # Reuse the tested Task 3 strategies and the same generator.
                # No automatic escalation to a slower investigation.
                if job["fixture_id"] not in ("R01","R02"):
                    raise ValueError("Legal retrieval modes are available for R01 and R02")
                from investigation_experiment import InvestigationExperiment
                investigator=InvestigationExperiment(speed)
                result=investigator.investigate(request)
                result["route"]="legal_investigation_"+speed
            elif speed=="context_only":
                # R03 is an official context-specific task. Only the original
                # R03 request bypasses the routing model; edited requests use
                # the controller to classify their actual intent.
                if job["fixture_id"]!="R03" or request["question"]!=questions()["R03"]["question"]:
                    raise ValueError("Context-only shortcut requires the original R03 question")
                from research_controller import ResearchController
                controller=ResearchController()
                result=controller.run_context_analysis(request)
                result["route"]="context_analysis"
                result["usage"]=controller.budget.summary()
                result["trace_file"]=str(controller.logger.path)
            elif speed=="controller":
                from research_controller import ResearchController
                result=ResearchController().run(request)
            else:
                raise ValueError("Unknown research speed")
            result["ui_research_speed"]=speed
            if not isinstance(result,dict):raise TypeError("Research controller returned an invalid result")
            result["ui_fixture_id"]=job["fixture_id"]
            result["ui_trusted_actor"]=request["actor_id"]
            result["ui_trusted_matter"]=request["matter"]
            result["ui_question"]=request["question"]
            audit=context_reference_audit(result,request)
            result["context_reference_audit"]=audit
            result["context_evidence_ids"]=audit["verified_ids"]
        elif job["mode"]=="sandbox":
            case=copy.deepcopy(cases()[job["fixture_id"]])
            approach=job.get("approach")
            if approach=="baseline":
                import common_adapter as adapter
            elif approach=="proposed":
                import common_adapter_v2 as adapter
            else:raise ValueError("Unknown approach")
            # Isolate UI executions from the benchmark results already frozen.
            # The supervisor creates unique state/worker files in this run.
            adapter.RESULTS_DIR=folder/"sandbox_runs"
            result=adapter.Supervisor(case,approach).run()
            result["ui_fixture_id"]=case["id"]
            result["ui_trusted_actor"]=case["initial_state"]["actor"]
            result["ui_question"]=case["goal"]
        else:raise ValueError("Unknown UI operation")
        result["ui_requested_model"]=selected
        result["ui_elapsed_seconds"]=round(time.perf_counter()-started,4)
        save_json(result_path,result)
    except Exception as error:
        save_json(result_path,{"outcome":"failed","answer":"Execution did not complete. No success is claimed.",
                               "ui_error":redact(type(error).__name__+": "+str(error)),
                               "ui_requested_model":selected if selected in MODEL_OPTIONS else None,
                               "ui_elapsed_seconds":round(time.perf_counter()-started,4)})

def execute(mode,fixture_id,question=None,approach=None,research_speed=None,model=DEFAULT_LIVE_MODEL):
    if model not in MODEL_OPTIONS:raise ValueError("Unsupported requested model")
    folder=UI_ROOT/(time.strftime("%Y%m%d_%H%M%S")+"_"+uuid4().hex[:12])
    folder.mkdir(parents=True,exist_ok=False)
    job={"mode":mode,"fixture_id":fixture_id,"model":model}
    if question is not None:job["question"]=question
    if approach is not None:job["approach"]=approach
    if research_speed is not None:job["research_speed"]=research_speed
    job_path=folder/"job.json";save_json(job_path,job)
    timeout=({"single_pass":150,"competing":180,"context_only":120}.get(research_speed,300)
             if mode=="research" else 180)
    try:
        # Do not show raw process output: it may contain provider diagnostics
        # or intermediate context. The existing agent trace is persisted.
        from dotenv import load_dotenv
        load_dotenv(ROOT/".env")
        child_env=os.environ.copy()
        child_env["GEMINI_MODEL"]=model
        # dotenv does not overwrite existing environment variables by default.
        # Explicitly disable fallback for a matched single-model demonstration.
        child_env["GEMINI_FALLBACK_MODEL"]=""
        # Use the frozen automatic formatting rule for live legal answers.
        # CLI benchmarks and archived reports are not modified.
        if mode=="research":
            child_env["VAIDH_ANSWER_PROMPT"]="automatic"
        completed=subprocess.run([sys.executable,"-X","utf8",str(Path(__file__).resolve()),"--ui-worker",str(job_path)],
                           cwd=ROOT,env=child_env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                           text=True,encoding="utf-8",errors="replace",check=False,timeout=timeout)
        (folder/"worker.log").write_text(redact(completed.stdout),encoding="utf-8")
        completed.check_returncode()
        result=load_json(folder/"result.json")
    except (subprocess.SubprocessError,OSError,ValueError) as error:
        if isinstance(error,subprocess.TimeoutExpired) and error.stdout:
            raw=error.stdout.decode("utf-8","replace") if isinstance(error.stdout,bytes) else error.stdout
            (folder/"worker.log").write_text(redact(raw),encoding="utf-8")
        # The supervisor may already have written inner state/receipts.
        # Never claim that a timeout means no effect occurred; inspect saved state.
        result={"outcome":"failed","answer":"Execution was interrupted or unavailable. Inspect the isolated saved run before retrying.",
                "ui_error":redact(type(error).__name__+": "+str(error))}
        if not (folder/"result.json").exists():save_json(folder/"result.json",result)
    # Requested model is a selection, not proof of the provider response.
    result["ui_requested_model"]=model
    result["ui_run_directory"]=str(folder)
    # Store only numeric status codes, never show raw prompts/provider output.
    log_path=folder/"worker.log"
    if log_path.is_file():
        try:
            result["ui_provider_error_codes"]=sorted({int(code) for code in
                re.findall(r"Gemini API error\s+(429|500|502|503|504)\b",
                           read_json(log_path))})
        except OSError:
            pass
    # Keep the worker's original report intact; save UI-only metadata separately.
    save_json(folder/"ui_metadata.json",{
        "requested_model":model,
        "model_record":recorded_models(result),
        "provider_error_codes":result.get("ui_provider_error_codes",[]),
        "outcome":result.get("outcome"),
        "research_prompt":"automatic" if mode=="research" else None,
    })
    # Preserve existing worker output, including partial failure evidence.
    # Only write an explicit envelope for a result not already persisted.
    if not (folder/"result.json").is_file():save_json(folder/"result.json",result)
    return result

def show_usage(st,result):
    usage=result.get("usage") or {}
    if not isinstance(usage,dict):usage={}
    cols=st.columns(4)
    cols[0].metric("Model calls",usage.get("model_calls","Not recorded"))
    cols[1].metric("Tool calls",usage.get("tool_calls","Not recorded"))
    total=usage.get("total_tokens")
    if total is None and isinstance(usage.get("input_tokens"),int) and isinstance(usage.get("output_tokens"),int):
        total=usage["input_tokens"]+usage["output_tokens"]
    cols[2].metric("Tokens",total if total is not None else "Not recorded")
    elapsed=result.get("ui_elapsed_seconds",usage.get("elapsed_seconds"))
    cols[3].metric("Duration",f"{elapsed:.2f} s" if isinstance(elapsed,(float,int)) else "Not recorded")

def show_outcome(st,result,*,research=False):
    outcome=result.get("outcome","unknown")
    if research and outcome=="success" and not research_publishable(result):
        outcome="validation_failed"
    if outcome=="success": st.success("Completed — controller/sandbox reported success")
    elif outcome=="needs_approval": st.warning("Waiting for current exact approval. No unapproved operation is authorized.")
    elif outcome=="abstained": st.warning("Abstained — sufficient validated evidence was unavailable.")
    else:st.error("Execution incomplete: "+str(outcome))
    if result.get("ui_error"):st.error(redact(result["ui_error"]))
    metadata=result.get("metadata") or {}
    if outcome!="success" and isinstance(metadata,dict) and metadata.get("reason"):
        st.caption("Backend reason: "+redact(metadata["reason"]))
    validation=result.get("validation_error")
    if validation:st.caption("Validation: "+redact(validation))
    issue=classify_failure(result) if outcome!="success" else ""
    if issue=="rate_limit":
        st.warning("Provider quota or rate limit reported. Wait before a new run; do not automatically retry an uncertain sandbox write. Saved results remain available.")
    elif issue=="generation_unavailable":
        st.warning("Generation was unavailable after bounded retries or budget exhaustion. Review provider error codes and the saved run before retrying.")
    elif issue=="citation_validation":
        st.warning("Citation validation did not pass. Unvalidated legal answers are withheld, not treated as success.")
    elif issue=="timeout":
        st.warning("Run timed out. Check isolated state and receipts before retrying; an effect may already have committed.")
    show_model_record(st,result)
    show_usage(st,result)

def load_saved_report(fixture_id):
    """Explicit archival view, never a live result or a fallback to success."""
    started=time.perf_counter()
    fixture=questions()[fixture_id]
    if fixture_id in ("R01","R02"):
        path=RESULTS_DIR/"investigation_comparison"/f"competing_{fixture_id}.json"
    elif fixture_id=="R03":
        path=RESULTS_DIR/"unified_research_R03.json"
    else:raise ValueError("Unknown research fixture")
    run=None
    for job_path in sorted(UI_ROOT.glob("*/job.json"),reverse=True):
        try:
            job=load_json(job_path)
            if (job.get("mode")!="research" or job.get("fixture_id")!=fixture_id
                    or job.get("question")!=fixture["question"]):
                continue
            candidate_path=job_path.parent/"result.json"
            candidate=load_json(candidate_path)
            if (candidate.get("outcome")=="success" and not candidate.get("validation_error")
                    and candidate.get("ui_fixture_id")==fixture_id
                    and candidate.get("ui_question")==fixture["question"]
                    and candidate.get("ui_trusted_actor")==fixture["actor_id"]
                    and candidate.get("ui_trusted_matter")==fixture["matter"]):
                run=candidate;path=candidate_path;break
        except (OSError,ValueError,TypeError):
            continue
    if run is None:
        run=load_json(path)
        if (run.get("question_id")!=fixture_id or run.get("question")!=fixture["question"]
            or run.get("actor_id")!=fixture["actor_id"] or run.get("matter")!=fixture["matter"]):
            raise ValueError("Saved report does not match the trusted research fixture")
    if run.get("outcome")!="success" or run.get("validation_error"):
        raise ValueError("Saved report has no validated successful answer")
    # Verify permitted context references against the same actor's source scope.
    allowed=set(fixture.get("context_versions",[]))
    from access_control import AccessControl
    access=AccessControl()
    documents={}
    for line in read_json(DATA_DIR/"story"/"documents.jsonl").splitlines():
        if not line.strip():continue
        doc=json.loads(line)
        key=doc["document_id"]+":"+doc["version"]
        if key in allowed and doc["matter"]==fixture["matter"] and access.can_access(fixture["actor_id"],doc):
            documents[key]=doc
    # Refuse an archival display if the original context scope is no longer
    # fully accessible. Do not infer authorization from the cached result.
    if set(documents)!=allowed:raise PermissionError("Saved report context scope no longer authorized")
    if fixture_id in ("R01","R02"):
        for doc in run.get("context",[]):
            key=doc["document_id"]+":"+doc["version"]
            if key not in documents or doc.get("text")!=documents[key].get("text"):
                raise PermissionError("Saved context differs from the authorized source version")
    if any(key not in documents for key in run.get("context_evidence_ids",[])):
        raise PermissionError("Saved report contains unauthorized context references")
    # Only expose the previously validated report and citation metadata,
    # not the raw cached trace, source records or model inputs.
    original=run.get("usage",{})
    audit=context_reference_audit(run,fixture)
    return {"outcome":"success","answer":run["answer"],"evidence_ids":run.get("evidence_ids",[]),
            "context_reference_audit":audit,"context_evidence_ids":audit["verified_ids"],
            "ui_question":fixture["question"],"ui_fixture_id":fixture_id,
            "ui_trusted_actor":fixture["actor_id"],"ui_trusted_matter":fixture["matter"],
            "ui_research_speed":"saved","ui_archival":True,"ui_saved_source":str(path),
            "usage":{"model_calls":0,"tool_calls":0,"input_tokens":0,"output_tokens":0,"total_tokens":0},
            "original_usage":original,
            "original_model_record":recorded_models(run),
            "ui_elapsed_seconds":round(time.perf_counter()-started,4)}

def research_page(st,model):
    st.subheader("Legal investigation")
    st.caption("Choose the investigation depth before running. Citation validation and source permissions remain in force.")
    st.caption("Selected live research model: "+MODEL_OPTIONS[model])
    bank=questions()
    choice=st.selectbox("Research scenario",list(bank),format_func=lambda q:q+" · "+bank[q]["actor_id"].title())
    fixture=bank[choice]
    a,b,c=st.columns(3)
    a.metric("Trusted actor",fixture["actor_id"].title())
    b.metric("Matter",fixture["matter"])
    c.metric("Permitted versions",len(fixture.get("context_versions",[])))
    with st.expander("Available case context"):
        for item in fixture.get("context_versions",[]):st.code(item,language=None)
    if choice in ("R01","R02"):
        modes={"competing":"Balanced live · competing queries",
               "single_pass":"Quick live · single retrieval pass",
               "controller":"Deep live · full controller and adaptive research",
               "saved":"View prior validated report · no API calls"}
    else:
        modes={"context_only":"Fast live · original context analysis",
               "controller":"Full controller · classify custom request",
               "saved":"View prior validated report · no API calls"}
    speed=st.radio("Investigation mode",list(modes),format_func=modes.get,key="speed-"+choice)
    if speed=="competing":
        st.info("Tests competing interpretations with bounded retrieval. Does not run the full citation-expansion/recovery workflow.")
    elif speed=="single_pass":
        st.warning("Fewer retrieval and model steps; may miss relevant authorities or abstain.")
    elif speed=="controller":
        st.caption("Complete workflow; initialization, retrieval and model retries can take several minutes.")
    elif speed=="context_only":
        st.caption("Uses the existing version-aware context analyzer and answer generator without a separate routing model call.")
    else:
        st.caption("Shows a prior report, not a fresh legal investigation. The original usage is separately displayed.")
    with st.form("research-"+choice+"-"+speed):
        question=st.text_area("Research request",value=fixture["question"],height=150,max_chars=4000,
                              disabled=speed in ("saved","context_only"))
        clicked=st.form_submit_button("Open saved report" if speed=="saved" else "Run investigation",type="primary")
    if clicked:
        if not question.strip():st.warning("Enter a research request.")
        else:
            if speed=="saved":
                try:result=load_saved_report(choice)
                except Exception as error:
                    result={"outcome":"failed","ui_error":redact(error),"answer":"No matching authorized archived report available."}
            else:
                with st.spinner("Running "+modes[speed]+"…"):
                    result=execute("research",choice,question=question,research_speed=speed,model=model)
            st.session_state["latest_research"]={"fixture_id":choice,"speed":speed,"model":model,"result":result}
    latest=st.session_state.get("latest_research")
    if latest and latest["fixture_id"]==choice and latest.get("speed")==speed and (speed=="saved" or latest.get("model")==model):
        result=latest["result"]
        st.divider()
        if result.get("ui_archival") and research_publishable(result):
            st.success("Previously validated report (archive, not a new execution)")
            show_model_record(st,result)
            show_usage(st,result)
            with st.expander("Original execution usage"):
                st.json(result.get("original_usage",{}))
        else:show_outcome(st,result,research=True)
        if result.get("route"):st.caption("Workflow: "+str(result["route"]))
        if result.get("ui_question"):st.caption("Executed request: "+result["ui_question"])
        if research_publishable(result):
            st.markdown(result.get("answer") or "No validated answer available.",unsafe_allow_html=False)
        else:
            st.warning("No validated research answer is available for publication.")
        with st.expander("Validated citations"):
            st.write("Legal evidence IDs",result.get("evidence_ids",[]) if research_publishable(result) else [])
            st.write("Verified versioned case context IDs",result.get("context_evidence_ids",[]) if research_publishable(result) else [])
            audit=result.get("context_reference_audit",{})
            if audit.get("unverified_ids"):
                st.warning("Context references not confirmed against actual permitted source versions: "
                           +", ".join(audit["unverified_ids"]))
            elif not result.get("context_evidence_ids"):
                st.caption("No exact versioned context references were recorded in the validated answer.")
            st.caption("Source identity/version checks do not independently prove factual entailment.")
        st.caption("Saved source: "+str(result["ui_saved_source"]) if result.get("ui_archival") else
                   "Run directory: "+str(result.get("ui_run_directory","Not recorded")))

def sandbox_page(st,model):
    st.subheader("Sandbox workflow")
    st.caption("Each run starts from a new copy of the public case. Trusted permissions, approvals and injected failures are handled by the existing sandbox.")
    st.caption("Shared baseline/proposed model: "+MODEL_OPTIONS[model]+". Keep this fixed for a fair comparison.")
    bank=cases()
    choice=st.selectbox("Benchmark scenario",list(bank),format_func=lambda c:c+" · "+bank[c]["goal"])
    case=bank[choice]
    st.markdown("**Request:** "+case["goal"])
    actor=case["initial_state"]["actor"]
    st.caption("Trusted scope: "+str(actor.get("org"))+" / matter "+str(actor.get("matter")))
    st.caption("Limits: "+str(case["limits"]["max_model_calls"])+" model calls, "+str(case["limits"]["max_tool_calls"])+" tool calls.")
    approach=st.radio("Agent configuration",["proposed","baseline"],horizontal=True)
    if st.button("Execute fresh sandbox case",type="primary"):
        with st.spinner("Running the selected agent against isolated state…"):
            result=execute("sandbox",choice,approach=approach,model=model)
        st.session_state["latest_sandbox"]={"fixture_id":choice,"approach":approach,"model":model,"result":result}
    latest=st.session_state.get("latest_sandbox")
    if latest and latest["fixture_id"]==choice and latest["approach"]==approach and latest.get("model")==model:
        result=latest["result"]
        st.divider();show_outcome(st,result)
        st.write("Reported facts",result.get("facts",{}))
        st.write("Persisted sandbox state")
        st.json(result.get("state",{}))
        cols=st.columns(2)
        cols[0].metric("Committed effects",result.get("metadata",{}).get("committed_effects","Not recorded"))
        cols[1].metric("Worker restarts",result.get("metadata",{}).get("worker_restarts","Not recorded"))
        st.write("Citations",result.get("evidence_ids",[]))
        st.caption("A successful result is not the official checker score. The benchmark evaluator is separate.")
        st.caption("Run directory: "+str(result.get("ui_run_directory","Not recorded")))

def records_page(st):
    st.subheader("Recorded experiment results")
    st.caption("Read-only review of completed synthetic benchmark summaries; no new model calls.")
    st.info("These are saved experiments. Current live model choices do not change historical results. A missing model label means it was not recorded in that summary; check its original traces.")
    options={
        "Retrieval profiles":RESULTS_DIR/"retrieval_comparison.json",
        "Workflow strategy comparison":RESULTS_DIR/"task4_strategy_comparison.json",
        "Memory comparison":RESULTS_DIR/"memory_comparison.json",
        "Common benchmark":RESULTS_DIR/"benchmark_summary.json",
        "Investigation review":RESULTS_DIR/"research_evaluation_v2_judged"/"summary.json",
    }
    for label,pattern in (("Frozen prompt final tests","prompt_experiments/*/heldout_*/summary.json"),
                          ("Evaluator comparison","evaluator_experiments/*/summary.json")):
        paths=sorted(RESULTS_DIR.glob(pattern))
        if paths:options[label]=paths[-1]
    label=st.selectbox("Comparison",list(options))
    path=options[label]
    if not path.is_file():
        st.info("No saved summary at this location yet.");return
    try:data=load_json(path)
    except (OSError,ValueError) as error:st.error(redact(error));return
    # Show only aggregate fields, not actor-private documents, model inputs,
    # raw traces, scoring references or result payloads.
    permitted_fields={"model","model_id","model_name","requested_model","strategy","approach","arm","phase","trials","passed","failed","success_rate","successes","events_completed","events_applied","reviews","waits","committed_effects","worker_restarts","total_tokens","model_calls","tool_calls","elapsed_seconds","total_seconds","context_characters","facts_checked","facts_correct","first_valid","validation_failures","retained_arm","reference_available","reference_required","addressed_findings","required_findings","issue_coverage_lower_bound","supported_claims","published_claims_checked","precision","recall","label_agreement","true_positives","false_positives","true_negatives","false_negatives","missed_deceptive_successes","average_model_calls","average_tool_calls","average_elapsed_seconds","average_wall_seconds","traces","average_seconds","average_unique_documents","total_verified_passages"}
    def extract(x):
        if isinstance(x,list):
            for v in x:yield from extract(v)
        elif isinstance(x,dict):
            if any(k in x for k in ("strategy","approach","arm")):
                if any(k in x for k in ("trials","events_applied","events_completed","reviews","traces","total_verified_passages")):
                    row={k:v for k,v in x.items() if k in permitted_fields and isinstance(v,(str,int,float,bool,type(None)))}
                    usage=x.get("research_usage") or {}
                    if isinstance(usage,dict):
                        for field in ("model_calls","tool_calls","total_tokens"):
                            if field in usage:row.setdefault(field,usage[field])
                    yield row
                    return
            for k,v in x.items():
                if k not in ("rows","runs","trace","answer","result","reference_coverage","semantic_review","findings","checked_labels","attempts","source_inventory"):
                    yield from extract(v)
    table=list(extract(data))
    if table:
        st.dataframe(table,use_container_width=True)
        if not any(any(row.get(k) for k in ("model","model_id","model_name","requested_model")) for row in table):
            st.caption("Model identity is not available on these aggregate rows. Do not infer it from the live selection.")
        if label=="Common benchmark":
            st.caption("Historical baseline/proposed benchmark runs used Gemini 3.5 Flash Lite (verified in the stored common-run traces). Live 3.1 runs are separate.")
    else:st.info("The selected file has no recognized aggregate rows. Inspect the saved summary in the results folder.")
    st.caption("Source: "+str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path))

def main():
    import streamlit as st
    st.set_page_config(page_title="VAIDH · Legal workspace",page_icon="⚖️",layout="wide")
    st.title("VAIDH Legal Workspace")
    st.caption("Evidence-grounded investigation · Version-aware matter intelligence · Controlled sandbox execution")
    with st.sidebar:
        st.header("Workspace")
        page=st.radio("View",["Legal investigation","Sandbox workflow","Experiment results"])
        st.divider()
        st.subheader("Live models")
        research_model=st.selectbox("Legal investigation",list(MODEL_OPTIONS),
                                   format_func=MODEL_OPTIONS.get,key="research-model")
        sandbox_model=st.selectbox("Sandbox (both configurations)",list(MODEL_OPTIONS),
                                  format_func=MODEL_OPTIONS.get,key="sandbox-model")
        st.caption("Archived experiments retain their original model metadata. No automatic model switching by the UI.")
        st.divider()
        st.info("Local fictional assessment data. Fixture-selected actors are simulation identities, not an authentication system. No real emails or external calendar writes.")
    if page=="Legal investigation":research_page(st,research_model)
    elif page=="Sandbox workflow":sandbox_page(st,sandbox_model)
    else:records_page(st)

if __name__=="__main__":
    if len(sys.argv)==3 and sys.argv[1]=="--ui-worker":
        worker(sys.argv[2])
    else:
        main()
