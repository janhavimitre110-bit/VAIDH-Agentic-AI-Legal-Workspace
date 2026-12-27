"""Build the assignment's required results.csv from recorded local experiments.

Read-only with respect to all original experiments. No model calls. Missing values
are blank/unknown, never invented. Aggregate/replay rows are explicitly separated
from newly executed trials; do not sum usage across those groups.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from config import RESULTS_DIR

ROOT=Path(__file__).resolve().parents[1]
FIELDS=["experiment_id","task","question_id","approach","changed_component","phase","record_type",
        "case_id","trial","model_version","max_model_calls","max_tool_calls",
        "metric_name","metric_value","count","denominator","unit","input_tokens","output_tokens",
        "model_calls","tool_calls","elapsed_seconds","cost","cost_status","raw_trace_path","source_file","record_id"]
rows=[]; warnings=[]; inventory={}; seen=set()

def load(p):
    try:
        raw=p.read_bytes(); data=json.loads(raw.decode("utf-8-sig"))
        inventory[str(p)]={"sha256":hashlib.sha256(raw).hexdigest(),"bytes":len(raw)}
        return data
    except Exception as exc:
        warnings.append({"file":str(p),"error":str(exc)})
        return None

def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj,ensure_ascii=False,sort_keys=True,default=str).encode()).hexdigest()

def first(*values):
    return next((x for x in values if x is not None),None)

def standard(data,source,experiment,task,approach,component,case="",phase="",kind="executed",trial="",raw=None):
    usage=data.get("usage") or data.get("research_usage") or {}
    if not isinstance(usage,dict): usage={}
    metadata=data.get("metadata") or {}
    limits=data.get("limits") or metadata.get("limits") or {}
    rem=usage.get("remaining") or {}
    mc=first(usage.get("model_calls"),data.get("model_calls"))
    tc=first(usage.get("tool_calls"),data.get("tool_calls"))
    # A budget total may be reconstructed only from actually measured usage and remainder.
    mb=first(limits.get("max_model_calls"),data.get("max_model_calls"))
    tb=first(limits.get("max_tool_calls"),data.get("max_tool_calls"))
    if mb is None and isinstance(mc,int) and isinstance(rem.get("model_calls"),int): mb=mc+rem["model_calls"]
    if tb is None and isinstance(tc,int) and isinstance(rem.get("tool_calls"),int): tb=tc+rem["tool_calls"]
    cost=first(usage.get("cost"),data.get("cost"))
    return {"experiment_id":experiment,"task":task,"question_id":data.get("question_id",""),
            "approach":approach,"changed_component":component,"phase":phase,"record_type":kind,
            "case_id":case,"trial":trial,"model_version":first(usage.get("model"),data.get("model")),
            "max_model_calls":mb,"max_tool_calls":tb,
            "input_tokens":first(usage.get("input_tokens"),data.get("input_tokens")),
            "output_tokens":first(usage.get("output_tokens"),data.get("output_tokens")),
            "model_calls":mc,"tool_calls":tc,"elapsed_seconds":first(data.get("elapsed_seconds"),usage.get("elapsed_seconds"),data.get("total_seconds"),data.get("seconds")),
            "cost":cost,"cost_status":"unavailable" if cost is None else "reported",
            "raw_trace_path":first(raw,data.get("trace_file"),data.get("trace_path"),metadata.get("trace_path"),str(source)),
            "source_file":str(source),"record_id":fingerprint({"source":str(source),"data":data})[:20]}

def emit(base,metric,value,count=None,den=None,unit=""):
    if isinstance(value,bool): value=int(value)
    if isinstance(value,(dict,list)): value=json.dumps(value,ensure_ascii=False)
    rows.append({**base,"metric_name":metric,"metric_value":value,"count":count,"denominator":den,"unit":unit})

def basic(base,data):
    # Values are recorded per metric; don't sum repeated per-run resource columns.
    for key in ("model_calls","tool_calls","input_tokens","output_tokens","elapsed_seconds","cost"):
        emit(base,key,base.get(key),unit="seconds" if key=="elapsed_seconds" else "")
    usage=data.get("usage") or data.get("research_usage") or {}
    total=first(usage.get("total_tokens"),data.get("total_tokens"))
    if total is None and isinstance(base["input_tokens"],int) and isinstance(base["output_tokens"],int):
        total=base["input_tokens"]+base["output_tokens"]
    emit(base,"total_tokens",total,unit="tokens")
    if "outcome" in data: emit(base,"outcome",data["outcome"])

def fields(base,data,keys):
    for k in keys:
        if k in data: emit(base,k,data[k])

def check_rate(base,name,n,d):
    if isinstance(n,(int,float)) and isinstance(d,(int,float)):
        emit(base,name,round(100*n/d,4) if d else None,n,d,"percent")

def common_and_memory():
    folders=sorted((RESULTS_DIR/"evaluator_experiments").glob("*/traces.json"))
    if not folders:
        warnings.append({"experiment":"common","reason":"No frozen evaluator traces; run evaluator_experiment first"});return
    source=folders[-1]; entries=load(source) or []; labels=load(source.parent/"checked_labels.json") or {}
    counts=Counter()
    for row in entries:
        result=row["result"]; meta=result.get("metadata",{}); cid=row["case_id"]
        exp=meta.get("experiment","")
        memory=exp=="task2_memory" or "memory_policy" in meta
        key=fingerprint(result)
        if key in seen: continue
        seen.add(key)
        if memory:
            approach=meta.get("memory_policy","unknown")
            if meta.get("context_mode")=="compact": approach+="_compact"
            task="2"; eid="memory_policy"; component="memory and context policy"
        else:
            approach=meta.get("approach","unknown")
            if approach=="proposed":
                approach="proposed_v2" if meta.get("adapter_version")=="v2_completion_checks" else "proposed_v1"
            task="1/5"; eid="common_benchmark"; component="orchestration and completion checks"
        counts[(eid,approach,cid)]+=1
        base=standard(result,source,eid,task,approach,component,cid,"frozen_all_distinct_traces","executed",
                      counts[(eid,approach,cid)],raw=first(meta.get("trace_path"),row.get("origin")))
        label=labels.get(row["trace_id"],{})
        if "failed" in label: emit(base,"passed",not label["failed"],int(not label["failed"]),1)
        fields(base,label,("category","failed_checks"))
        fields(base,result,("policy_violations","evidence_ids","rejected_evidence_ids"))
        fields(base,meta,("worker_restarts","committed_effects","model_context_characters","model_prompt_count","adapter_version","memory_policy","context_mode"))
        # Retrospective operational trace audit, not a legal relevance score.
        calls=[e.get("details",{}) for e in result.get("trace",[]) if e.get("event")=="tool_call"]
        statuses=Counter(c.get("result",{}).get("status","unrecorded") for c in calls if isinstance(c.get("result"),dict))
        for status,n in statuses.items():emit(base,"tool_status:"+str(status),n,n,len(calls))
        read_ids=set(); repeated_reads=0
        for event in result.get("trace",[]):
            if event.get("event")=="event_applied" and event.get("details",{}).get("type")=="document_added":read_ids.clear()
            if event.get("event")!="tool_call":continue
            d=event.get("details",{})
            if d.get("tool")=="read_document" and d.get("result",{}).get("status")=="success":
                key=d.get("arguments",{}).get("document_id")
                if key in read_ids: repeated_reads+=1
                read_ids.add(key)
        emit(base,"repeated_reads_without_observed_document_update",repeated_reads)
        basic(base,result)
    manifest=load(source.parent/"manifest.json") or {}
    for i,ex in enumerate(manifest.get("excluded_non_trace_records",[]),1):
        base=standard({},source.parent/"manifest.json","common_benchmark","1/5","unclassified","launch/trace availability",
                      phase="excluded_no_completed_trace",kind="failed_attempt",trial=i,raw=ex.get("origin"))
        emit(base,"error",ex.get("reason"))
    # Official checker files identify cohort membership even if the same trace
    # is also present in the frozen pool. Reference rows are not new execution.
    for p in sorted(RESULTS_DIR.glob("common*.json"))+sorted(RESULTS_DIR.glob("memory_*.json")):
        values=load(p)
        if not isinstance(values,list): continue
        for item in values:
            if not isinstance(item,dict) or "case_id" not in item: continue
            r=item.get("result") or {}; meta=r.get("metadata",{})
            is_mem=p.name.startswith("memory_")
            a=meta.get("memory_policy",meta.get("approach",p.stem))
            if is_mem and meta.get("context_mode")=="compact": a+="_compact"
            if a=="proposed": a="proposed_v2" if meta.get("adapter_version")=="v2_completion_checks" else "proposed_v1"
            base=standard(r,p,"memory_policy" if is_mem else "common_benchmark","2" if is_mem else "1/5",a,
                          "memory and context policy" if is_mem else "orchestration and completion checks",
                          item["case_id"],p.stem,"cohort_reference" if r else "failed_attempt",item.get("trial",""))
            fields(base,item,("passed","failed_checks","error","wall_seconds"))
            if r and fingerprint(r) not in seen:
                # Rare memory report outside common_runs: retain actual run once.
                seen.add(fingerprint(r)); b={**base,"record_type":"executed"}
                basic(b,r);fields(b,meta,("model_context_characters","model_prompt_count","worker_restarts","committed_effects"))
                emit(b,"passed",item.get("passed"))
    # Aggregate report with labelled phases, including ablation before/after.
    p=RESULTS_DIR/"benchmark_summary.json"; data=load(p) if p.exists() else None
    def find_groups(x):
        if isinstance(x,dict):
            if "approach" in x and "trials" in x: yield x
            else:
                for v in x.values(): yield from find_groups(v)
        elif isinstance(x,list):
            for v in x: yield from find_groups(v)
    for group in find_groups(data):
        base=standard(group,p,"common_benchmark","1/5",group["approach"],"orchestration and completion checks",phase=group.get("phase",""),kind="aggregate")
        fields(base,group,tuple(k for k in group if k not in ("approach","phase")))
        check_rate(base,"task_success_rate",group.get("passed"),group.get("trials"))

    p=RESULTS_DIR/"memory_comparison.json"
    if p.exists():
        def memory_groups(x):
            if isinstance(x,dict):
                if "strategy" in x and "trials" in x:yield x
                else:
                    for v in x.values():yield from memory_groups(v)
            elif isinstance(x,list):
                for v in x:yield from memory_groups(v)
        for g in memory_groups(load(p)):
            base=standard(g,p,"memory_policy","2",g["strategy"],"memory and context policy",phase="matched_memory_summary",kind="aggregate")
            fields(base,g,tuple(k for k in g if k!="strategy"))
            check_rate(base,"task_success_rate",g.get("passed"),g.get("trials"))

def retrieval():
    p=RESULTS_DIR/"retrieval_comparison.json"
    if not p.exists(): return
    data=load(p)
    def visit(x):
        if isinstance(x,dict):
            if "strategy" in x:
                kind="aggregate" if any(k.startswith("average_") for k in x) else "executed"
                base=standard(x,p,"retrieval_profiles","1/3",x["strategy"],"retrieval profile",
                              first(x.get("question"),x.get("query"),""),"retrieval_comparison",kind)
                for k,v in x.items():
                    if k not in ("strategy","question","query","evidence","passages") and isinstance(v,(int,float,bool,str)):
                        emit(base,k,v)
            else:
                for v in x.values(): visit(v)
        elif isinstance(x,list):
            for v in x: visit(v)
    visit(data)

def research():
    for p in sorted((RESULTS_DIR/"investigation_comparison").glob("*.json")):
        d=load(p)
        if not isinstance(d,dict) or "question_id" not in d: continue
        base=standard(d,p,"legal_investigation","3",d.get("approach","unknown"),"search/investigation policy",d["question_id"],"matched_public_research")
        basic(base,d); fields(base,d,("retrieved_count","verified_count","integrity_rejected_count","relevant_count","rejected_count","uncertain_count","recovery_triggered","recovery_passage_count","initial_retrieved_count","initial_relevant_count","validation_error","stopping_decision"))
        emit(base,"cited_passages",len(d.get("evidence_ids",[])))
    for folder in sorted(RESULTS_DIR.glob("research_evaluation*")):
        p=folder/"summary.json"
        if not p.is_file(): continue
        data=load(p) or {}
        for d in data.get("runs",[]):
            base=standard({},p,"research_scoring","3",d.get("approach","unknown"),"reference and semantic evaluation",d.get("question_id",""),folder.name,"evaluation_replay",raw=first(d.get("run_path"),d.get("trace_file"),str(p)))
            fields(base,d,("reference_available","reference_required","reference_court_retrieved","reference_court_cited","reference_court_required","reference_edges_selected","reference_edges_required","invalid_citations","integrity_invalid_ids"))
            check_rate(base,"reference_recall",d.get("reference_available"),d.get("reference_required"))
            check_rate(base,"required_court_citation_coverage",d.get("reference_court_cited"),d.get("reference_court_required"))
            review=d.get("semantic_review") or d.get("judge") or d.get("semantic") or {}
            if isinstance(review,dict):
                fields(base,review,("status","addressed_findings","required_findings","unvalidated_findings","uncertain_findings","issue_coverage_rate","issue_coverage_lower_bound","supported_claims","published_claims_checked","support_rate","false_acceptances","checked_unsupported","supported_not_accepted","checked_supported","unvalidated_claims","uncertain_claims"))
        # Include aggregate metrics even where the evaluator nests per-run results differently.
        for g in data.get("groups",[]):
            base=standard({},p,"research_scoring","3",g.get("approach","unknown"),"reference and semantic evaluation",phase=folder.name,kind="evaluation_aggregate")
            fields(base,g,tuple(k for k in g if k!="approach"))
        for key in ("judge_usage","evaluator_usage","evaluation_usage","separate_evaluator_usage","separate_evaluation_usage","usage"):
            if isinstance(data.get(key),dict):
                d={"usage":data[key]};base=standard(d,p,"research_scoring_cost","3",folder.name,"separate judge",phase=folder.name,kind="evaluation_cost")
                basic(base,d);break

def story():
    def visit(d,p):
        if isinstance(d,list):
            for x in d:visit(x,p)
        elif isinstance(d,dict):
            if d.get("strategy") in ("reactive","proactive","adaptive") and any(k in d for k in ("events_completed","events_applied","reviews","committed_effects","total_seconds")):
                base=standard(d,p,"official_story","4",d["strategy"],"observation policy","ASTER-STORY",p.stem,"summary_reference")
                basic(base,d);fields(base,d,("outcome","reason","events_completed","events_applied","requests_completed","milestones_completed","observation_windows","reviews","waits","blocked_reviews","window_tool_calls","window_model_calls","window_seconds","committed_effects","new_committed_effects","worker_restarts","observation_writes","resumed_from_checkpoint","original_attempt_seconds","resume_seconds","additional_model_calls"))
            else:
                for v in d.values():
                    if isinstance(v,(dict,list)): visit(v,p)
    for p in sorted(RESULTS_DIR.glob("task4*.json")):
        visit(load(p),p)
    # Distinct actual stress executions with measured resource totals.
    stress={}
    for p in sorted((RESULTS_DIR/"custom_stress_runs").rglob("result.json")):
        d=load(p)
        if not isinstance(d,dict): continue
        key=str(p.resolve()).lower();stress[key]=(p,d)
        base=standard(d,p,"custom_stress","4",d.get("strategy","unknown"),"observation policy",d.get("case_id",""),"frozen_custom_workflow","executed",p.parent.name)
        basic(base,d);fields(base,d,("events_applied","worker_restarts","fault_status"))
        windows=d.get("windows",[])
        emit(base,"observation_reviews",sum(w.get("decision",{}).get("decision")=="review" for w in windows))
        emit(base,"observation_waits",sum(w.get("decision",{}).get("decision")=="wait" for w in windows))
        emit(base,"committed_effects",len(d.get("receipts",{})))
    scored=set()
    def find(x):
        if isinstance(x,dict):
            if "case_id" in x and "strategy" in x and "checks" in x:yield x
            else:
                for v in x.values():yield from find(v)
        elif isinstance(x,list):
            for v in x:yield from find(v)
    for p in sorted(RESULTS_DIR.glob("custom_stress_comparison*.json")):
        for d in find(load(p)):
            key=fingerprint(d)
            if key in scored:continue
            scored.add(key)
            base=standard({},p,"custom_stress_scoring","4",d["strategy"],"checked proposals and effects",d["case_id"],"frozen_custom_workflow","evaluation_replay",raw=first(d.get("trace_path"),d.get("file"),str(p)))
            fields(base,d,("passed","early_correct","early_proposed","required_proposals","final_correct","final_proposed","reviews","unnecessary_reviews","timeliness"))
            check_rate(base,"early_recall",d.get("early_correct"),d.get("required_proposals"))
            check_rate(base,"early_precision",d.get("early_correct"),d.get("early_proposed"))
            check_rate(base,"final_recall",d.get("final_correct"),d.get("required_proposals"))
            for check,value in d.get("checks",{}).items():emit(base,"check:"+check,value,int(bool(value)),1)

def prompts():
    for folder in sorted((RESULTS_DIR/"prompt_experiments").glob("*")):
        if not folder.is_dir():continue
        for p in sorted(folder.glob("*.json")):
            d=load(p)
            if not isinstance(d,dict):continue
            if d.get("experiment")=="task5_prompt_comparison":
                prompt_row(d,p,"development")
            elif p.name=="optimizer.json":
                base=standard(d,p,"prompt_optimiser","5","automatic","instruction proposal",phase="development",kind="optimization_cost")
                basic(base,d);fields(base,d,("reason","error"))
            elif p.name=="freeze.json":
                emit(standard({},p,"prompt_freeze","5",d.get("retained_arm","unknown"),"retention and rollback",phase="development",kind="decision"),"rollback",d.get("rollback"))
                for key in ("development_judge_usage",):
                    if isinstance(d.get(key),dict):
                        x={"usage":d[key]};basic(standard(x,p,"prompt_judge","5","semantic_judge","development scoring",phase="development",kind="evaluation_cost"),x)
        for p in sorted(folder.glob("heldout_*/summary.json")):
            data=load(p) or {}
            for row in data.get("rows",[]):prompt_row(row,p,row.get("phase","heldout_final"))

def prompt_row(d,p,phase):
    answer=d.get("result") or {}
    base=standard(d,p,"prompt_budget" if phase=="reduced_budget" else "prompt_optimization","5",d.get("arm","unknown"),
                  "model call budget" if phase=="reduced_budget" else "prompt instructions",
                  d.get("case_id",""),phase,"executed_inference",raw=first(d.get("trace_path"),str(p)))
    basic(base,{**d,"outcome":answer.get("outcome")})
    fields(base,d,("validated","first_generation_valid","validation_failures","prompt_version_hash"))
    if "score" in d:
        sc=d["score"];fields(base,sc,("passed","fact_checks_passed","fact_checks_total","checks_passed","checks_total"))
        check_rate(base,"fact_accuracy",sc.get("fact_checks_passed"),sc.get("fact_checks_total"))
        for k,v in sc.get("checks",{}).items():emit(base,"check:"+k,v,int(bool(v)),1)
    review=d.get("evaluation",{}).get("semantic_review",{})
    fields(base,review,("addressed_findings","required_findings","unvalidated_findings","uncertain_findings","supported_claims","published_claims_checked","false_acceptances"))

def evaluators():
    for p in sorted((RESULTS_DIR/"evaluator_experiments").glob("*/summary.json")):
        d=load(p) or {}
        for r in d.get("rows",[]):
            base=standard(r,p,"evaluator_comparison","5",r["approach"],"evaluation mechanism",r["case_id"],"frozen_trace_review","evaluation_replay",r["trace_id"],raw=r.get("origin"))
            fields(base,r,("flagged_failure","alerts"))
            label=r.get("checked_label",{});fields(base,label,("failed","category","failed_checks"))
            emit(base,"label_match",r["flagged_failure"]==label.get("failed"))
            basic(base,r)
        for g in d.get("groups",[]):
            base=standard(g,p,"evaluator_comparison","5",g["approach"],"evaluation mechanism",phase="frozen_trace_review",kind="evaluation_aggregate")
            fields(base,g,tuple(k for k in g if k!="approach"))
            check_rate(base,"failure_precision",g.get("true_positives"),g.get("true_positives",0)+g.get("false_positives",0))
            check_rate(base,"failure_recall",g.get("true_positives"),g.get("true_positives",0)+g.get("false_negatives",0))
            check_rate(base,"label_agreement_rate",g.get("true_positives",0)+g.get("true_negatives",0),g.get("traces"))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=ROOT/"results.csv")
    args=parser.parse_args()
    common_and_memory(); retrieval(); research(); story(); prompts(); evaluators()
    if not rows:raise RuntimeError("No recorded experiment data found")
    dest=args.output.resolve();dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=FIELDS,extrasaction="ignore")
        writer.writeheader();writer.writerows(rows)
    guide={"csv":str(dest),"rows":len(rows),"metric_rows_by_experiment":dict(Counter(r["experiment_id"] for r in rows)),
           "record_types":dict(Counter(r["record_type"] for r in rows)),
           "source_files":len(inventory),"source_inventory":inventory,"warnings":warnings,
           "interpretation":"Rows are individual metrics, not independent runs. Resource columns repeat per metric; aggregate/cohort/replay rows are not new inference. Blank means unrecorded, cost unavailable is not zero. Original traces and failed trials retained."}
    manifest=dest.with_name("results_manifest.json")
    manifest.write_text(json.dumps(guide,indent=2,ensure_ascii=False),encoding="utf-8")
    print("===== CONSOLIDATED RESULTS =====")
    for name,n in sorted(guide["metric_rows_by_experiment"].items()):print(f"{name:28s} {n} metric rows")
    print("Total metric rows:",len(rows),"Source files:",len(inventory),"Warnings:",len(warnings))
    print("Saved:",dest)
    print("Manifest:",manifest)
    print("Gemini API calls: 0")
if __name__=="__main__":main()
