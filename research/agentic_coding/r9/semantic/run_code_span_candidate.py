"""Candidate DEV-only genuine repository-disjoint code-span ranking of a reviewed R9 Task B checkpoint.
No final route or arbitrary code execution. Gate must pin the exact checkpoint,
generator/scorer sources and deterministic dev-row digest before inference.
"""
from __future__ import annotations
import argparse,hashlib,json,random,sys,math
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
ATTRIBUTION_PINS={"attribution_train.jsonl":"9c54e5b7ba3a2010f93fe63fb68aa7884ce857b0b4eeddd50ba2ee1603d81540",
                  "attribution_val.jsonl":"052943044026c5c412974f3f121ae9eac209c74cc807b42a427f54b53d5afcb0"}
sys.path.insert(0,str(ROOT/"bench"))
import screen_architecture as screen
from semantic_score import code_span_dev
from code_span_tasks import generate_dev_code

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def semantic_sources(kind):
    names=["run_code_span_candidate.py","run_code_span_dev.py","semantic_score.py","test_semantic_score.py","code_span_tasks.py","test_code_span_tasks.py","code_span_aggregate.json"]
    if kind!="code_span":raise ValueError("code span dev only")
    return {name:sha(Path(__file__).with_name(name)) for name in names}

def rows_digest(rows):
    h=hashlib.sha256()
    for row in rows:h.update(json.dumps(row,sort_keys=True,separators=(",",":"),ensure_ascii=True).encode()+b"\n")
    return h.hexdigest()

def load_rows(kind,args):
    if kind!="code_span":raise ValueError("code span dev only")
    if any(sha(args.code_data/k)!=v for k,v in ATTRIBUTION_PINS.items()):raise ValueError("full attribution metadata drift")
    rows,agg=generate_dev_code(args.code_data)
    if agg!=json.loads(Path(__file__).with_name("code_span_aggregate.json").read_text())["code_span"]:
        raise ValueError("reviewed code-span row/audit drift")
    return rows

def check_semantic_gate(a,sources,rows,report_hash,checkpoint_hash,training_review):
    marker=json.loads(a.semantic_approval.read_text())
    expected=dict(scope="R9 code span candidate dev only",kind=a.kind,name=a.name,semantic_sources=sources,
                  dev_rows_sha256=rows_digest(rows),report_sha256=report_hash,checkpoint_sha256=checkpoint_hash,
                  training_review_sha256=training_review,attribution_hashes=ATTRIBUTION_PINS,context=128,decode_limit=40,free_per_tier=8)
    if marker.get("approved") is not True or any(marker.get(k)!=v for k,v in expected.items()):
        raise ValueError("independent semantic dev review mismatch")
    return sha(a.semantic_approval)

def wilson(k,n,z=1.959963984540054):
    p=k/n;den=1+z*z/n;mid=(p+z*z/(2*n))/den
    half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [max(0.,mid-half),min(1.,mid+half)]

def add_intervals(result):
    for section in ("forced_selection","free_generation"):
        d=result[section];total=sum(v["n"] for v in d.values());correct=sum(v["exact"] for v in d.values())
        for v in d.values():v["wilson95_exact_rate"]=wilson(v["exact"],v["n"])
        result[section+"_total"]={"n":total,"exact":correct,"exact_rate":correct/total,"wilson95_exact_rate":wilson(correct,total)}
    return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True);p.add_argument("--kind",required=True,choices=("code_span",))
    p.add_argument("--module",type=Path);p.add_argument("--candidate-test",type=Path);p.add_argument("--dependency",action="append",type=Path,default=[])
    p.add_argument("--workflow-data",type=Path,required=True);p.add_argument("--code-data",type=Path,required=True)
    p.add_argument("--training-approval",type=Path,required=True);p.add_argument("--semantic-approval",type=Path,required=True)
    p.add_argument("--checkpoint",type=Path,required=True);p.add_argument("--report",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.task="workflow_code";a.approval=a.training_approval
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    if str(torch.__version__)!="2.7.1+cpu":raise ValueError("training torch version drift")
    sources=screen.canonical_sources();candidate=screen.candidate_hashes(a)
    _,data_hashes,dry=screen.prepare_task(a)
    reviewed_params,reviewed_init,training_review=screen.gate(a,sources,candidate,data_hashes,dry)
    report=json.loads(a.report.read_text());conf=report["config"]
    checks=dict(name=a.name,task="workflow_code",sources=sources,candidate=candidate,data_hashes=data_hashes,
                review_sha256=training_review,params=reviewed_params,initialization_digest=reviewed_init)
    if any(conf.get(k)!=v for k,v in checks.items()) or report.get("source_data_rechecked") is not True:
        raise ValueError("terminal training report provenance mismatch")
    if report["trace"][-1]["step"]!=600 or report["counts"]!=screen.PIN_WORKFLOW_COUNTS or report["input_digest"]!=screen.PIN_WORKFLOW_FINAL:
        raise ValueError("terminal training counts/digest mismatch")
    rows=load_rows(a.kind,a);ss=semantic_sources(a.kind);rh=sha(a.report);ch=sha(a.checkpoint)
    review=check_semantic_gate(a,ss,rows,rh,ch,training_review)
    # Only approved local weights, no untrusted pickle globals.
    ck=torch.load(a.checkpoint,map_location="cpu",weights_only=True)
    if ck["config"]!=conf or ck["step"]!=600 or ck["counts"]!=report["counts"] or ck["input_digest"]!=report["input_digest"]:
        raise ValueError("checkpoint mismatch")
    seed=screen.TASKS["workflow_code"]["seed"];random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    model=screen.build_candidate(a)
    if screen.initialization_digest(model)!=reviewed_init:raise ValueError("checkpoint model source/init mismatch")
    model.load_state_dict(ck["model"])
    result=add_intervals(code_span_dev(model,rows,context=128,decode_limit=40,do_free=True,free_per_tier=8))
    if (semantic_sources(a.kind),sha(a.report),sha(a.checkpoint),sha(a.semantic_approval))!=(ss,rh,ch,review) or any(sha(a.code_data/k)!=v for k,v in ATTRIBUTION_PINS.items()):
        raise ValueError("semantic post-run source/checkpoint/review drift")
    out=dict(kind=a.kind,split="dev",name=a.name,semantic_sources=ss,dev_rows_sha256=rows_digest(rows),
             checkpoint_sha256=ch,report_sha256=rh,training_review_sha256=training_review,semantic_review_sha256=review,
             positions_context=128,decode_limit=40,free_per_tier=8,attribution_hashes=ATTRIBUTION_PINS,result=result,
             note="Dev-only genuine repository-disjoint continuation selection from exact public val, five-option ranking separate from bounded free exact text. No semantics/execution/official SWE/final.")
    screen.json_write(a.out,out)
if __name__=="__main__":main()
