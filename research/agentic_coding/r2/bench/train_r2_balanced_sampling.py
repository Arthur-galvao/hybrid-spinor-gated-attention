"""R2 class-balanced train-row sampling ablation with strict train/dev routes.
No final-holdout reader in training, no execute of generated code or shell commands.
"""
from __future__ import annotations
import argparse, hashlib, json, math, os, platform, random, resource, statistics, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parents[1]
R1=ROOT.with_name("r1") if ROOT.with_name("r1").is_dir() else ROOT.with_name("spinor-r1")
sys.path.insert(0,str(ROOT))
from arch.models_r2 import build_model
sys.path.insert(0,str(R1/"bench"))
from train import (batch, checkpoint_write, json_write, lr_schedule, sha256,
                   eval_agent, prompt_ids)
from r2_records import agent_batch, agent_loss
V=260

def group_train_actions(train):
    """Build groups only from training records; each index appears exactly once."""
    groups={}
    for index,row in enumerate(train):
        label=row["action"]
        if not isinstance(label,str) or len(label.encode("utf8"))!=1:
            raise ValueError("invalid training action label")
        groups.setdefault(label,[]).append(index)
    if not groups:
        raise ValueError("empty training set")
    return {label:groups[label] for label in sorted(groups)}

def record_indices(groups,train_length,batch_size,seed,step,sampling):
    rng=np.random.default_rng(np.random.SeedSequence([seed,step,7723]))
    if sampling=="uniform_records":
        return rng.integers(0,train_length,size=batch_size).tolist()
    if sampling!="uniform_classes":
        raise ValueError("invalid sampling mode")
    labels=list(groups)
    if len(labels)!=5:
        raise ValueError("expected five real training action classes")
    chosen=rng.integers(0,len(labels),size=batch_size)
    return [groups[labels[int(k)]][int(rng.integers(0,len(groups[labels[int(k)]])))] for k in chosen]

def sampled_agent_batch(train,groups,batch_size,context,seed,step,sampling):
    indices=record_indices(groups,len(train),batch_size,seed,step,sampling)
    if sampling=="uniform_records":
        # Use the original exact data/mask code for the control, with indices
        # reproduced only for audit metadata using the same local RNG.
        tensors=agent_batch(train,batch_size,context,seed,step)
    else:
        tensors=batch_rows([train[i] for i in indices],context)
    return tensors,indices

def sampling_summary(groups,draw_counts,unique_rows):
    return {label:{"available_train_rows":len(groups[label]),"sampled":draw_counts[label],
                   "unique_train_rows":len(unique_rows[label]),
                   "coverage_fraction":len(unique_rows[label])/len(groups[label])}
            for label in groups}


def load_records(data,source,context):
    if source=="proxy":
        stems=("proxy_train","proxy_dev")
    elif source=="real":
        # Real traces must have an independent leakage review approval file
        # containing immutable SHA256 of the exact train/dev source files.
        stems=(f"train_{context}",f"dev_{context}")
    else: raise ValueError(source)
    paths=[data/f"{s}.{suffix}" for s in stems for suffix in ("jsonl","npy")]
    hashes={p.name:sha256(p) for p in paths}
    if source=="real":
        approval=json.loads((data/"trajectory_review_approval.json").read_text())
        if approval.get("approved") is not True or any(approval.get("hashes",{}).get(k)!=v for k,v in hashes.items()):
            raise ValueError("real trajectory review approval missing or mismatched")
        reviewed_paths={
            "prepare_trajectories.py":data/"prepare_trajectories.py",
            "test_prepare.py":data/"test_prepare.py",
            "license_allowlist.json":data/"license_allowlist.json",
            "trajectory_stats.json":data/"trajectory_stats.json",
            "train_r2.py":ROOT/"bench"/"train_r2.py",
            "test_train_r2.py":ROOT/"bench"/"test_train_r2.py",
            "r2_records.py":R1/"bench"/"r2_records.py",
            "models.py":ROOT/"arch"/"models.py",
            "models_r2.py":ROOT/"arch"/"models_r2.py",
        }
        reviewed=approval.get("reviewed_source_hashes",{})
        if reviewed.keys()!=reviewed_paths.keys() or any(sha256(p)!=reviewed[k] for k,p in reviewed_paths.items()):
            raise ValueError("real trajectory review source drift")
    records=[]
    for stem in stems:
        rows=[json.loads(line) for line in (data/f"{stem}.jsonl").read_text().splitlines() if line]
        if not rows or len({r["id"] if "id" in r else (r["trajectory_id"],r["call_id"]) for r in rows})!=len(rows): raise ValueError("empty or duplicate record IDs")
        for row in rows:
            if not row["prompt"] or not row["completion"] or row["completion"][0]!=row["action"]:
                raise ValueError("bad target boundary")
            if row["action"] not in row["choices"] or any(len(c.encode("utf8"))!=1 for c in row["choices"]):
                raise ValueError("invalid action choices")
            if 1+len((row["prompt"]+row["completion"]).encode("utf8"))>context:
                raise ValueError("whole record cannot fit context")
        rebuilt=np.asarray([t for row in rows for t in [257,*(row["prompt"]+row["completion"]).encode("utf8"),258]],dtype=np.uint16)
        if not np.array_equal(rebuilt,np.load(data/f"{stem}.npy",allow_pickle=False)):
            raise ValueError("record/stream mismatch")
        records.append(rows)
    train,dev=records
    key="project" if source=="proxy" else "repository"
    if {r[key] for r in train}&{r[key] for r in dev}: raise ValueError("train/dev group overlap")
    return train,dev,hashes

def batch_rows(rows,context):
    """Same explicit masks as agent_batch, deterministic dev minibatch."""
    x=np.full((len(rows),context),256,dtype=np.int64); y=x.copy()
    valid=np.zeros_like(x,dtype=bool); completion=valid.copy(); action=valid.copy()
    for i,r in enumerate(rows):
        prefix=[257,*r["prompt"].encode("utf8")]
        seq=prefix+[*r["completion"].encode("utf8"),258]
        n=len(seq)-1
        if n>context: raise ValueError("record exceeds context")
        x[i,:n]=seq[:-1]; y[i,:n]=seq[1:]; valid[i,:n]=True
        completion[i,len(prefix)-1:n]=True; action[i,len(prefix)-1]=True
    return tuple(torch.from_numpy(v) for v in (x,y,valid,completion,action))

def lm_loss(model,x,y):
    return F.cross_entropy(model(x).reshape(-1,V),y.reshape(-1))

@torch.inference_mode()
def eval_code(model,code_val,args):
    model.eval()
    values=[]
    for j in range(args.val_batches):
        x,y=batch(code_val,args.batch,args.context,99173,j,0)
        values.append(float(lm_loss(model,x,y)))
    return statistics.mean(values)

@torch.inference_mode()
def eval_record_dev(model,rows,args,decode=False):
    """All dev records scored; labels only used for scoring, never fed into
    choice logits (causal architecture independently tested). Real command
    output retained as no raw prompts, completions or per-record predictions.
    """
    model.eval()
    totals=dict(valid=0,completion=0,action=0,all_nll=0.,completion_nll=0.,action_nll=0.)
    by_action={}
    for offset in range(0,len(rows),args.batch):
        subset=rows[offset:offset+args.batch]
        x,y,valid,completion,action=batch_rows(subset,args.context)
        logits=model(x)
        ce=F.cross_entropy(logits.reshape(-1,V),y.reshape(-1),reduction="none").reshape_as(y)
        for mask,k in ((valid,"all"),(completion,"completion"),(action,"action")):
            totals[k+"_nll"]+=float(ce[mask].double().sum())
        totals["valid"]+=int(valid.sum()); totals["completion"]+=int(completion.sum()); totals["action"]+=int(action.sum())
        action_logits=logits[action]
        assert len(action_logits)==len(subset)
        for row,z in zip(subset,action_logits):
            choice=max(row["choices"], key=lambda c:float(z[ord(c)]))
            unrestricted=int(z.argmax())==ord(row["action"])
            rec=by_action.setdefault(row["action"],dict(n=0,choice_correct=0,unrestricted_correct=0))
            rec["n"]+=1; rec["choice_correct"]+=choice==row["action"]; rec["unrestricted_correct"]+=unrestricted
    n=len(rows)
    result=dict(n=n,all_nll=totals["all_nll"]/totals["valid"],completion_nll=totals["completion_nll"]/totals["completion"],action_nll=totals["action_nll"]/totals["action"],
                choice_accuracy=sum(v["choice_correct"] for v in by_action.values())/n,unrestricted_accuracy=sum(v["unrestricted_correct"] for v in by_action.values())/n,
                macro_choice_accuracy=statistics.mean(v["choice_correct"]/v["n"] for v in by_action.values()),macro_unrestricted_accuracy=statistics.mean(v["unrestricted_correct"]/v["n"] for v in by_action.values()),by_action=by_action)
    if decode and args.source=="proxy":
        # Separate free-generation evaluation. The inherited function scores
        # all prompts and decodes balanced fixed subset; aggregate only.
        a=eval_agent(model,rows,args)
        result["decoded"]=a["decoded"]
        result["grammar_valid"]=a["structured_valid"]
        result["exact_completion"]=a["completion_exact"]
    return result

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--name",required=True)
    ap.add_argument("--seed",type=int,required=True)
    ap.add_argument("--objective",choices=("record_lm","completion_action"),required=True)
    ap.add_argument("--source",choices=("proxy","real"),default="proxy")
    ap.add_argument("--target",type=int,default=250000); ap.add_argument("--steps",type=int,default=300)
    ap.add_argument("--context",type=int,default=128);ap.add_argument("--batch",type=int,default=8)
    ap.add_argument("--lr",type=float,default=.003);ap.add_argument("--threads",choices=(1,2),type=int,default=2)
    ap.add_argument("--eval-every",type=int,default=100);ap.add_argument("--val-batches",type=int,default=12)
    ap.add_argument("--decode-cases",type=int,default=24);ap.add_argument("--decode-limit",type=int,default=32)
    ap.add_argument("--action-weight",type=float,default=1.)
    ap.add_argument("--sampling",choices=("uniform_records","uniform_classes"),default="uniform_records")
    ap.add_argument("--data",type=Path,default=ROOT/"data")
    ap.add_argument("--code-data",type=Path,default=R1/"data");ap.add_argument("--out",type=Path,default=ROOT/"bench"/"results")
    ap.add_argument("--resume",action="store_true");ap.add_argument("--stop-after",type=int)
    args=ap.parse_args()
    if min(args.target,args.steps,args.context,args.batch,args.eval_every,args.val_batches,args.decode_cases,args.decode_limit)<1 or args.action_weight<0: raise ValueError("invalid params")
    torch.set_num_threads(args.threads);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    if args.sampling=="uniform_classes" and (args.source!="real" or args.objective!="completion_action"):
        raise ValueError("class-balanced sampling restricted to real completion_action")
    train,dev,hashes=load_records(args.data,args.source,args.context)
    groups=group_train_actions(train)
    draw_counts={label:0 for label in groups}
    unique_rows={label:set() for label in groups}
    arrays={k:np.load(args.code_data/f"{k}.npy",mmap_mode="r",allow_pickle=False) for k in ("code_train","code_val")}
    hashes.update({k:sha256(args.code_data/f"{k}.npy") for k in arrays})
    model=build_model(args.name,V,target_params=args.target,max_seq_len=args.context)
    params=sum(p.numel() for p in model.parameters() if p.requires_grad)
    if abs(params/args.target-1)>.05: raise ValueError("parameter budget failed")
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,betas=(.9,.95),weight_decay=.01)
    run_dir=args.out/f"{args.source}-{args.objective}-{args.name}-{args.target}-s{args.seed}"
    run_dir.mkdir(parents=True,exist_ok=True);cp=run_dir/"checkpoint.pt"
    conf={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items() if k not in ("resume","out","stop_after","data","code_data")}
    codefiles=[Path(__file__),ROOT/"bench"/"train_r2.py",ROOT/"arch"/"models.py",ROOT/"arch"/"models_r2.py",R1/"bench"/"train.py",R1/"bench"/"r2_records.py",*sorted((ROOT/"arch"/"upstream").glob("*.py"))]
    conf.update(train_action_class_counts={label:len(rows) for label,rows in groups.items()},data_hashes=hashes,params=params,model_config=model.config,torch=str(torch.__version__),python=platform.python_version(),source_hashes={p.name:sha256(p) for p in codefiles})
    trace=[];times=[];losses=[];start=0;counts=dict(total_positions=0,code_supervised=0,agent_valid=0,agent_completion=0,agent_actions=0)
    if args.resume:
        last=torch.load(cp,map_location="cpu",weights_only=True)
        if last["config"]!=conf:raise ValueError("checkpoint config/provenance mismatch")
        model.load_state_dict(last["model"]);opt.load_state_dict(last["optimizer"]);torch.set_rng_state(last["rng"])
        trace=last["trace"];times=last["times"];losses=last["losses"];start=last["step"];counts=last["counts"]
        draw_counts=last["draw_counts"];unique_rows={label:set(rows) for label,rows in last["unique_rows"].items()}
    elif cp.exists():raise FileExistsError(cp)
    else: trace.append(dict(step=0,train_seconds=0.,code_nll=eval_code(model,arrays["code_val"],args)))
    end=args.steps if args.stop_after is None else args.stop_after
    if not start<=end<=args.steps:raise ValueError("invalid stop-after")
    for step in range(start,end):
        model.train();t=time.perf_counter();opt.zero_grad(set_to_none=True)
        for group in opt.param_groups:group["lr"]=lr_schedule(step,args.steps,args.lr)
        if step%4==3:
            (x,y,valid,completion,action),indices=sampled_agent_batch(train,groups,args.batch,args.context,args.seed,step,args.sampling)
            for i in indices:
                label=train[i]["action"]
                draw_counts[label]+=1;unique_rows[label].add(i)
            l=agent_loss(model(x),y,valid,completion,action,args.objective,args.action_weight)
            counts["agent_valid"]+=int(valid.sum());counts["agent_completion"]+=int(completion.sum());counts["agent_actions"]+=int(action.sum())
        else:
            x,y=batch(arrays["code_train"],args.batch,args.context,args.seed,step,0)
            l=lm_loss(model,x,y);counts["code_supervised"]+=args.batch*args.context
        if not torch.isfinite(l):raise FloatingPointError("nonfinite loss")
        l.backward();gn=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        if not torch.isfinite(gn):raise FloatingPointError("nonfinite gradient")
        opt.step();times.append(time.perf_counter()-t);losses.append(float(l.detach()));counts["total_positions"]+=args.batch*args.context
        if (step+1)%args.eval_every==0 or step+1==end:
            if (step+1)%args.eval_every==0 or step+1==args.steps:
                trace.append(dict(step=step+1,train_seconds=sum(times),counts=counts.copy(),code_nll=eval_code(model,arrays["code_val"],args),dev=eval_record_dev(model,dev,args,decode=(step+1==args.steps))))
                print(json.dumps(trace[-1]),flush=True)
            checkpoint_write(cp,dict(config=conf,step=step+1,model=model.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),trace=trace,times=times,losses=losses,counts=counts,draw_counts=draw_counts,unique_rows={label:sorted(rows) for label,rows in unique_rows.items()}))
    if end<args.steps: print(f"paused {end}/{args.steps}");return
    warm=min(5,len(times)-1);med=statistics.median(times[warm:])
    assert sum(draw_counts.values())==counts["agent_actions"]
    report=dict(config=conf,trace=trace,times=times,losses=losses,counts=counts,sampling_summary=sampling_summary(groups,draw_counts,unique_rows),train_seconds=sum(times),median_positions_s=args.batch*args.context/med,peak_process_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                supervised_positions=(counts["code_supervised"]+(counts["agent_valid"] if args.objective=="record_lm" else counts["agent_completion"])),aux_action_positions=(counts["agent_actions"] if args.objective=="completion_action" else 0),
                note="Total processed positions include right padding. Uniform-class sampling changes record exposure and supervised positions deliberately; only budget and model are matched. Sampling summaries contain aggregate train-only counts/coverage; no raw records. Real traces are teacher-forced action proxy, not SWE correctness. No generated commands are executed or logged. Actual hardware CPU.")
    json_write(run_dir/"report.json",report)
    print(json.dumps({k:v for k,v in report.items() if k not in ("trace","times","losses")},indent=2))
if __name__=="__main__": main()
