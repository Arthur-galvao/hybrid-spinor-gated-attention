"""R4 seed602 copy/scrambled replication on fixed clean oracle data/budget. No retuning.
Dev closed-loop evaluation uses strict host DSL; no final reader or execution.
"""
from __future__ import annotations
import argparse,hashlib,json,math,os,platform,random,resource,statistics,sys,time
from collections import Counter
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[1]
R3=ROOT.with_name("r3") if ROOT.with_name("r3").is_dir() else ROOT.with_name("spinor-r3")
sys.path.insert(0,str(R3))
from arch.models_r3 import build_model as build_r3_model
R1=ROOT.with_name("r1") if ROOT.with_name("r1").is_dir() else ROOT.with_name("spinor-r1")
R5=ROOT.with_name("r5") if ROOT.with_name("r5").is_dir() else ROOT.with_name("spinor-r5")
sys.path.insert(0,str(R5/"arch"))
from pointer_copy import build_pointer
sys.path.insert(0,str(ROOT/"env"))
from model_eval import load_train_oracle,evaluate_dev,SOURCE,V,BOS,EOS,PAD

TARGETS=(250000,500000,1000000)
NAMES=("transformer_pointer_copy","transformer_pointer_scrambled")
PINNED_SCRAMBLED_TRAINER="80c9398327a9b514aa93e751842dd4cd3929d1cc1a14a8639317549aa0f6ed2b"
EXPECTED_SEED602_DIGEST="8f87ed205e03e91a62f6517cb72b8776fdc4d2e924195c7ba4d4dc526aa5a539"
PINNED_COPY_TRAINER="009f47e712ab7c3a66527cd10ef5e7a7a82ddd181765903275123d59d86adb0d"
PINNED_POINTER="f474fdc05cc3f778dbbba16603244c58f506c0aaced7b8dd3a4555054bad6f78"
PINNED_CLEAN_TRAINER="1c5447693efe18453cd4b9e59c3ccc3fd5cd819f59ccb26c01b8a24500d2f5b0"
EXPECTED_INPUT_DIGEST="0f5729ae98c5c4a040d88c9d033f2a5e474cf887efdccffa6a2017cc2e5bca04"

def build_model(name,vocab,target_params,max_seq_len):
    if name not in NAMES or vocab!=260:raise ValueError("Isolated R4 seed602 copy/scrambled only")
    mode="copy" if name=="transformer_pointer_copy" else "scrambled"
    return build_pointer("transformer",target=target_params,context=max_seq_len,rank=8,mode=mode)

OBJECTIVES=("completion_action","record_lm")
CONTEXTS=(256,512)

def sha256(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def atomic_json(p,obj):
    tmp=p.with_suffix(p.suffix+".tmp")
    with tmp.open("w") as f:json.dump(obj,f,allow_nan=False,indent=2);f.write("\n")
    os.replace(tmp,p)

def atomic_checkpoint(p,obj):
    tmp=p.with_suffix(p.suffix+".tmp")
    torch.save(obj,tmp);os.replace(tmp,p)

def sample_batch(rows,batch,context,seed,step):
    ids=np.random.default_rng(np.random.SeedSequence([seed,step,7723])).integers(0,len(rows),size=batch)
    x=np.full((batch,context),PAD,np.int64);y=x.copy()
    valid=np.zeros_like(x,dtype=bool);completion=valid.copy();action=valid.copy()
    for b,j in enumerate(ids):
        r=rows[int(j)];prefix=[BOS,*r["prompt"].encode("utf8")]
        seq=prefix+[*r["completion"].encode("utf8"),EOS]
        n=len(seq)-1
        if n>context:raise ValueError("No silent truncation")
        x[b,:n]=seq[:-1];y[b,:n]=seq[1:];valid[b,:n]=True
        completion[b,len(prefix)-1:n]=True;action[b,len(prefix)-1]=True
    return [int(j) for j in ids],tuple(torch.from_numpy(a) for a in (x,y,valid,completion,action))

def masked_loss(logits,y,valid,completion,action,objective,action_weight):
    if objective not in OBJECTIVES:raise ValueError("objective")
    # Same explicit full-vocabulary R2 completion + additional first-action CE.
    z=logits.reshape(-1,V);labels=y.reshape(-1)
    if objective=="record_lm":return F.cross_entropy(z[valid.flatten()],labels[valid.flatten()])
    c=completion.flatten();a=action.flatten()
    return F.cross_entropy(z[c],labels[c])+action_weight*F.cross_entropy(z[a],labels[a])

def record_digest(prev,step,ids,rows,tensors):
    """Ordered index/ID+actual tensor hash chain; reports no raw IDs or content."""
    h=hashlib.sha256();h.update(bytes.fromhex(prev));h.update(step.to_bytes(8,"little"))
    for i in ids:
        h.update(i.to_bytes(8,"little"));h.update(rows[i]["id"].encode());h.update(b"\0")
    for t in tensors:
        a=t.detach().cpu().contiguous().numpy();h.update(str(a.shape).encode());h.update(a.dtype.str.encode());h.update(a.tobytes())
    return h.hexdigest()

def empty_counts():
    return dict(steps=0,records=0,processed_positions=0,valid_positions=0,completion_positions=0,
                action_positions=0,padding_positions=0,supervised_positions=0,aux_action_positions=0,
                action_targets={k:0 for k in "RWTS"},categories={})

def update_counts(c,ids,rows,tensors,objective,weight):
    x,y,valid,completion,action=tensors
    if torch.any(completion&~valid) or torch.any(action&~completion) or not torch.all(action.sum(1)==1):
        raise ValueError("Mask nesting/action invariant")
    n,v,co,ac=x.numel(),int(valid.sum()),int(completion.sum()),int(action.sum())
    c["steps"]+=1;c["records"]+=len(ids);c["processed_positions"]+=n
    c["valid_positions"]+=v;c["completion_positions"]+=co;c["action_positions"]+=ac;c["padding_positions"]+=n-v
    c["supervised_positions"]+=co if objective=="completion_action" else v
    c["aux_action_positions"]+=ac if objective=="completion_action" and weight>0 else 0
    for i in ids:
        r=rows[i];c["action_targets"][r["action"]]+=1
        cat=r["category"];c["categories"][cat]=c["categories"].get(cat,0)+1

def lr_schedule(step,total,peak):
    # Fixed linear warmup then cosine decay (R4 declared protocol).
    warm=min(30,max(1,total//10))
    if step<warm:return peak*(step+1)/warm
    return peak*(.1+.9*.5*(1+math.cos(math.pi*(step-warm)/max(1,total-warm))))

def source_hashes():
    files={f"r4/pointer/{Path(__file__).name}":Path(__file__),
           "r4/bench/train_repair.py":ROOT/"bench"/"train_repair.py",
           "r4/pointer/train_pointer_repair.py":ROOT/"pointer"/"train_pointer_repair.py",
           "r4/pointer/train_scrambled_pointer_repair.py":ROOT/"pointer"/"train_scrambled_pointer_repair.py",
           "r5/arch/pointer_copy.py":R5/"arch"/"pointer_copy.py",
           "r1/arch/models.py":R1/"arch"/"models.py"}
    for name in ("model_eval.py","repair_env.py","generate_tasks.py","policies.py"):
        files[f"r4/env/{name}"]=ROOT/"env"/name
    for name in ("models.py","models_r2.py","models_r3.py"):
        files[f"r3/arch/{name}"]=R3/"arch"/name
    files.update({f"r3/arch/upstream/{p.name}":p for p in sorted((R3/"arch"/"upstream").glob("*.py"))})
    files.update({f"r1/arch/upstream/{p.name}":p for p in sorted((R1/"arch"/"upstream").glob("*.py"))})
    return {k:sha256(v) for k,v in files.items()}

def expected_dev_hashes(data):
    # Only aggregate declaration is opened before training. Raw dev tasks stay closed.
    f=Path(data)/"task_stats.json"
    stats=json.loads(f.read_text())["splits"]["dev"]
    digest=stats.get("sha256")
    if not isinstance(digest,str) or len(digest)!=64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("Invalid declared dev SHA")
    return {"task_stats.json":sha256(f),"private_dev_tasks.jsonl":digest}

def verify_clean_prior(report,train_hashes,dev_expected,sources):
    prior=json.loads(Path(report).read_text());c=prior["config"]
    if (c["source"],c["name"],c["seed"],c["target"],c["context"],c["steps"],c["batch"],c["objective"])!=(SOURCE,"transformer",601,250000,256,600,4,"completion_action"):
        raise ValueError("Wrong frozen clean baseline")
    if prior["sample_digest"]!=EXPECTED_INPUT_DIGEST or c["train_hashes"]!=train_hashes or c["expected_dev_hashes"]!=dev_expected:
        raise ValueError("Baseline data/input pin mismatch")
    if sources.get("r5/arch/pointer_copy.py")!=PINNED_POINTER or sources.get("r4/bench/train_repair.py")!=PINNED_CLEAN_TRAINER:
        raise ValueError("Frozen R5/R4 source mismatch")
    for k,v in c["source_hashes"].items():
        if sources.get(k)!=v:raise ValueError("Frozen clean source drift: "+k)
    for k,v in sources.items():
        if k.startswith("r3/arch/upstream/") or k=="r3/arch/models.py":
            if sources.get(k.replace("r3/","r1/",1))!=v:
                raise ValueError("Actual pointer R1 baseline source differs from R3")
    return prior

def verify_copy_prior(report,clean,train_hashes,dev_expected,sources):
    prior=json.loads(Path(report).read_text());c=prior["config"]
    if (c["source"],c["name"],c["seed"],c["params"],c["target"],c["context"],c["steps"],c["batch"],c["objective"])!=(SOURCE,"transformer_pointer_copy",601,249122,250000,256,600,4,"completion_action"):
        raise ValueError("Wrong frozen copy arm")
    if prior["sample_digest"]!=EXPECTED_INPUT_DIGEST or prior["counts"]!=clean["counts"] or prior["unique_train_records_sampled"]!=clean["unique_train_records_sampled"]:
        raise ValueError("Copy arm input mismatch")
    if c["train_hashes"]!=train_hashes or c["expected_dev_hashes"]!=dev_expected:
        raise ValueError("Copy arm train/dev provenance mismatch")
    if sources.get("r4/pointer/train_pointer_repair.py")!=PINNED_COPY_TRAINER:
        raise ValueError("Frozen copy trainer mismatch")
    for k,v in c["source_hashes"].items():
        if sources.get(k)!=v:raise ValueError("Frozen copy source drift: "+k)
    if any(prior["dev"][k]!=clean["dev"][k] for k in ("selection","limits","baseline_same_cases","source_hashes")):
        raise ValueError("Copy arm dev setup differs")
    return prior

def verify_scrambled_prior(report,clean,copy,train_hashes,dev_expected,sources):
    prior=json.loads(Path(report).read_text());c=prior["config"]
    if (c["source"],c["name"],c["seed"],c["params"],c["target"],c["context"],c["steps"],c["batch"],c["objective"])!=(SOURCE,"transformer_pointer_scrambled",601,249122,250000,256,600,4,"completion_action"):
        raise ValueError("Wrong frozen scrambled arm")
    if prior["sample_digest"]!=EXPECTED_INPUT_DIGEST or prior["counts"]!=clean["counts"] or prior["unique_train_records_sampled"]!=clean["unique_train_records_sampled"]:
        raise ValueError("Scrambled arm input mismatch")
    if c["train_hashes"]!=train_hashes or c["expected_dev_hashes"]!=dev_expected:
        raise ValueError("Scrambled arm train/dev provenance mismatch")
    if sources.get("r4/pointer/train_scrambled_pointer_repair.py")!=PINNED_SCRAMBLED_TRAINER:
        raise ValueError("Frozen scrambled trainer mismatch")
    for k,v in c["source_hashes"].items():
        if sources.get(k)!=v:raise ValueError("Frozen scrambled source drift: "+k)
    if any(prior["dev"][k]!=copy["dev"][k] for k in ("selection","limits","baseline_same_cases","source_hashes")):
        raise ValueError("Scrambled prior dev setup differs")
    if copy["dev"]["model"]["all"]["hidden_pass_rate_at_submit"]<=prior["dev"]["model"]["all"]["hidden_pass_rate_at_submit"]:
        raise ValueError("Replication precondition: copy prior must beat scrambled")
    return prior

def declared_seed602():
    f=Path(__file__).with_name("prospective_seed602_digest.json")
    x=json.loads(f.read_text())
    if (x["seed"],x["steps"],x["context"],x["batch"],x["sample_digest"])!=(602,600,256,4,EXPECTED_SEED602_DIGEST):
        raise ValueError("Seed602 prospective manifest mismatch")
    return x,sha256(f)

def approval_payload(data,baseline_report,copy_report,scrambled_report):
    _,train_hashes=load_train_oracle(data,source=SOURCE)
    sources=source_hashes();dev_expected=expected_dev_hashes(data)
    clean=verify_clean_prior(baseline_report,train_hashes,dev_expected,sources)
    copy=verify_copy_prior(copy_report,clean,train_hashes,dev_expected,sources)
    verify_scrambled_prior(scrambled_report,clean,copy,train_hashes,dev_expected,sources)
    _,dry_sha=declared_seed602()
    return {"source":"repair_r4_seed602_pointer_replication","source_hashes":sources,"train_hashes":train_hashes,
            "expected_dev_hashes":dev_expected,"baseline_report_sha256":sha256(baseline_report),
            "copy_report_sha256":sha256(copy_report),"scrambled_report_sha256":sha256(scrambled_report),
            "dry_seed602_sha256":dry_sha}

def verify_approval(path,payload):
    a=json.loads(Path(path).read_text())
    if a.get("approved") is not True or any(a.get(k)!=v for k,v in payload.items()):
        raise ValueError("Independent review approval missing/mismatched")
    return sha256(path)

def validate(a):
    if a.source!=SOURCE or a.name not in NAMES or a.target not in TARGETS or a.context not in CONTEXTS or a.objective not in OBJECTIVES:
        raise ValueError("Invalid source/model/config")
    if a.seed<0 or min(a.steps,a.batch,a.checkpoint_every,a.decode_count,a.max_steps,a.decode_limit)<1:
        raise ValueError("Invalid budget")
    if a.max_steps>12 or a.decode_limit>32 or a.threads not in (1,2):raise ValueError("Bounds exceeded")
    if not math.isfinite(a.lr) or a.lr<=0 or not math.isfinite(a.action_weight) or a.action_weight<0:raise ValueError("Loss/LR")
    if a.objective=="record_lm" and a.action_weight!=0:raise ValueError("record_lm action weight must be 0")
    if a.stop_after is not None and not 1<=a.stop_after<=a.steps:raise ValueError("stop-after")
    fixed=(a.seed,a.target,a.context,a.steps,a.batch,a.threads,a.objective,a.lr,a.action_weight,a.decode_count,a.case_seed,a.baseline_seed,a.max_steps,a.decode_limit)
    if fixed!=(602,250000,256,600,4,1,"completion_action",.003,1.,24,4617,42017,12,32):raise ValueError("Preregistered matched pointer config only")

def load_checkpoint(cp,conf,rows):
    state=torch.load(cp,map_location="cpu",weights_only=True)
    required={"config","step","model","optimizer","rng","times","losses","counts","sample_digest","sampled_indices"}
    if not isinstance(state,dict) or set(state)!=required or state["config"]!=conf:
        raise ValueError("Checkpoint provenance/schema mismatch")
    n=state["step"];c=state["counts"]
    if type(n) is not int or not 0<=n<=conf["steps"] or len(state["times"])!=n or len(state["losses"])!=n:
        raise ValueError("Checkpoint step/timing mismatch")
    if c["steps"]!=n or len(state["sampled_indices"])!=n*conf["batch"] or any(type(i)is not int or not 0<=i<len(rows) for i in state["sampled_indices"]):
        raise ValueError("Checkpoint sample/count mismatch")
    # Rebuild deterministic sampler chain and exact count invariants before resume.
    digest="00"*32;recount=empty_counts();allids=[]
    for s in range(n):
        ids,tensors=sample_batch(rows,conf["batch"],conf["context"],conf["seed"],s)
        allids.extend(ids);digest=record_digest(digest,s,ids,rows,tensors)
        update_counts(recount,ids,rows,tensors,conf["objective"],conf["action_weight"])
    if digest!=state["sample_digest"] or allids!=state["sampled_indices"] or recount!=c:
        raise ValueError("Checkpoint sampler/digest mismatch")
    return state

def run(a):
    validate(a)
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    rows,train_hashes=load_train_oracle(a.data,source=SOURCE)
    sources=source_hashes()
    dev_expected=expected_dev_hashes(a.data)
    prior=verify_clean_prior(a.baseline_report,train_hashes,dev_expected,sources)
    copy_prior=verify_copy_prior(a.copy_report,prior,train_hashes,dev_expected,sources)
    scramble_prior=verify_scrambled_prior(a.scrambled_report,prior,copy_prior,train_hashes,dev_expected,sources)
    dry,dry_sha=declared_seed602()
    payload={"source":"repair_r4_seed602_pointer_replication","source_hashes":sources,"train_hashes":train_hashes,"expected_dev_hashes":dev_expected,"baseline_report_sha256":sha256(a.baseline_report),"copy_report_sha256":sha256(a.copy_report),"scrambled_report_sha256":sha256(a.scrambled_report),"dry_seed602_sha256":dry_sha}
    review_hash=verify_approval(a.approval,payload)
    model=build_model(a.name,V,target_params=a.target,max_seq_len=a.context)
    params=sum(p.numel() for p in model.parameters() if p.requires_grad)
    if params!=copy_prior["config"]["params"] or params!=249122:raise ValueError("Matched pointer parameter mismatch")
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,betas=(.9,.95),weight_decay=.01)
    path=Path(a.out)/f"{SOURCE}-{a.objective}-{a.name}-{a.target}-T{a.context}-B{a.batch}-s{a.seed}-N{a.steps}"
    path.mkdir(parents=True,exist_ok=True);cp=path/"checkpoint.pt";report_file=path/"report.json"
    conf={k:v for k,v in vars(a).items() if k not in ("resume","stop_after","out","data","approval","baseline_report","copy_report","scrambled_report")}
    conf.update(source_hashes=sources,train_hashes=train_hashes,expected_dev_hashes=dev_expected,baseline_report_sha256=payload["baseline_report_sha256"],copy_report_sha256=payload["copy_report_sha256"],scrambled_report_sha256=payload["scrambled_report_sha256"],dry_seed602_sha256=dry_sha,approval_sha256=review_hash,
                params=params,model_config=model.config,torch=str(torch.__version__),python=platform.python_version(),
                device="CPU",vocab=V,schedule="repair_only",sampler="SeedSequence(seed, step, 7723) with replacement",
                eval_selection="fixed category-stratified DEV closed-loop only after full training; no final",
                compute_proxy="6*params*processed_positions (not iso-FLOPs)",lr_schedule="linear warmup 30 or N//10 then cosine to 0.1 peak")
    start=0;times=[];losses=[];counts=empty_counts();digest="00"*32;sampled=[]
    if a.resume:
        if report_file.exists():raise FileExistsError("Completed result cannot be overwritten")
        s=load_checkpoint(cp,conf,rows)
        model.load_state_dict(s["model"]);opt.load_state_dict(s["optimizer"]);torch.set_rng_state(s["rng"])
        start=s["step"];times=s["times"];losses=s["losses"];counts=s["counts"];digest=s["sample_digest"];sampled=s["sampled_indices"]
    elif cp.exists() or report_file.exists():raise FileExistsError("Choose new run location or resume")
    end=a.steps if a.stop_after is None else a.stop_after
    if not start<=end<=a.steps:raise ValueError("Resume stop-after")
    for step in range(start,end):
        model.train();t=time.perf_counter();opt.zero_grad(set_to_none=True)
        for group in opt.param_groups:group["lr"]=lr_schedule(step,a.steps,a.lr)
        ids,tensors=sample_batch(rows,a.batch,a.context,a.seed,step)
        x,y,valid,completion,action=tensors;z=model(x)
        if tuple(z.shape)!=(a.batch,a.context,V):raise ValueError("Bad causal logits")
        loss=masked_loss(z,y,valid,completion,action,a.objective,a.action_weight)
        if not torch.isfinite(loss):raise FloatingPointError("Nonfinite loss")
        loss.backward();gn=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        if not torch.isfinite(gn):raise FloatingPointError("Nonfinite gradient")
        opt.step();times.append(time.perf_counter()-t);losses.append(float(loss.detach()))
        update_counts(counts,ids,rows,tensors,a.objective,a.action_weight)
        digest=record_digest(digest,step,ids,rows,tensors);sampled.extend(ids)
        if (step+1)%a.checkpoint_every==0 or step+1==end:
            atomic_checkpoint(cp,{"config":conf,"step":step+1,"model":model.state_dict(),"optimizer":opt.state_dict(),
                                  "rng":torch.get_rng_state(),"times":times,"losses":losses,"counts":counts,
                                  "sample_digest":digest,"sampled_indices":sampled})
            print(json.dumps({"step":step+1,"loss_recent":statistics.mean(losses[-min(20,len(losses)):]),"train_seconds":sum(times),"counts":counts,"sample_digest":digest}),flush=True)
    if end<a.steps:print(f"paused {end}/{a.steps}",flush=True);return None
    if len(times)!=a.steps:raise RuntimeError("Incomplete training")
    if digest!=EXPECTED_SEED602_DIGEST or counts!=dry["counts"] or len(set(sampled))!=dry["unique_records"]:
        raise ValueError("Matched seed602 dry sampler invariant failed")
    # Check source/train aggregate and expected dev declaration again before evaluation.
    if approval_payload(a.data,a.baseline_report,a.copy_report,a.scrambled_report)!=payload or sha256(a.approval)!=review_hash:
        raise ValueError("Post-training provenance drift")
    # DEV tasks are not opened during training sampler; evaluation only after complete run.
    t=time.perf_counter()
    dev=evaluate_dev(model,a.data,context=a.context,max_steps=a.max_steps,max_tokens=a.decode_limit,
                     case_count=a.decode_count,case_seed=a.case_seed,baseline_seed=a.baseline_seed,source=SOURCE)
    eval_seconds=time.perf_counter()-t
    if dev["baseline_same_cases"]!=prior["dev"]["baseline_same_cases"] or dev["selection"]!=prior["dev"]["selection"] or dev["limits"]!=prior["dev"]["limits"]:
        raise ValueError("Paired clean dev evaluation mismatch")
    if dev.get("source_hashes")!=dev_expected or approval_payload(a.data,a.baseline_report,a.copy_report,a.scrambled_report)!=payload or sha256(a.approval)!=review_hash:
        raise ValueError("Post-evaluation provenance drift")
    med=statistics.median(times[min(5,len(times)-1):])
    report={"schema":"repair_r4_pointer_replication_train_v1","config":conf,"counts":counts,"sample_digest":digest,
            "unique_train_records_sampled":len(set(sampled)),"total_train_records":len(rows),
            "train_seconds":sum(times),"eval_seconds":eval_seconds,"median_positions_s":a.batch*a.context/med,
            "peak_process_rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
            "params_positions_proxy":6*params*counts["processed_positions"],"losses":losses,"times":times,"dev":dev,
            "note":"Seed602 matched pointer copy/scrambled replication; identical clean inputs and budget within pair, only byte mapping mode differs. No recovery mixture/final or real coding claim. Local weights only."}
    atomic_json(report_file,report)
    print(json.dumps({"schema":report["schema"],"counts":counts,"train_seconds":report["train_seconds"],
                      "eval_seconds":eval_seconds,"sample_digest":digest,"dev":dev},allow_nan=False),flush=True)
    return report

def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",choices=(SOURCE,),required=True)
    p.add_argument("--name",choices=NAMES,required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--objective",choices=OBJECTIVES,default="completion_action")
    p.add_argument("--target",choices=TARGETS,type=int,default=250000)
    p.add_argument("--context",choices=CONTEXTS,type=int,default=256)
    p.add_argument("--steps",type=int,default=600);p.add_argument("--batch",type=int,default=4)
    p.add_argument("--lr",type=float,default=.003);p.add_argument("--action-weight",type=float,default=1.)
    p.add_argument("--threads",choices=(1,2),type=int,default=1)
    p.add_argument("--checkpoint-every",type=int,default=100)
    p.add_argument("--decode-count",type=int,default=24)
    p.add_argument("--case-seed",type=int,default=4617);p.add_argument("--baseline-seed",type=int,default=42017)
    p.add_argument("--max-steps",type=int,default=12);p.add_argument("--decode-limit",type=int,default=32)
    p.add_argument("--data",type=Path,default=ROOT/"env")
    p.add_argument("--out",type=Path,default=ROOT/"pointer"/"results")
    p.add_argument("--baseline-report",type=Path,required=True)
    p.add_argument("--copy-report",type=Path,required=True)
    p.add_argument("--scrambled-report",type=Path,required=True)
    p.add_argument("--approval",type=Path,required=True)
    p.add_argument("--resume",action="store_true");p.add_argument("--stop-after",type=int)
    return p
if __name__=="__main__":run(parser().parse_args())
