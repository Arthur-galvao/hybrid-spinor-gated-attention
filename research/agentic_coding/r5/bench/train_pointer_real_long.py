"""R5 longer-budget matched real trajectory proxy from fresh initialization.
Observational next-byte/next-action only: no final reader, no free generation,
no command execution, no actual code repairs. Fixed R2 recipe, no tuning.
"""
from __future__ import annotations
import argparse, hashlib, json, platform, random, resource, statistics, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parents[1]
def sibling(name):
    p=ROOT.with_name(name)
    return p if p.is_dir() else ROOT.with_name("spinor-"+name)
R1,R2=sibling("r1"),sibling("r2")
sys.path.insert(0,str(ROOT/"arch"))
from pointer_copy import build_pointer
sys.path.insert(0,str(R2/"bench"))
# Exact previously independently reviewed data loader, sampler and training helpers.
from train_r2 import (build_model as build_vanilla, load_records, batch_rows, lm_loss, eval_code, agent_batch,
                      agent_loss, batch, lr_schedule, sha256, checkpoint_write,json_write)
from train_pointer_real import check_review as verify_short_review,source_hashes as short_source_hashes
V=260
NAMES=("transformer","transformer_pointer_copy","transformer_pointer_scrambled")
LONG_COUNTS={"total_positions":1228800,"code_supervised":921600,"agent_valid":280799,
                 "agent_completion":58070,"agent_actions":1200}
PIN_SHORT_REVIEW="7b6486edcbe579c3004aa661057e6b1277a249df02ab428ec6bfc9a030e8a7b1"
PIN_DIGESTS={300:"02141c39eabe5ce8b5cdd1b2b3c6d093a9383f44cfdcd947f331efed6729ecf7",
             600:"23cde026bd113f15269a19d40994b06dbca5d4c388a1c90e463963fb84b55d1a",
             900:"7c940432ffecef0b4cef2edc189f5ae4750c5e0fa21c4116890f7f7fbb593146",
             1200:"3efe40922bcaf1d6b3177472d1ba246270533dbfd1490cf163abf1f5695e919d"}
PIN_DATA={
 "train_256.jsonl":"afb39835d3b2780aadbac0a3299843ff007e3bdf5f731206faee08792842ebe3",
 "train_256.npy":"de4ce8353aac51b3cb3428094c18134ea1787bee1a7de6d3eff3c95fbf35cd67",
 "dev_256.jsonl":"e265c01f1c583de7668ad4c145d7697f858e1697605c4bcf7e35571b7d4e9586",
 "dev_256.npy":"eb120f41be0c6e8bcf87584514931643f3f0587e6b0727475068f0af553633e7",
 "code_train":"1cd06ebf2da6b7d8c9551fcac0c5f4d7d54b7341d60db13ae07bfef427ebac8e",
 "code_val":"cc38e2ddf22e05d823b0a3c44b6236e1a911df7c6f8f03419dff2827c9bc39b3"}
PIN_MARKER="6b6a1717aab26ef5c73b184385d853ddcd346a04f793e6444aa223a7012ca121"
PIN_SOURCE={
 "r2/train_r2.py":"2a7e1f45cf711035858f3b8026f327af6eb5f1279cc57b38d73b70c55c3a92b6",
 "r2/arch/models.py":"84c2d32e0614b5a3fe64223e8fbe9718d78103d673692d7b8332bc306c494891",
 "r2/arch/models_r2.py":"1dc2f0cb336f4176c0b245d01c9615c8124776e04a4313d734db3b67d2d5db0d",
 "r1/train.py":"d2253585cac403e7d424be00d81ae1d4f54da46624a17eb94cafae5e7b97c2f3",
 "r1/r2_records.py":"b91f43f6f3089dad69371f210c1f0b144626f5f74fef4b5f2417ad8cb1e206f8",
 "r1/prepare_agent.py":"9426eba0372cddef2bcff21cd5887debf662878ddc1fa62a02be78407be844c5",
 "r5/arch/pointer_copy.py":"f474fdc05cc3f778dbbba16603244c58f506c0aaced7b8dd3a4555054bad6f78",
 "r5/train_pointer_real.py":"81161125cefc8a6c5ddcd76646d58699440dbe43b9da8bb2dc84fe4ec866e18e",
 "r5/test_train_pointer_real.py":"127c49f66e202c7cbce5d35579cbe2c550f3253aacd4cb268f0986b69a887d7b"}
PIN_SOURCE["r1/arch/models.py"]=PIN_SOURCE["r2/arch/models.py"]
for family in ("r1","r2"):
 for file,h in (("hybrid_attention_benchmark.py","1806fc6b5e37dfd32d75ccf1a8031aafe68a70d0acc712e485f4496262fdf23c"),
                ("nns.py","0c6bf41c521c9d5c0bcf284c7f5ac017c2ee50251381e455aa2beec4aafc6567"),
                ("nns_v3.py","9a5c07f436c6c8675a6c223e76f2aa0bfbf037d4f852c3c437f2609ad4fe6ee1")):
  PIN_SOURCE[f"{family}/arch/upstream/{file}"]=h

def source_hashes():
    paths={"r5/arch/pointer_copy.py":ROOT/"arch"/"pointer_copy.py",
           "r5/train_pointer_real.py":ROOT/"bench"/"train_pointer_real.py",
           "r5/test_train_pointer_real.py":ROOT/"bench"/"test_train_pointer_real.py",
           "r5/train_pointer_real_long.py":Path(__file__),
           "r5/test_train_pointer_real_long.py":ROOT/"bench"/"test_train_pointer_real_long.py",
           "r2/train_r2.py":R2/"bench"/"train_r2.py","r1/train.py":R1/"bench"/"train.py",
           "r1/r2_records.py":R1/"bench"/"r2_records.py","r1/prepare_agent.py":R1/"data"/"prepare_agent.py",
           "r2/arch/models_r2.py":R2/"arch"/"models_r2.py"}
    for family,root in (("r1",R1),("r2",R2)):
        paths[f"{family}/arch/models.py"]=root/"arch"/"models.py"
        for file in ("hybrid_attention_benchmark.py","nns.py","nns_v3.py"):
            paths[f"{family}/arch/upstream/{file}"]=root/"arch"/"upstream"/file
    return {k:sha256(v) for k,v in paths.items()}

def check_review(approval_path,source,original_marker,short_marker):
    if original_marker!=PIN_MARKER or short_marker!=PIN_SHORT_REVIEW or any(source.get(k)!=v for k,v in PIN_SOURCE.items()):
        raise ValueError("frozen baseline/pointer source drift")
    approval=json.loads(approval_path.read_text())
    if approval.get("approved") is not True or approval.get("scope")!="R5 real 1200 matched teacher-forced transfer only":
        raise ValueError("independent R5 real reviewer approval required")
    if approval.get("source_hashes")!=source or approval.get("data_hashes")!=PIN_DATA or approval.get("original_review_sha256")!=PIN_MARKER or approval.get("short_transfer_review_sha256")!=PIN_SHORT_REVIEW:
        raise ValueError("R5 real review marker mismatch")

def model_for(name):
    if name not in NAMES: raise ValueError("unknown model")
    if name=="transformer":
        m=build_vanilla("transformer",V,target_params=250000,max_seq_len=256)
        expected=249681
    else:
        mode="copy" if name=="transformer_pointer_copy" else "scrambled"
        m=build_pointer("transformer",target=250000,context=256,rank=8,mode=mode)
        expected=249122
    if sum(p.numel() for p in m.parameters() if p.requires_grad)!=expected:
        raise ValueError("mismatched pointer budget")
    return m

def digest_batch(prior,step,stream,*tensors):
    h=hashlib.sha256();h.update(bytes.fromhex(prior));h.update(f"{step}:{stream}".encode())
    for t in tensors:
        a=t.detach().cpu().contiguous().numpy()
        h.update(str(a.shape).encode());h.update(a.dtype.str.encode());h.update(a.tobytes())
    return h.hexdigest()


def expected_stream(train,code,requested_steps):
    """Reconstruct exact deterministic sampler metadata without model or training."""
    wanted=set(requested_steps)
    if not wanted or min(wanted)<0 or max(wanted)>1200:
        raise ValueError("invalid expected stream checkpoints")
    counts={k:0 for k in LONG_COUNTS};digest="00"*32;unique=set()
    result={}
    if 0 in wanted:result[0]=(counts.copy(),digest,0)
    for step in range(max(wanted)):
        if step%4==3:
            vals=agent_batch(train,4,256,301,step)
            _,_,v,c,a=vals
            counts["agent_valid"]+=int(v.sum());counts["agent_completion"]+=int(c.sum());counts["agent_actions"]+=int(a.sum())
            unique.update(np.random.default_rng(np.random.SeedSequence([301,step,7723])).integers(0,len(train),size=4).tolist())
            digest=digest_batch(digest,step,"real",*vals)
        else:
            vals=batch(code,4,256,301,step,0)
            counts["code_supervised"]+=1024
            digest=digest_batch(digest,step,"code",*vals)
        counts["total_positions"]+=1024
        if step+1 in wanted:result[step+1]=(counts.copy(),digest,len(unique))
    return result

def verify_expected(counts,digest,expected):
    if counts!=expected[0] or digest!=expected[1]:
        raise ValueError("deterministic sampler count/digest mismatch")

def argument_mask(rows,y,completion):
    """Diagnostic only: bytes after first action:tool: prefix, before terminal newline/EOS.
    Some clipped/non-shell records have no second colon; skip them, report coverage.
    Includes full clipped argument text as bytes, not parsed shell semantics.
    """
    mask=torch.zeros_like(completion); covered=0
    for j,r in enumerate(rows):
        b=r["completion"].encode("utf8")
        pieces=b.split(b":",2)
        if len(pieces)!=3 or len(pieces[0])!=1 or not pieces[1] or not pieces[2]:
            continue
        start=len(r["prompt"].encode("utf8"))+len(pieces[0])+len(pieces[1])+2
        n=len(pieces[2].removesuffix(b"\n"))
        if n<1:continue
        stop=start+n
        if stop>y.shape[1] or not bool(completion[j,start:stop].all()):
            raise ValueError("argument span not within completion")
        if y[j,start:stop].tolist()!=list(pieces[2][:n]):
            raise ValueError("argument span mismatch")
        mask[j,start:stop]=True; covered+=1
    return mask,covered

@torch.inference_mode()
def eval_real(model,rows,args):
    model.eval()
    totals=dict(valid=0,completion=0,action=0,all_nll=0.,completion_nll=0.,action_nll=0.,
                argument_tokens=0,argument_records=0,argument_nll_sum=0.,argument_top1=0)
    choices={}
    for offset in range(0,len(rows),args.batch):
        subset=rows[offset:offset+args.batch]
        x,y,valid,completion,action=batch_rows(subset,args.context)
        logits=model(x)
        ce=F.cross_entropy(logits.reshape(-1,V),y.reshape(-1),reduction="none").reshape_as(y)
        for mask,k in ((valid,"all"),(completion,"completion"),(action,"action")):
            totals[k+"_nll"]+=float(ce[mask].double().sum())
        totals["valid"]+=int(valid.sum());totals["completion"]+=int(completion.sum());totals["action"]+=int(action.sum())
        arg,n=argument_mask(subset,y,completion)
        totals["argument_tokens"]+=int(arg.sum());totals["argument_records"]+=n
        totals["argument_nll_sum"]+=float(ce[arg].double().sum())
        totals["argument_top1"]+=int((logits.argmax(-1)[arg]==y[arg]).sum())
        for row,z in zip(subset,logits[action]):
            c=max(row["choices"],key=lambda k:float(z[ord(k)]))
            u=int(z.argmax())==ord(row["action"])
            rec=choices.setdefault(row["action"],dict(n=0,choice_correct=0,unrestricted_correct=0))
            rec["n"]+=1;rec["choice_correct"]+=c==row["action"];rec["unrestricted_correct"]+=u
    n=len(rows);t=totals
    minority=[v for k,v in choices.items() if k!="R"]; mn=sum(v["n"] for v in minority)
    return dict(n=n,all_nll=t["all_nll"]/t["valid"],completion_nll=t["completion_nll"]/t["completion"],
                action_nll=t["action_nll"]/t["action"],
                choice_accuracy=sum(v["choice_correct"] for v in choices.values())/n,
                unrestricted_accuracy=sum(v["unrestricted_correct"] for v in choices.values())/n,
                macro_choice_accuracy=statistics.mean(v["choice_correct"]/v["n"] for v in choices.values()),
                macro_unrestricted_accuracy=statistics.mean(v["unrestricted_correct"]/v["n"] for v in choices.values()),
                minority_n=mn,minority_choice_correct=sum(v["choice_correct"] for v in minority),
                minority_unrestricted_correct=sum(v["unrestricted_correct"] for v in minority),
                by_action=choices,argument_tokens=t["argument_tokens"],argument_records=t["argument_records"],
                argument_nll=t["argument_nll_sum"]/t["argument_tokens"] if t["argument_tokens"] else None,
                argument_top1_correct=t["argument_top1"])

def load_pinned(args):
    sources=source_hashes()
    original=sha256(args.data/"trajectory_review_approval.json")
    short_path=ROOT/"bench"/"pointer_real_review_approval.json"
    short=sha256(short_path)
    verify_short_review(short_path,short_source_hashes(),original)
    check_review(args.approval,sources,original,short)
    train,dev,hashes=load_records(args.data,"real",256)
    arrays={k:np.load(args.code_data/f"{k}.npy",mmap_mode="r",allow_pickle=False) for k in ("code_train","code_val")}
    hashes.update({k:sha256(args.code_data/f"{k}.npy") for k in arrays})
    if hashes!=PIN_DATA or len(train)!=3348 or len(dev)!=837:raise ValueError("fixed R2 train/dev pin mismatch")
    return train,dev,arrays,sources,original,short

def validate(args):
    if (args.seed,args.context,args.batch,args.steps,args.threads,args.lr,args.eval_every,args.val_batches,args.action_weight)!=(301,256,4,1200,1,.003,300,12,1.):
        raise ValueError("fixed seed301 R2 matched protocol required")
    if args.stop_after is not None and not 1<=args.stop_after<=args.steps:
        raise ValueError("invalid stop-after")

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--name",required=True,choices=NAMES)
    for key,value in (("seed",301),("context",256),("batch",4),("steps",1200),("threads",1),("eval-every",300),("val-batches",12)):
        ap.add_argument("--"+key,type=int,default=value)
    ap.add_argument("--lr",type=float,default=.003);ap.add_argument("--action-weight",type=float,default=1.)
    ap.add_argument("--data",type=Path,default=R2/"data");ap.add_argument("--code-data",type=Path,default=R1/"data")
    ap.add_argument("--approval",type=Path,default=ROOT/"bench"/"pointer_real_long_review_approval.json")
    ap.add_argument("--out",type=Path,default=ROOT/"bench"/"results-pointer-real-1200-s301")
    ap.add_argument("--resume",action="store_true");ap.add_argument("--stop-after",type=int)
    args=ap.parse_args();validate(args)
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    train,dev,arrays,sources,original,short=load_pinned(args)
    model=model_for(args.name);params=sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,betas=(.9,.95),weight_decay=.01)
    run_dir=args.out/f"real-completion_action-{args.name}-250000-1200-s301";run_dir.mkdir(parents=True,exist_ok=True)
    cp=run_dir/"checkpoint.pt"
    conf={k:v for k,v in vars(args).items() if k not in ("resume","out","stop_after","data","code_data","approval")}
    conf.update(source="real",objective="completion_action",target=250000,schedule="code3_real1",
                data_hashes=PIN_DATA,source_hashes=sources,original_review_sha256=original,
                short_transfer_review_sha256=short,pointer_review_sha256=sha256(args.approval),params=params,model_config=model.config,
                torch=str(torch.__version__),python=platform.python_version())
    trace=[];times=[];losses=[];start=0;digest="00"*32;counts=dict(total_positions=0,code_supervised=0,agent_valid=0,agent_completion=0,agent_actions=0)
    if args.resume:
        last=torch.load(cp,map_location="cpu",weights_only=True)
        if last["config"]!=conf:raise ValueError("checkpoint provenance mismatch")
        model.load_state_dict(last["model"]);opt.load_state_dict(last["optimizer"]);torch.set_rng_state(last["rng"])
        trace=last["trace"];times=last["times"];losses=last["losses"];start=last["step"];counts=last["counts"];digest=last["sample_digest"]
        if len(times)!=start or len(losses)!=start or counts["total_positions"]!=start*args.batch*args.context or len(bytes.fromhex(digest))!=32:
            raise ValueError("checkpoint position/digest mismatch")
    elif cp.exists():raise FileExistsError(cp)
    else:trace.append(dict(step=0,train_seconds=0.,code_nll=eval_code(model,arrays["code_val"],args)))
    end=args.steps if args.stop_after is None else args.stop_after
    if not start<=end<=args.steps:raise ValueError("invalid stop-after")
    expected=expected_stream(train,arrays["code_train"],{0,start,end,*PIN_DIGESTS})
    for point,pinned in PIN_DIGESTS.items():
        if expected[point][1]!=pinned:raise ValueError("long deterministic stream pin mismatch")
    if expected[1200]!=(LONG_COUNTS,PIN_DIGESTS[1200],1014):
        raise ValueError("long final counts/unique sample pin mismatch")
    verify_expected(counts,digest,expected[start])
    if [r["step"] for r in trace]!=[0,*range(300,start+1,300)]:
        raise ValueError("checkpoint trace coverage mismatch")
    for r in trace[1:]:
        verify_expected(r["counts"],r["sample_digest"],expected[r["step"]])
    for step in range(start,end):
        model.train();t=time.perf_counter();opt.zero_grad(set_to_none=True)
        for group in opt.param_groups:group["lr"]=lr_schedule(step,args.steps,args.lr)
        if step%4==3:
            x,y,valid,completion,action=agent_batch(train,args.batch,args.context,args.seed,step)
            digest=digest_batch(digest,step,"real",x,y,valid,completion,action)
            l=agent_loss(model(x),y,valid,completion,action,"completion_action",args.action_weight)
            counts["agent_valid"]+=int(valid.sum());counts["agent_completion"]+=int(completion.sum());counts["agent_actions"]+=int(action.sum())
        else:
            x,y=batch(arrays["code_train"],args.batch,args.context,args.seed,step,0)
            digest=digest_batch(digest,step,"code",x,y)
            l=lm_loss(model,x,y);counts["code_supervised"]+=args.batch*args.context
        if not torch.isfinite(l):raise FloatingPointError("nonfinite loss")
        l.backward();gn=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        if not torch.isfinite(gn):raise FloatingPointError("nonfinite gradient")
        opt.step();times.append(time.perf_counter()-t);losses.append(float(l.detach()));counts["total_positions"]+=args.batch*args.context
        if (step+1)%args.eval_every==0 or step+1==end:
            verify_expected(counts,digest,expected[step+1])
            if (step+1)%args.eval_every==0 or step+1==args.steps:
                trace.append(dict(step=step+1,train_seconds=sum(times),counts=counts.copy(),sample_digest=digest,
                                  code_nll=eval_code(model,arrays["code_val"],args),dev=eval_real(model,dev,args)))
                print(json.dumps(trace[-1],allow_nan=False),flush=True)
            checkpoint_write(cp,dict(config=conf,step=step+1,model=model.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),trace=trace,times=times,losses=losses,counts=counts,sample_digest=digest))
    if end<args.steps:return
    if counts!=LONG_COUNTS or digest!=PIN_DIGESTS[1200]:raise ValueError("long matched sample/count budget failed")
    # Recheck every source/data/approval pin after the actual run before an accepted report.
    _,_,_,post_sources,post_original,post_short=load_pinned(args)
    if (post_sources,post_original,post_short,sha256(args.approval))!=(sources,original,short,conf["pointer_review_sha256"]):
        raise ValueError("post-run source/data/approval drift")
    med=statistics.median(times[min(5,len(times)-1):])
    report=dict(config=conf,trace=trace,times=times,losses=losses,counts=counts,sample_digest=digest,source_data_rechecked=True,train_seconds=sum(times),
                median_positions_s=args.batch*args.context/med,peak_process_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                supervised_positions=counts["code_supervised"]+counts["agent_completion"],aux_action_positions=counts["agent_actions"],unique_train_records=1014,
                note="Observed teacher-forced clipped real command byte/action proxy only; no generation, no command execution, no repair correctness, no official SWE eval. Timing descriptive, shared CPU.")
    json_write(run_dir/"report.json",report)
if __name__=="__main__":main()
