"""Matched-token CPU pilot. No model output is executed."""
from __future__ import annotations
import argparse, hashlib, json, math, os, platform, random, re, resource, statistics, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE/"arch"))
V = 260
BOS, EOS = 257, 258

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for buf in iter(lambda: f.read(1024*1024), b""): h.update(buf)
    return h.hexdigest()

def json_write(path,obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
    os.replace(tmp,path)

def checkpoint_write(path,payload):
    tmp=path.with_suffix(".tmp")
    torch.save(payload,tmp)
    os.replace(tmp,path)

def load_data(path):
    files={key:path/f"{key}.npy" for key in ("code_train","code_val","agent_train","agent_val")}
    arrays={key:np.load(f,mmap_mode="r",allow_pickle=False) for key,f in files.items()}
    for key,v in arrays.items():
        if v.ndim!=1 or v.size<=1 or v.min()<0 or v.max()>=V: raise ValueError(key)
    ep=path/"agent_eval.jsonl"
    hashes={str(f.name):sha256(f) for f in [*files.values(),ep]}
    rows=[json.loads(s) for s in ep.read_text().splitlines() if s.strip()]
    if not rows: raise ValueError("empty agent evaluation")
    return arrays,rows,hashes

def rng_for(seed,step,stream):
    return np.random.default_rng(np.random.SeedSequence([seed,step,stream]))

def batch(arr,batch_size,context,seed,step,stream):
    if arr.size <= context: raise ValueError("data sequence shorter than batch context")
    starts = rng_for(seed,step,stream).integers(0,arr.size-context, size=batch_size)
    window=np.stack([arr[i:i+context+1] for i in starts]).astype(np.int64)
    return torch.from_numpy(window[:,:-1]),torch.from_numpy(window[:,1:])

def loss(model,x,y):
    logits=model(x)
    if isinstance(logits,tuple): logits=logits[0]
    return F.cross_entropy(logits.reshape(-1,V),y.reshape(-1))

@torch.inference_mode()
def eval_lm(model,arrays,args):
    model.eval()
    result={}
    for i,key in enumerate(("code_val","agent_val")):
        vals=[]
        for j in range(args.val_batches):
            x,y=batch(arrays[key],args.batch,args.context,99173,j,i)
            vals.append(float(loss(model,x,y)))
        result[key+"_nll"]=statistics.mean(vals)
    model.train()
    return result

def prompt_ids(prompt,context):
    toks=[BOS]+list(prompt.encode("utf-8"))
    return toks[-context:], len(toks)>context

def validate_completion(out,choices):
    if not out or out[0] not in choices: return False
    if out in ("T:pytest\n","S:done\n"): return True
    return re.fullmatch(r"[RW]:[A-Za-z0-9_./-]+\n",out) is not None

@torch.inference_mode()
def eval_agent(model,rows,args):
    model.eval()
    choice_correct=top_correct=valid=exact=trunc=0
    details=[]; score_rows=[]; by_action_stats={}
    # Group prompts by exact token length so no padding semantics are assumed.
    # The teacher-forced scoring covers every held-out record.
    groups={}
    prompts=[]
    for idx,row in enumerate(rows):
        p,cut=prompt_ids(row["prompt"],args.context)
        trunc+=cut; prompts.append(p)
        groups.setdefault(len(p),[]).append(idx)
    predicted={}
    for indices in groups.values():
        for offset in range(0,len(indices),args.batch):
            ids=indices[offset:offset+args.batch]
            x=torch.tensor([prompts[i] for i in ids],dtype=torch.long)
            logits=model(x)
            if isinstance(logits,tuple): logits=logits[0]
            for i,z in zip(ids,logits[:,-1]):
                choices=rows[i].get("choices",["R","W","T","S"])
                assert all(len(c.encode("utf-8"))==1 for c in choices), choices
                predicted[i]=(max(choices,key=lambda c:float(z[ord(c)])),int(z.argmax()))
    # Decode a preregistered deterministic balanced subset (quarter per action).
    by_action={}
    for idx,row in enumerate(rows):
        by_action.setdefault(row["action"],[]).append(idx)
    decode_ids=set()
    each=args.decode_cases//len(by_action)
    for action,ids in sorted(by_action.items()):
        decode_ids.update(ids[:each])
    for idx in range(len(rows)):
        if len(decode_ids)>=min(args.decode_cases,len(rows)): break
        decode_ids.add(idx)
    for idx,row in enumerate(rows):
        completion=row.get("completion",row.get("answer"))
        action=row.get("action",completion[0])
        choices=row.get("choices",["R","W","T","S"])
        p=prompts[idx]
        constrained,greedy_first=predicted[idx]
        choice_correct+=(constrained==action)
        top_correct+=(greedy_first==ord(action))
        rec=by_action_stats.setdefault(action,dict(n=0,choice_correct=0,unrestricted_correct=0))
        rec['n']+=1; rec['choice_correct']+=constrained==action; rec['unrestricted_correct']+=greedy_first==ord(action)
        score_rows.append(dict(id=row.get('id',idx),expected_action=action,constrained_choice=constrained,unrestricted_first_byte=greedy_first))
        if idx in decode_ids:
            generated=[]; ended=False
            for _ in range(args.decode_limit):
                inp=torch.tensor([(p+generated)[-args.context:]],dtype=torch.long)
                logits=model(inp)
                if isinstance(logits,tuple): logits=logits[0]
                token=int(logits[0,-1].argmax())
                if token==EOS:
                    ended=True; break
                if token>=256: break
                generated.append(token)
                if token==10: break
            try: out=bytes(generated).decode("utf-8")
            except UnicodeDecodeError: out=""
            ok=validate_completion(out,choices)
            valid+=ok
            exact+=out==completion
            details.append({"id":idx,"expected_action":action,"choice":constrained,"first_greedy_token":greedy_first,"generated":out,"ended_eos":ended,"structured_valid":ok})
    model.train()
    decoded=len(decode_ids)
    return dict(n=len(rows),constrained_action_correct=choice_correct,unrestricted_first_byte_correct=top_correct,decoded=decoded,structured_valid=valid,completion_exact=exact,prompt_truncated=trunc,by_action=by_action_stats,score_rows=score_rows,details=details)

def lr_schedule(step,steps,lr):
    warm=min(10,max(1,steps//10))
    if step<warm: return lr*(step+1)/warm
    p=(step-warm)/max(1,steps-warm)
    return lr*(.1+.9*.5*(1+math.cos(math.pi*p)))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--name",required=True)
    ap.add_argument("--seed",type=int,required=True)
    ap.add_argument("--target",type=int,default=250000)
    ap.add_argument("--steps",type=int,default=100)
    ap.add_argument("--context",type=int,default=128)
    ap.add_argument("--batch",type=int,default=8)
    ap.add_argument("--lr",type=float,default=3e-3)
    ap.add_argument("--threads",type=int,default=2,choices=(1,2))
    ap.add_argument("--val-batches",type=int,default=12)
    ap.add_argument("--eval-every",type=int,default=25)
    ap.add_argument("--decode-cases",type=int,default=24)
    ap.add_argument("--decode-limit",type=int,default=32)
    ap.add_argument("--data",type=Path,default=BASE/"data")
    ap.add_argument("--out",type=Path,default=BASE/"bench"/"results")
    ap.add_argument("--resume",action="store_true")
    ap.add_argument("--stop-after",type=int,help="Stop after this many steps and checkpoint, preserving full scheduled training configuration.")
    args=ap.parse_args()
    if min(args.steps,args.context,args.batch,args.val_batches,args.eval_every,args.decode_cases,args.decode_limit)<1: ap.error("positive sizes only")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    arrays,rows,hashes=load_data(args.data)
    from models import build_model
    model=build_model(args.name,V,target_params=args.target,max_seq_len=args.context)
    params=sum(p.numel() for p in model.parameters() if p.requires_grad)
    if abs(params/args.target-1)>.05: raise ValueError(f"parameter budget failed: {params} against {args.target}")
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,betas=(.9,.95),weight_decay=.01)
    run_dir=args.out/f"{args.name}-{args.target}-s{args.seed}"; run_dir.mkdir(parents=True,exist_ok=True)
    cp=run_dir/"checkpoint.pt"
    config={k:(str(v) if isinstance(v,Path) else v) for k,v in vars(args).items() if k not in ("resume","out","stop_after")}
    config.update(data_hashes=hashes,model_code_sha256=sha256(BASE/"arch"/"models.py"),harness_sha256=sha256(Path(__file__)),upstream_code_hashes={p.name:sha256(p) for p in sorted((BASE/"arch"/"upstream").glob("*.py"))},params=params,torch=torch.__version__,python=platform.python_version(),platform=platform.platform(),model_config=str(getattr(model,"config",None)),flops_proxy_definition="6*trainable_params*sequence_positions; excludes attention, scans, router overhead, optimizer")
    trace=[]; step_times=[]; train_losses=[]; start=0
    if args.resume:
        # Only our benchmark-generated local checkpoint is loaded.
        last=torch.load(cp,map_location="cpu",weights_only=False)
        if last["config"] != config: raise ValueError("resume configuration mismatch")
        model.load_state_dict(last["model"]); opt.load_state_dict(last["opt"]); torch.set_rng_state(last["rng"])
        trace=last["trace"]; step_times=last["times"]; train_losses=last["losses"]; start=last["step"]
    elif cp.exists():
        raise FileExistsError(f"existing checkpoint: {cp}; choose --resume or fresh output")
    else:
        trace.append(dict(step=0,tokens=0,train_time_s=0.,**eval_lm(model,arrays,args)))
    end=args.steps if args.stop_after is None else args.stop_after
    if not start<=end<=args.steps: raise ValueError("stop-after outside current run")
    for step in range(start,end):
        model.train()
        source="agent_train" if step%4==3 else "code_train"
        t=time.perf_counter()
        x,y=batch(arrays[source],args.batch,args.context,args.seed,step,1 if source=="agent_train" else 0)
        opt.zero_grad(set_to_none=True)
        for group in opt.param_groups: group["lr"]=lr_schedule(step,args.steps,args.lr)
        l=loss(model,x,y)
        if not torch.isfinite(l): raise FloatingPointError(f"nonfinite loss at {step}")
        l.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        if not torch.isfinite(norm): raise FloatingPointError(f"nonfinite grad at {step}")
        opt.step()
        step_times.append(time.perf_counter()-t)
        train_losses.append(float(l.detach()))
        if ((step+1)%args.eval_every==0) or (step+1==end):
            if ((step+1)%args.eval_every==0) or (step+1==args.steps):
                trace.append(dict(step=step+1,tokens=(step+1)*args.batch*args.context,train_time_s=sum(step_times),**eval_lm(model,arrays,args)))
            checkpoint_write(cp,dict(config=config,model=model.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state(),trace=trace,times=step_times,losses=train_losses,step=step+1))
            print(json.dumps(trace[-1]),flush=True)
    if end<args.steps:
        print(f"Paused at step {end}/{args.steps}; use --resume",flush=True)
        return
    scores=eval_agent(model,rows,args)
    warm=min(5,len(step_times)-1)
    steady=step_times[warm:]
    med=statistics.median(steady)
    rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    report=dict(config=config,trace=trace,step_times_s=step_times,train_losses=train_losses,agent_eval=scores,steady_median_step_s=med,steady_median_tokens_s=args.batch*args.context/med,train_total_s=sum(step_times),peak_process_rss_mib=rss_mib,training_positions=args.steps*args.batch*args.context,agent_positions=(args.steps//4)*args.batch*args.context,flops_proxy=6*params*args.steps*args.batch*args.context,limitations="Byte LM and synthetic held-out action schema only; not an SWE benchmark; throughput CPU process-local with possible shared-host contention; RSS includes Python/PyTorch, validation and generation.")
    json_write(run_dir/"report.json",report)
    print(json.dumps({k:v for k,v in report.items() if k not in ("trace","step_times_s","train_losses","agent_eval")},indent=2))
if __name__=="__main__":main()
