"""Portable R6 positive-kernel copy pilot derived from frozen R5.
Run beside r1/r3/r5/r6 (or spinor-r1/spinor-r3/spinor-r5/spinor-r6).
Known linear-attention-style kernel, not exact softmax or novelty.
No final reader, no command execution, no throughput inference.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import platform
import random
import resource
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
R1 = ROOT.with_name("r1") if ROOT.with_name("r1").is_dir() else ROOT.with_name("spinor-r1")
R3 = ROOT.with_name("r3") if ROOT.with_name("r3").is_dir() else ROOT.with_name("spinor-r3")
R5 = ROOT.with_name("r5") if ROOT.with_name("r5").is_dir() else ROOT.with_name("spinor-r5")
sys.path.insert(0, str(ROOT/"arch"))
from linear_copy import build_linear_pointer
sys.path.insert(0, str(R3/"bench"))
from workflow_eval import SOURCE, V, CONTEXTS, load_train_dev, evaluate_dev

def build_model(name,vocab,target_params,max_seq_len):
    if vocab!=260:raise ValueError("pointer byte vocabulary required")
    if name!="transformer_kernel_pointer_copy":raise ValueError("invalid kernel pointer model")
    return build_linear_pointer("transformer",target=target_params,context=max_seq_len,rank=8,mode="copy",chunk=32)


# Same deterministic utilities/masked objective as R1/R2; do not call R1's
# record eval, raw generation logger, or R2's actual data loader.
sys.path.insert(0, str(R1/"bench"))
from train import batch, checkpoint_write, json_write, lr_schedule, sha256
from r2_records import agent_batch, agent_loss

SCHEDULES = ("workflow_only", "code1_workflow1", "code3_workflow1")
TARGETS = (250000, 500000, 1000000)
OBJECTIVES = ("completion_action", "record_lm")
MODEL_NAMES = ("transformer_kernel_pointer_copy",)
PINNED_R3_SOURCES = {'r1/prepare_agent.py': '9426eba0372cddef2bcff21cd5887debf662878ddc1fa62a02be78407be844c5',
 'r1/r2_records.py': 'b91f43f6f3089dad69371f210c1f0b144626f5f74fef4b5f2417ad8cb1e206f8',
 'r1/train.py': 'd2253585cac403e7d424be00d81ae1d4f54da46624a17eb94cafae5e7b97c2f3',
 'r3/arch/models.py': '84c2d32e0614b5a3fe64223e8fbe9718d78103d673692d7b8332bc306c494891',
 'r3/arch/models_r2.py': '1dc2f0cb336f4176c0b245d01c9615c8124776e04a4313d734db3b67d2d5db0d',
 'r3/arch/models_r3.py': '50e5f3244277ced7734fb599afb77f429d3f1d2f4ebe1751296f33ee17d4b4c0',
 'r3/arch/upstream/hybrid_attention_benchmark.py': '1806fc6b5e37dfd32d75ccf1a8031aafe68a70d0acc712e485f4496262fdf23c',
 'r3/arch/upstream/nns.py': '0c6bf41c521c9d5c0bcf284c7f5ac017c2ee50251381e455aa2beec4aafc6567',
 'r3/arch/upstream/nns_v3.py': '9a5c07f436c6c8675a6c223e76f2aa0bfbf037d4f852c3c437f2609ad4fe6ee1',
 'r3/train_workflow.py': '2f3e7b94ac0a1a2848742eccc5028fb16eb5e743c6650f22253e49a7d9d6c968',
 'r3/workflow_eval.py': '0d20f697d39405b5d013ecb11fafad9bc3e8425d0cd6dfd6222014f2e10bc221'}
PINNED_DATA = {'dev_128.jsonl': '93ac468e2d4efaef26a1f7212d6b4bdb5065bd1d211776e3b71ca29b196ff60d',
 'dev_128.npy': '259f7a8d062c20941001a24066233a19f034d832d09095427fd354fd7709a860',
 'train_128.jsonl': 'd27619ac47990643cdeba1594e4810c7514edcd62b8dadc1f0592002b6d53265',
 'train_128.npy': '4293cab2ca006951cd558e66a581306176e9ecb8b9deed99cac4ecbd2d10cdc0',
 'workflow_stats.json': '71ea4eabce1bbc232d36e8c8c2d99531089ef243f7736fa1c26451efd5855431'}
PINNED_CODE = {'code_train.npy': '1cd06ebf2da6b7d8c9551fcac0c5f4d7d54b7341d60db13ae07bfef427ebac8e',
 'code_val.npy': 'cc38e2ddf22e05d823b0a3c44b6236e1a911df7c6f8f03419dff2827c9bc39b3'}
PINNED_POINTER = "f474fdc05cc3f778dbbba16603244c58f506c0aaced7b8dd3a4555054bad6f78"
PINNED_R5_TRAINER = "12d72aa0f66c652e6b1efc9350aa596a8a8faeb039877e0ebce8a0d30f039472"
PINNED_LINEAR = "2758eef3f0f586195cd08eff552c51a98739b5a1476d9758dd3374b3bd7506b7"
PINNED_INPUT_DIGEST = "2de7a6b982a5c24189d177c8fc4d3790a517342f2e6ea0a9d1911bafd561386b"

def confirm_pins(data_hashes,code_hashes,sources):
    if sources.get("r6/arch/linear_copy.py")!=PINNED_LINEAR:
        raise ValueError("frozen kernel source mismatch")
    if sources.get("r5/train_pointer_workflow.py")!=PINNED_R5_TRAINER:
        raise ValueError("frozen R5 trainer mismatch")
    if sources.get("r5/arch/pointer_copy.py")!=PINNED_POINTER:
        raise ValueError("frozen pointer source mismatch")
    if data_hashes != PINNED_DATA or code_hashes != PINNED_CODE:
        raise ValueError("R3 baseline train/dev data pin mismatch")
    if any(sources.get(k)!=v for k,v in PINNED_R3_SOURCES.items()):
        raise ValueError("frozen baseline source mismatch")
    if sources.get("r1/arch/models.py")!=PINNED_R3_SOURCES["r3/arch/models.py"]:
        raise ValueError("R1 actual pointer base differs from pinned R3")
    for k,v in PINNED_R3_SOURCES.items():
        if k.startswith("r3/arch/upstream/") and sources.get(k.replace("r3/","r1/",1))!=v:
            raise ValueError("R1 actual pointer upstream differs from pinned R3")


def select_stream(schedule,step):
    if schedule not in SCHEDULES or step<0: raise ValueError("invalid schedule or step")
    period=2 if schedule=="code1_workflow1" else 4
    return "workflow" if schedule=="workflow_only" or step%period==period-1 else "code"

def load_code_train_dev(path,context):
    """Only these explicitly authorized train/dev code arrays; no glob/load of final."""
    out={}; hashes={}
    for stem in ("code_train","code_val"):
        f=Path(path)/(stem+".npy")
        a=np.load(f,mmap_mode="r",allow_pickle=False)
        if a.ndim!=1 or a.size<=context or a.dtype.kind not in "ui" or a.min()<0 or a.max()>=V:
            raise ValueError("invalid code array: "+stem)
        out[stem]=a;hashes[stem+".npy"]=sha256(f)
    return out,hashes

def counts_zero():
    return dict(steps=0,code_steps=0,workflow_steps=0,total_positions=0,
                code_supervised=0,workflow_valid=0,workflow_completion=0,
                workflow_actions=0,workflow_padding=0,supervised_positions=0,
                aux_action_positions=0)

def update_counts(counts,stream,x,valid=None,completion=None,action=None,objective="completion_action",action_weight=1.):
    """Count actual unique supervised positions and additional action-loss terms."""
    if stream not in ("code","workflow"):raise ValueError("invalid stream")
    n=x.numel()
    counts["steps"]+=1;counts[stream+"_steps"]+=1;counts["total_positions"]+=n
    if stream=="code":
        if any(m is not None for m in (valid,completion,action)):raise ValueError("unexpected code masks")
        counts["code_supervised"]+=n;counts["supervised_positions"]+=n
        return
    if stream!="workflow" or objective not in OBJECTIVES:raise ValueError("invalid stream/objective")
    if any(m is None or m.shape!=x.shape or m.dtype!=torch.bool for m in (valid,completion,action)):
        raise ValueError("bad workflow masks")
    if torch.any(completion&~valid) or torch.any(action&~completion) or not torch.all(action.sum(1)==1):
        raise ValueError("bad mask nesting/action count")
    nv,nc,na=(int(m.sum()) for m in (valid,completion,action))
    counts["workflow_valid"]+=nv;counts["workflow_completion"]+=nc
    counts["workflow_actions"]+=na;counts["workflow_padding"]+=n-nv
    counts["supervised_positions"]+=nv if objective=="record_lm" else nc
    counts["aux_action_positions"]+=na if objective=="completion_action" and action_weight>0 else 0

def digest_batch(previous,step,stream,*tensors):
    """Non-reversible hash chain of sampled tensors, demonstrating paired inputs.
    No identifiers, prompts, completion text, or per-record outputs logged.
    """
    h=hashlib.sha256();h.update(bytes.fromhex(previous));h.update(f"{step}:{stream}".encode())
    for t in tensors:
        a=t.detach().cpu().contiguous().numpy()
        h.update(str(a.shape).encode());h.update(a.dtype.str.encode());h.update(a.tobytes())
    return h.hexdigest()

@torch.inference_mode()
def evaluate_code(model,array,args):
    prior=model.training; model.eval()
    try:
        vals=[]
        for j in range(args.val_batches):
            x,y=batch(array,args.batch,args.context,99173,j,0)
            vals.append(float(F.cross_entropy(model(x).reshape(-1,V),y.reshape(-1))))
        return statistics.mean(vals)
    finally:
        model.train(prior)

def validate_args(a):
    if a.source!=SOURCE or a.target not in TARGETS or a.context not in CONTEXTS:raise ValueError("invalid source/target/context")
    if a.schedule not in SCHEDULES or a.objective not in OBJECTIVES or a.name not in MODEL_NAMES:raise ValueError("invalid schedule/objective/model")
    if a.seed!=401 or min(a.steps,a.batch,a.eval_every,a.val_batches)<1 or a.decode_count<0:raise ValueError("invalid budget")
    if (a.target,a.context,a.steps,a.batch,a.schedule,a.objective,a.action_weight,a.lr,a.threads,a.eval_every,a.val_batches,a.decode_count,a.decode_seed)!=(250000,128,600,8,"code1_workflow1","completion_action",1.,.003,1,100,12,24,31713):
        raise ValueError("fixed R3 matched pilot protocol required")
    period={"workflow_only":1,"code1_workflow1":2,"code3_workflow1":4}[a.schedule]
    if a.steps%period:raise ValueError("total steps must be divisible by mix period")
    if not (math.isfinite(a.lr) and a.lr>0 and math.isfinite(a.action_weight) and a.action_weight>=0):raise ValueError("invalid loss/LR")
    if a.objective=="record_lm" and a.action_weight!=0:raise ValueError("record_lm requires --action-weight 0 (unused action auxiliary)")
    if a.stop_after is not None and not 1<=a.stop_after<=a.steps:raise ValueError("invalid stop-after")

def source_hashes():
    files=[("r6/train_linear_pointer_workflow.py",Path(__file__)),("r6/arch/linear_copy.py",ROOT/"arch"/"linear_copy.py"),
           ("r5/train_pointer_workflow.py",R5/"bench"/"train_pointer_workflow.py"),("r5/arch/pointer_copy.py",R5/"arch"/"pointer_copy.py"),
           ("r3/train_workflow.py",R3/"bench"/"train_workflow.py"),("r3/workflow_eval.py",R3/"bench"/"workflow_eval.py"),
           ("r1/train.py",R1/"bench"/"train.py"),("r1/r2_records.py",R1/"bench"/"r2_records.py"),
           ("r1/prepare_agent.py",R1/"data"/"prepare_agent.py")]
    files.extend((f"r3/arch/{p.name}",p) for p in (R3/"arch"/"models.py",R3/"arch"/"models_r2.py",R3/"arch"/"models_r3.py"))
    files.extend((f"r3/arch/upstream/{p.name}",p) for p in sorted((R3/"arch"/"upstream").glob("*.py")))
    files.append(("r1/arch/models.py",R1/"arch"/"models.py"))
    files.extend((f"r1/arch/upstream/{p.name}",p) for p in sorted((R1/"arch"/"upstream").glob("*.py")))
    return {name:sha256(p) for name,p in files}

def read_checkpoint(cp,conf):
    """Local-only checkpoint load; weights_only True rejects arbitrary globals."""
    last=torch.load(cp,map_location="cpu",weights_only=True)
    if not isinstance(last,dict) or last.get("config")!=conf:raise ValueError("checkpoint config/provenance mismatch")
    required={"config","step","model","optimizer","rng","trace","times","losses","counts","sample_digest"}
    if set(last)!=required:raise ValueError("checkpoint schema mismatch")
    step=last["step"]; counts=last["counts"]
    if not isinstance(step,int) or not 0<=step<=conf["steps"]:raise ValueError("bad checkpoint step")
    if len(last["times"])!=step or len(last["losses"])!=step or counts.get("steps")!=step:raise ValueError("checkpoint count mismatch")
    if counts["total_positions"]!=step*conf["batch"]*conf["context"]:raise ValueError("checkpoint position mismatch")
    period={"workflow_only":1,"code1_workflow1":2,"code3_workflow1":4}[conf["schedule"]]
    if counts["code_steps"]+counts["workflow_steps"]!=step or counts["workflow_steps"]!=step//period:
        raise ValueError("checkpoint stream count mismatch")
    if counts["code_supervised"]+counts["workflow_valid"]+counts["workflow_padding"]!=counts["total_positions"]:
        raise ValueError("checkpoint mask accounting mismatch")
    expected=counts["code_supervised"]+(counts["workflow_valid"] if conf["objective"]=="record_lm" else counts["workflow_completion"])
    if counts["supervised_positions"]!=expected:raise ValueError("checkpoint supervised accounting mismatch")
    if len(bytes.fromhex(last["sample_digest"]))!=32:raise ValueError("invalid sample digest")
    return last

def run(args):
    validate_args(args)
    torch.set_num_threads(args.threads)
    # main CLI starts in a new process; tests exercise helpers separately.
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    train,dev,data_hashes,baseline=load_train_dev(args.data,args.context,source=SOURCE)
    arrays={};code_hashes={}
    if args.schedule!="workflow_only":
        arrays,code_hashes=load_code_train_dev(args.code_data,args.context)
    sources=source_hashes()
    confirm_pins(data_hashes,code_hashes,sources)
    model=build_model(args.name,V,target_params=args.target,max_seq_len=args.context)
    params=sum(p.numel() for p in model.parameters() if p.requires_grad)
    if params!=249122 or abs(params/args.target-1)>.01:raise ValueError("R5 matched parameter budget failed")
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,betas=(.9,.95),weight_decay=.01)
    run_dir=Path(args.out)/f"{SOURCE}-{args.schedule}-{args.objective}-{args.name}-{args.target}-T{args.context}-s{args.seed}"
    run_dir.mkdir(parents=True,exist_ok=True);cp=run_dir/"checkpoint.pt"
    conf={k:v for k,v in vars(args).items() if k not in ("resume","out","stop_after","data","code_data")}
    conf.update(data_hashes=data_hashes,code_hashes=code_hashes,source_hashes=sources,
                params=params,model_config=model.config,torch=str(torch.__version__),python=platform.python_version(),
                platform=platform.platform(),device="CPU",vocab=V,
                sampler="R1 code batch seed/step/stream=0; R2 workflow mask sampler seed/step/7723",
                eval_selection="all dev teacher forcing; fixed stratified greedy subset at scheduled final step only",
                compute_proxy="6*trainable_params*processed_positions; excludes attention/scans/routing/optimizer, not iso-FLOPs")
    trace=[];times=[];losses=[];counts=counts_zero();start=0;sample_digest="00"*32
    if args.resume:
        last=read_checkpoint(cp,conf)
        model.load_state_dict(last["model"]);opt.load_state_dict(last["optimizer"]);torch.set_rng_state(last["rng"])
        trace=last["trace"];times=last["times"];losses=last["losses"];counts=last["counts"];start=last["step"];sample_digest=last["sample_digest"]
    elif cp.exists():raise FileExistsError("choose --resume or new output location")
    end=args.steps if args.stop_after is None else args.stop_after
    if not start<=end<=args.steps:raise ValueError("invalid resumed stop-after")
    for step in range(start,end):
        model.train();t=time.perf_counter();opt.zero_grad(set_to_none=True)
        for group in opt.param_groups:group["lr"]=lr_schedule(step,args.steps,args.lr)
        stream=select_stream(args.schedule,step)
        if stream=="workflow":
            x,y,valid,completion,action=agent_batch(train,args.batch,args.context,args.seed,step)
            z=model(x)
            if tuple(z.shape)!=(args.batch,args.context,V):raise ValueError("bad workflow logits")
            l=agent_loss(z,y,valid,completion,action,args.objective,args.action_weight)
            update_counts(counts,stream,x,valid,completion,action,args.objective,args.action_weight)
            sample_digest=digest_batch(sample_digest,step,stream,x,y,valid,completion,action)
        else:
            x,y=batch(arrays["code_train"],args.batch,args.context,args.seed,step,0)
            l=F.cross_entropy(model(x).reshape(-1,V),y.reshape(-1))
            update_counts(counts,stream,x)
            sample_digest=digest_batch(sample_digest,step,stream,x,y)
        if not torch.isfinite(l):raise FloatingPointError("nonfinite loss")
        l.backward()
        gn=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        if not torch.isfinite(gn):raise FloatingPointError("nonfinite gradient")
        opt.step();times.append(time.perf_counter()-t);losses.append(float(l.detach()))
        scheduled=(step+1)%args.eval_every==0 or step+1==args.steps
        if scheduled:
            d=evaluate_dev(model,dev,args.context,batch_size=args.batch,
                           decode_count=args.decode_count if step+1==args.steps else 0,
                           decode_limit=24,decode_seed=args.decode_seed,baseline=baseline,source=SOURCE)
            entry=dict(step=step+1,counts=counts.copy(),sample_digest=sample_digest,train_seconds=sum(times),dev=d)
            if arrays:entry["code_dev_nll"]=evaluate_code(model,arrays["code_val"],args)
            trace.append(entry)
            # Only aggregate metrics, never raw predictions or records.
            print(json.dumps(entry,allow_nan=False),flush=True)
        if scheduled or step+1==end:
            checkpoint_write(cp,dict(config=conf,step=step+1,model=model.state_dict(),optimizer=opt.state_dict(),
                                     rng=torch.get_rng_state(),trace=trace,times=times,losses=losses,counts=counts,
                                     sample_digest=sample_digest))
    if end<args.steps:
        print(f"paused at {end}/{args.steps}",flush=True);return None
    if not times or not trace or trace[-1]["step"]!=args.steps:raise RuntimeError("incomplete report")
    if args.seed==401 and sample_digest!=PINNED_INPUT_DIGEST:raise ValueError("seed401 sampler differs from R3 baseline")
    warm=min(5,len(times)-1);med=statistics.median(times[warm:])
    report=dict(schema="workflow_r6_linear_pointer_train_v1",config=conf,trace=trace,train_seconds=sum(times),
                counts=counts,sample_digest=sample_digest,times=times,losses=losses,params_positions_proxy=6*params*counts["total_positions"],
                analytic_copy_state={"dtype":"FP32","rank":8,"bytes_vocabulary":256,"chunk":32,
                    "state_bytes_per_sequence":8*256*4,"state_bytes_batch":args.batch*8*256*4,
                    "one_chunk_history_bytes":args.batch*32*8*256*4,
                    "one_dense_score_array_bytes":args.batch*args.context*args.context*4,
                    "caveat":"Only analytic pointer state and individual reference tensors, not peak training memory, full model state, measured GPU, or streaming speed. Autograd retains history growing with T; linear kernel is not softmax equivalent."},
                median_positions_s=args.batch*args.context/med,peak_process_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                note="Known positive-kernel pointer diagnostic; matched parameters, not iso-FLOPs or exact softmax. CPU; processed positions include right padding, supervised unique positions exclude padding, auxiliary action overlap reported separately. Synthetic workflow prediction only; no commands executed, no raw generations or heldout final records.")
    json_write(run_dir/"report.json",report)
    print(json.dumps({k:v for k,v in report.items() if k not in ("trace","times","losses")},indent=2,allow_nan=False),flush=True)
    return report

def parser():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--name",required=True,choices=MODEL_NAMES)
    ap.add_argument("--source",required=True,choices=(SOURCE,))
    ap.add_argument("--seed",type=int,required=True)
    ap.add_argument("--schedule",required=True,choices=SCHEDULES)
    ap.add_argument("--objective",choices=OBJECTIVES,required=True)
    ap.add_argument("--target",type=int,choices=TARGETS,default=250000)
    ap.add_argument("--context",type=int,choices=CONTEXTS,default=128)
    ap.add_argument("--steps",type=int,default=600)
    ap.add_argument("--batch",type=int,default=8)
    ap.add_argument("--lr",type=float,default=.003)
    ap.add_argument("--threads",type=int,choices=(1,2),default=1)
    ap.add_argument("--eval-every",type=int,default=100)
    ap.add_argument("--val-batches",type=int,default=12)
    ap.add_argument("--decode-count",type=int,default=24)
    ap.add_argument("--decode-seed",type=int,default=31713)
    ap.add_argument("--action-weight",type=float,default=1.)
    ap.add_argument("--data",type=Path,default=R3/"data")
    ap.add_argument("--code-data",type=Path,default=R1/"data")
    ap.add_argument("--out",type=Path,default=ROOT/"bench"/"results-linear-pointer-workflow")
    ap.add_argument("--resume",action="store_true")
    ap.add_argument("--stop-after",type=int)
    return ap

if __name__=="__main__":run(parser().parse_args())
