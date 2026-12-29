"""Canonical one-seed ~250k architecture screen, two independent tasks.
Per-model/per-task independent review required; no scale/final access.
Real task restricted action-only. Workflow task synthetic completion/action
plus pinned public code LM. Do not aggregate unlike objectives into one score.
"""
from __future__ import annotations
import argparse,hashlib,importlib.util,json,random,resource,sys,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[1];R1=ROOT.with_name("r1");R2=ROOT.with_name("r2");R3=ROOT.with_name("r3");R7=ROOT.with_name("r7");R8=ROOT.with_name("r8")
sys.path.insert(0,str(R8/"bench"))
import train_packed_action as r8
from train_packed_action import (r7,initialization_digest,sha256,json_write,checkpoint_write,lr_schedule,
 make_batch,action_logits,selection_digest,input_digest,counts_zero as real_counts,update_counts as real_update,
 expected as real_expected,verify_counts as real_verify,evaluate as real_evaluate)
sys.path.insert(0,str(R3/"bench"))
from workflow_eval import load_train_dev,evaluate_dev,SOURCE as WORKFLOW_SOURCE
sys.path.insert(0,str(R1/"bench"))
from train import batch
from r2_records import agent_batch,agent_loss
V=260
TARGET=250000
PIN_R8_NEURAL="9ca5c4673c22d1cda80984fe4b1c3f95507977119c9b26dd990506c7b2716e4d"
PIN_R3_EVAL="0d20f697d39405b5d013ecb11fafad9bc3e8425d0cd6dfd6222014f2e10bc221"
PIN_R3_TRAIN="2f3e7b94ac0a1a2848742eccc5028fb16eb5e743c6650f22253e49a7d9d6c968"
PIN_WORKFLOW={"train_128.jsonl":"d27619ac47990643cdeba1594e4810c7514edcd62b8dadc1f0592002b6d53265",
 "train_128.npy":"4293cab2ca006951cd558e66a581306176e9ecb8b9deed99cac4ecbd2d10cdc0",
 "dev_128.jsonl":"93ac468e2d4efaef26a1f7212d6b4bdb5065bd1d211776e3b71ca29b196ff60d",
 "dev_128.npy":"259f7a8d062c20941001a24066233a19f034d832d09095427fd354fd7709a860",
 "workflow_stats.json":"71ea4eabce1bbc232d36e8c8c2d99531089ef243f7736fa1c26451efd5855431"}
PIN_CODE={"code_train.npy":"1cd06ebf2da6b7d8c9551fcac0c5f4d7d54b7341d60db13ae07bfef427ebac8e",
          "code_val.npy":"cc38e2ddf22e05d823b0a3c44b6236e1a911df7c6f8f03419dff2827c9bc39b3"}
PIN_WORKFLOW_FINAL="2de7a6b982a5c24189d177c8fc4d3790a517342f2e6ea0a9d1911bafd561386b"
PIN_WORKFLOW_COUNTS={"steps":600,"code_steps":300,"workflow_steps":300,"total_positions":614400,
 "code_supervised":307200,"workflow_valid":173605,"workflow_completion":23970,"workflow_actions":2400,
 "workflow_padding":133595,"supervised_positions":331170,"aux_action_positions":2400}
TASKS={"real_packed":dict(seed=701,steps=300,context=256,batch=8,eval_every=100),
       "workflow_code":dict(seed=401,steps=600,context=128,batch=8,eval_every=100)}

def canonical_sources():
    s=r8.source_hashes()
    s.update({"r9/screen_architecture.py":sha256(Path(__file__)),
              "r9/test_screen_architecture.py":sha256(ROOT/"bench"/"test_screen_architecture.py"),
              "r3/workflow_eval.py":sha256(R3/"bench"/"workflow_eval.py"),
              "r3/train_workflow.py":sha256(R3/"bench"/"train_workflow.py")})
    r8.verify_baseline_sources(s)
    if s["r3/workflow_eval.py"]!=PIN_R3_EVAL or s["r3/train_workflow.py"]!=PIN_R3_TRAIN:
        raise ValueError("prior R3 workflow source drift")
    return s

def candidate_hashes(args):
    if args.module is None:
        source=R2/"arch"/"models_r2.py"
        test=R2/"bench"/"test_train_r2.py"
    else:
        source=args.module
        if args.candidate_test is None:raise ValueError("external candidate test source required")
        test=args.candidate_test
    deps={p.name:sha256(p) for p in args.dependency}
    if len(deps)!=len(args.dependency):raise ValueError("duplicate candidate dependency name")
    return {"module_sha256":sha256(source),"test_sha256":sha256(test),"dependency_hashes":deps}

def gate(args,sources,candidate,data_hashes,dry):
    a=json.loads(args.approval.read_text())
    if a.get("approved") is not True or a.get("scope")!="R9 one-seed matched architecture screen only":
        raise ValueError("independent candidate/task approval required")
    checks={"name":args.name,"task":args.task,"target":TARGET,"sources":sources,"candidate":candidate,
            "data_hashes":data_hashes,"sampler":dry}
    if any(a.get(k)!=v for k,v in checks.items()):raise ValueError("reviewed candidate/task source/data/sampler drift")
    n=a.get("params");initial=a.get("initialization_digest")
    if not isinstance(n,int) or abs(n/TARGET-1)>.01 or not isinstance(initial,str) or len(initial)!=64:
        raise ValueError("reviewed parameter/init metadata invalid")
    return n,initial,sha256(args.approval)

def build_candidate(args):
    """Call reviewed candidate builder. External module import only after gate."""
    if args.module is None:
        return r7.build_model(args.name,V,target_params=TARGET,max_seq_len=TASKS[args.task]["context"])
    path=args.module.resolve()
    spec=importlib.util.spec_from_file_location("r9_candidate_"+sha256(path)[:16],path)
    if spec is None or spec.loader is None:raise ValueError("invalid module")
    mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod
    sys.path.insert(0,str(path.parent))
    spec.loader.exec_module(mod)
    return mod.build_model(args.name,V,target_params=TARGET,max_seq_len=TASKS[args.task]["context"])

def workflow_counts():
    return {k:0 for k in PIN_WORKFLOW_COUNTS}
def workflow_update(c,stream,x,valid=None,completion=None,action=None):
    n=x.numel();c["steps"]+=1;c[stream+"_steps"]+=1;c["total_positions"]+=n
    if stream=="code":
        c["code_supervised"]+=n;c["supervised_positions"]+=n;return
    if any(m is None or m.shape!=x.shape or m.dtype!=torch.bool for m in (valid,completion,action)):
        raise ValueError("bad workflow masks")
    if torch.any(completion&~valid) or torch.any(action&~completion) or not torch.all(action.sum(1)==1):
        raise ValueError("bad workflow mask nesting")
    nv,nc,na=(int(m.sum()) for m in (valid,completion,action))
    c["workflow_valid"]+=nv;c["workflow_completion"]+=nc;c["workflow_actions"]+=na;c["workflow_padding"]+=n-nv
    c["supervised_positions"]+=nc;c["aux_action_positions"]+=na

def workflow_digest(prior,step,stream,*tensors):
    h=hashlib.sha256();h.update(bytes.fromhex(prior));h.update(f"{step}:{stream}".encode())
    for t in tensors:
        a=t.detach().cpu().contiguous().numpy();h.update(str(a.shape).encode());h.update(a.dtype.str.encode());h.update(a.tobytes())
    return h.hexdigest()

def workflow_batch(train,code,step):
    if step%2==1:return "workflow",agent_batch(train,8,128,401,step)
    return "code",batch(code,8,128,401,step,0)

def workflow_expected(train,code,requested):
    wanted=set(requested);c=workflow_counts();d="00"*32;out={}
    if 0 in wanted:out[0]=dict(counts=c.copy(),sample_digest=d)
    for step in range(max(wanted)):
        stream,vals=workflow_batch(train,code,step)
        workflow_update(c,stream,vals[0],*(vals[2:] if stream=="workflow" else ()))
        d=workflow_digest(d,step,stream,*vals)
        if step+1 in wanted:out[step+1]=dict(counts=c.copy(),sample_digest=d)
    return out

def verify_workflow(c,d,expected):
    if c!=expected["counts"] or d!=expected["sample_digest"]:raise ValueError("workflow sampler/count drift")

def prepare_task(args):
    """Dry data checks, no model training or inference."""
    if args.task=="real_packed":
        if any(x is None for x in (args.real_data,args.classical_marker,args.r8_neural_marker)):raise ValueError("real data/marker paths required")
        if sha256(args.r8_neural_marker)!=PIN_R8_NEURAL:raise ValueError("prior R8 marker provenance drift")
        train,dev,indices,meta,reconstructed,classical=r8.dry_metadata(args.real_data,args.classical_marker)
        if meta!=r8.PIN_PACKED_DRY:raise ValueError("fixed packed real sampler drift")
        data_hashes={**r7.PIN_DATA,"reconstructed_marker":reconstructed,"classical_marker":classical,"r8_neural_marker":PIN_R8_NEURAL}
        dry=meta["packed256"];return dict(train=train,dev=dev,indices=indices),data_hashes,dry
    if args.task!="workflow_code":raise ValueError("invalid task")
    if args.workflow_data is None or args.code_data is None:raise ValueError("exact workflow/code data paths required")
    train,dev,h,baseline=load_train_dev(args.workflow_data,128,source=WORKFLOW_SOURCE)
    if h!=PIN_WORKFLOW:raise ValueError("exact R3 workflow data mismatch")
    code={}
    for key,sha in PIN_CODE.items():
        p=args.code_data/key
        if sha256(p)!=sha:raise ValueError("exact public R1 code data mismatch")
        a=np.load(p,mmap_mode="r",allow_pickle=False)
        if a.ndim!=1 or a.size<=128 or a.dtype.kind not in "ui" or a.min()<0 or a.max()>=V:raise ValueError("bad code array")
        code[key.removesuffix(".npy")]=a
    expected=workflow_expected(train,code["code_train"],set(range(100,601,100)))
    if expected[600] != {"counts":PIN_WORKFLOW_COUNTS,"sample_digest":PIN_WORKFLOW_FINAL}:raise ValueError("prior exact workflow sampler drift")
    return dict(train=train,dev=dev,code=code,baseline=baseline),{**h,**PIN_CODE},{str(k):v for k,v in expected.items()}

@torch.inference_mode()
def code_eval(model,array):
    prev=model.training;model.eval()
    try:
        vals=[]
        for j in range(12):
            x,y=batch(array,8,128,99173,j,0)
            vals.append(float(F.cross_entropy(model(x).reshape(-1,V),y.reshape(-1))))
        return sum(vals)/len(vals)
    finally:model.train(prev)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True);p.add_argument("--task",required=True,choices=TASKS)
    p.add_argument("--module",type=Path);p.add_argument("--candidate-test",type=Path);p.add_argument("--dependency",action="append",type=Path,default=[])
    p.add_argument("--real-data",type=Path);p.add_argument("--classical-marker",type=Path);p.add_argument("--r8-neural-marker",type=Path)
    p.add_argument("--workflow-data",type=Path);p.add_argument("--code-data",type=Path)
    p.add_argument("--approval",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--resume",action="store_true");p.add_argument("--stop-after",type=int)
    args=p.parse_args();recipe=TASKS[args.task];seed=recipe["seed"];steps=recipe["steps"];context=recipe["context"]
    if not args.name.replace("_","").isalnum():raise ValueError("invalid model name")
    if args.stop_after is not None and not 1<=args.stop_after<=steps:raise ValueError("invalid stop-after")
    if str(torch.__version__)!="2.7.1+cpu":raise ValueError("CPU torch version drift")
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    sources=canonical_sources();cand=candidate_hashes(args)
    data,hashes,dry=prepare_task(args)
    reviewed_params,reviewed_init,review_sha=gate(args,sources,cand,hashes,dry)
    model=build_candidate(args);params=sum(v.numel() for v in model.parameters() if v.requires_grad);init=initialization_digest(model)
    if params!=reviewed_params or init!=reviewed_init:raise ValueError("reviewed candidate model init/parameter drift")
    opt=torch.optim.AdamW(model.parameters(),lr=.003,betas=(.9,.95),weight_decay=.01)
    run_dir=args.out/f"{args.task}-{args.name}-{TARGET}-s{seed}";run_dir.mkdir(parents=True,exist_ok=True);cp=run_dir/"checkpoint.pt"
    conf=dict(name=args.name,task=args.task,target=TARGET,**recipe,params=params,initialization_digest=init,model_config=model.config,
              lr=.003,threads=1,torch=str(torch.__version__),sources=sources,candidate=cand,data_hashes=hashes,review_sha256=review_sha,
              objective="restricted five-class visible action CE only" if args.task=="real_packed" else "code1_workflow1, completion CE + full-vocabulary first action CE weight1")
    isreal=args.task=="real_packed";start=0;trace=[];times=[];losses=[]
    counts=real_counts() if isreal else workflow_counts();sel="00"*32;inp="00"*32
    if args.resume:
        last=torch.load(cp,map_location="cpu",weights_only=True)
        if last["config"]!=conf:raise ValueError("checkpoint provenance mismatch")
        model.load_state_dict(last["model"]);opt.load_state_dict(last["optimizer"]);torch.set_rng_state(last["rng"])
        start=last["step"];trace=last["trace"];times=last["times"];losses=last["losses"];counts=last["counts"];sel=last["selection_digest"];inp=last["input_digest"]
        if len(times)!=start or len(losses)!=start:raise ValueError("checkpoint step mismatch")
    elif cp.exists():raise FileExistsError(cp)
    elif isreal:trace.append(dict(step=0,dev=real_evaluate(model,data["dev"])))
    end=steps if args.stop_after is None else args.stop_after
    if not start<=end<=steps:raise ValueError("invalid resume step")
    points={0,start,end,*range(100,steps+1,100)}
    if isreal:expect=real_expected(data["train"],data["indices"],points)
    else:expect=workflow_expected(data["train"],data["code"]["code_train"],points)
    def verify(point,c,s,i):
        if isreal:real_verify(c,s,i,expect[point])
        else:verify_workflow(c,i,expect[point])
    verify(start,counts,sel,inp)
    expected_trace=([0] if isreal else [])+list(range(100,start+1,100))
    if [r["step"] for r in trace]!=expected_trace:raise ValueError("checkpoint trace coverage mismatch")
    for r in trace:
        if r["step"]>0:verify(r["step"],r["counts"],r["selection_digest"],r["input_digest"])
    for step in range(start,end):
        model.train();t=time.perf_counter();opt.zero_grad(set_to_none=True)
        for g in opt.param_groups:g["lr"]=lr_schedule(step,steps,.003)
        if isreal:
            ix=data["indices"][step];x,l,y=make_batch(data["train"],ix)
            sel=selection_digest(sel,step,data["train"],ix);inp=input_digest(inp,step,x,l,y)
            real_update(counts,x,l,y);loss=F.cross_entropy(action_logits(model,x,l),y)
        else:
            stream,vals=workflow_batch(data["train"],data["code"]["code_train"],step)
            x,y=vals[:2];z=model(x)
            if tuple(z.shape)!=(8,128,V):raise ValueError("bad workflow/code logits")
            loss=agent_loss(z,y,*vals[2:],"completion_action",1.) if stream=="workflow" else F.cross_entropy(z.reshape(-1,V),y.reshape(-1))
            workflow_update(counts,stream,x,*(vals[2:] if stream=="workflow" else ()))
            inp=workflow_digest(inp,step,stream,*vals)
        if not torch.isfinite(loss):raise FloatingPointError("nonfinite loss")
        loss.backward();gn=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        if not torch.isfinite(gn):raise FloatingPointError("nonfinite gradient")
        opt.step();times.append(time.perf_counter()-t);losses.append(float(loss.detach()))
        if (step+1)%100==0 or step+1==end:
            verify(step+1,counts,sel,inp)
            if (step+1)%100==0:
                entry=dict(step=step+1,counts=json.loads(json.dumps(counts)),selection_digest=sel,input_digest=inp)
                if isreal:entry["dev"]=real_evaluate(model,data["dev"])
                else:
                    entry["dev"]=evaluate_dev(model,data["dev"],128,batch_size=8,decode_count=24 if step+1==steps else 0,decode_limit=24,decode_seed=31713,baseline=data["baseline"],source=WORKFLOW_SOURCE)
                    entry["code_dev_nll"]=code_eval(model,data["code"]["code_val"])
                trace.append(entry);print(json.dumps(entry,allow_nan=False),flush=True)
            checkpoint_write(cp,dict(config=conf,step=step+1,model=model.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),trace=trace,times=times,losses=losses,counts=counts,selection_digest=sel,input_digest=inp))
    if end<steps:return
    _,post_hashes,post_dry=prepare_task(args);post_sources=canonical_sources();post_candidate=candidate_hashes(args)
    post=gate(args,post_sources,post_candidate,post_hashes,post_dry)
    if (post_sources,post_candidate,post_hashes,post_dry,post)!=(sources,cand,hashes,dry,(reviewed_params,reviewed_init,review_sha)):
        raise ValueError("terminal source/data/marker drift")
    positions=counts["processed_positions"] if isreal else counts["total_positions"]
    report=dict(config=conf,trace=trace,counts=counts,selection_digest=sel,input_digest=inp,source_data_rechecked=True,
                train_seconds=sum(times),peak_process_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,params_positions_proxy=6*params*positions,
                note="Two separate tasks, do not combine unlike metrics; real restricted action-only, synthetic workflow no commands executed, no final. Shared CPU timing descriptive, positions proxy excludes architecture-specific compute.")
    json_write(run_dir/"report.json",report)
if __name__=="__main__":main()
