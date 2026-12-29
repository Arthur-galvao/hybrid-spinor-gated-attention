"""R5 isolated pointer scale ladder, only seed401 500k/1M matched pilot.
Requires explicit run approval after seed402 replication and independent review.
Imports the frozen R5 utilities and preserves its training/eval protocol.
No final reader/command execution. Local checkpoints are never publishable.
"""
from __future__ import annotations
import hashlib,json,math,platform,random,resource,statistics,sys,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import train_pointer_workflow as P

ROOT=P.ROOT
TARGETS=(500000,1000000)
NAMES=("transformer_pointer_copy","transformer_pointer_scrambled")
EXPECTED_PARAMS={500000:501090,1000000:1000002}
EXPECTED_COUNTS=dict(steps=600,code_steps=300,workflow_steps=300,total_positions=614400,
    code_supervised=307200,workflow_valid=173605,workflow_completion=23970,
    workflow_actions=2400,workflow_padding=133595,supervised_positions=331170,
    aux_action_positions=2400)
ORIGINAL_SHA="12d72aa0f66c652e6b1efc9350aa596a8a8faeb039877e0ebce8a0d30f039472"
VANILLA_SHA={
    500000:"cc755e58f4d821cf846e37ac2f096e9c2b7cafed51a88fd6e1368ec913c9f42a",
    1000000:"64d8e01ff38d4538262116001d7934a6712df7e382448eaa051630282673e307"}
PRIVATE_ROOT=ROOT/"bench"/"results-pointer-scale-local"
PROTO=dict(source=P.SOURCE,seed=401,context=128,steps=600,batch=8,
    schedule="code1_workflow1",objective="completion_action",action_weight=1.,
    lr=.003,threads=1,eval_every=100,val_batches=12,decode_count=24,decode_seed=31713)

def parser():
    a=P.parser()
    a.description=__doc__
    a.set_defaults(target=500000,out=PRIVATE_ROOT)
    a.add_argument("--approved-scale",action="store_true",
        help="explicit launch acknowledgement; only after independent reviewer + seed402 replication")
    a.add_argument("--baseline-dir",type=Path,default=P.R3/"bench"/"results-workflow-600-scale-s401")
    return a

def validate_args(a):
    if not getattr(a,"approved_scale",False):
        raise ValueError("scale launch requires explicit --approved-scale after independent review and replication")
    if a.name not in NAMES or a.target not in TARGETS:
        raise ValueError("only pointer copy/scrambled at 500k or 1M")
    if any(getattr(a,k)!=v for k,v in PROTO.items()):
        raise ValueError("fixed seed401 R5 matched scale protocol required")
    if a.stop_after is not None and not 1<=a.stop_after<=a.steps:
        raise ValueError("invalid pause step")
    a.out=Path(a.out).resolve()
    # Only private local result subtree. Never write checkpoints into source,
    # data or publication dirs. They may be deleted before archiving reports.
    if not a.out.is_relative_to(PRIVATE_ROOT.resolve()):
        raise ValueError("output/checkpoint directory must be in private local scale-results subtree")

def build_model(name,target):
    if name not in NAMES or target not in TARGETS:raise ValueError("invalid scale arm")
    model=P.build_model(name,P.V,target,PROTO["context"])
    n=sum(p.numel() for p in model.parameters() if p.requires_grad)
    if n!=EXPECTED_PARAMS[target] or abs(n/target-1)>.01:
        raise ValueError(f"wrong exact pointer parameter budget: expected {EXPECTED_PARAMS[target]}, got {n}")
    if model.config.get("parameters")!=n or model.config.get("pointer_rank")!=8:
        raise ValueError("model config budget/rank mismatch")
    return model

def source_hashes():
    # Original function hashes the approved source + pointer + both R1/R3
    # code/upstream triplets. Verifying *actually imported* locations too.
    source=P.source_hashes()
    if source.get("r5/train_pointer_workflow.py")!=ORIGINAL_SHA:
        raise ValueError("approved original trainer source changed")
    for mod,expected in (("models",P.R1/"arch"/"models.py"),
                         ("pointer_copy",ROOT/"arch"/"pointer_copy.py"),
                         ("workflow_eval",P.R3/"bench"/"workflow_eval.py"),
                         ("train",P.R1/"bench"/"train.py"),
                         ("r2_records",P.R1/"bench"/"r2_records.py"),
                         ("arch.models_r3",P.R3/"arch"/"models_r3.py")):
        if Path(sys.modules[mod].__file__).resolve()!=expected.resolve():
            raise ValueError("unexpected imported source location: "+mod)
    for mod in ("hybrid_attention_benchmark","nns","nns_v3"):
        if Path(sys.modules[mod].__file__).resolve()!=(P.R1/"arch"/"upstream"/f"{mod}.py").resolve():
            raise ValueError("unexpected imported vendored source")
    source["r5/train_pointer_scale.py"]=P.sha256(Path(__file__))
    return source

def confirm_pins(data_hashes,code_hashes,sources):
    P.confirm_pins(data_hashes,code_hashes,sources)
    if sources.get("r5/train_pointer_workflow.py")!=ORIGINAL_SHA:
        raise ValueError("original trainer pin mismatch")
    if sources.get("r5/train_pointer_scale.py")!=P.sha256(Path(__file__)):
        raise ValueError("scale trainer source mismatch")

def baseline_path(directory,target):
    if target not in TARGETS:raise ValueError("no baseline for target")
    return Path(directory)/f"{P.SOURCE}-code1_workflow1-completion_action-transformer-{target}-T128-s401"/"report.json"

def load_baseline(directory,target):
    path=baseline_path(directory,target)
    sha=P.sha256(path)
    if sha!=VANILLA_SHA[target]:raise ValueError("vanilla ladder report pin mismatch")
    r=json.loads(path.read_text())
    conf=r["config"]
    if (any(conf.get(k)!=v for k,v in PROTO.items()) or conf.get("target")!=target or
        conf.get("name")!="transformer" or r.get("sample_digest")!=P.PINNED_INPUT_DIGEST or
        r.get("counts")!=EXPECTED_COUNTS or conf.get("data_hashes")!=P.PINNED_DATA or
        conf.get("code_hashes")!=P.PINNED_CODE):
        raise ValueError("vanilla ladder report protocol/data/sample mismatch")
    last=r["trace"][-1]
    if last.get("step")!=PROTO["steps"] or last.get("sample_digest")!=P.PINNED_INPUT_DIGEST or last.get("counts")!=EXPECTED_COUNTS:
        raise ValueError("invalid vanilla final scheduled aggregate")
    return r,sha

def compare(report,vanilla,vanilla_sha):
    """Compare aggregate-only final dev metrics, not per-record reconstruction."""
    if report["config"]["target"]!=vanilla["config"]["target"]:
        raise ValueError("compare same scale")
    if report["sample_digest"]!=vanilla["sample_digest"] or report["counts"]!=vanilla["counts"]:
        raise ValueError("compare requires exact paired sample/position counts")
    for key in PROTO:
        if report["config"].get(key)!=vanilla["config"].get(key):
            raise ValueError("compare requires same pilot protocol")
    a=report["trace"][-1];b=vanilla["trace"][-1]
    av=a["dev"];bv=b["dev"]
    for k in ("n","decoded_n","decode_seed","decode_limit","decode_selection","source","split","context"):
        if av[k]!=bv[k]:
            raise ValueError("dev selection mismatch: "+k)
    fields=("completion_nll","action_nll","unrestricted_correct_rate","constrained_correct_rate",
            "grammar_valid","exact_completion","path_correct","revision_applicable","revision_correct",
            "value_applicable","value_correct","joint_argument_correct")
    result={"vanilla_report_sha256":vanilla_sha,
            "pointer_params":report["config"]["params"],"vanilla_params":vanilla["config"]["params"],
            "decoded_n":av["decoded_n"],"teacher_n":av["n"],"metrics":{}}
    values=[("code_dev_nll",a["code_dev_nll"],b["code_dev_nll"])]
    values.extend((f,av["overall"][f],bv["overall"][f]) for f in fields)
    for field,x,y in values:
        result["metrics"][field]={"pointer":x,"vanilla":y,"delta":x-y}
    return result

def recheck_input_hashes(args):
    dh={k:P.sha256(Path(args.data)/k) for k in P.PINNED_DATA}
    ch={k:P.sha256(Path(args.code_data)/k) for k in P.PINNED_CODE}
    return dh,ch

def run(args):
    validate_args(args)
    torch.set_num_threads(1)
    if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    sources=source_hashes()
    train,dev,dh,baseline_dev=P.load_train_dev(args.data,args.context,source=P.SOURCE)
    arrays,ch=P.load_code_train_dev(args.code_data,args.context)
    confirm_pins(dh,ch,sources)
    vanilla,vsha=load_baseline(args.baseline_dir,args.target)
    model=build_model(args.name,args.target);params=EXPECTED_PARAMS[args.target]
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,betas=(.9,.95),weight_decay=.01)
    run_dir=args.out/f"{P.SOURCE}-{args.schedule}-{args.objective}-{args.name}-{args.target}-T{args.context}-s{args.seed}"
    if not run_dir.resolve().is_relative_to(PRIVATE_ROOT.resolve()):
        raise ValueError("run directory escaped private subtree")
    run_dir.mkdir(parents=True,exist_ok=True)
    cp=run_dir/"checkpoint.pt";out=run_dir/"report.json"
    if cp.is_symlink() or out.is_symlink():raise ValueError("symlinked local output is forbidden")
    if out.exists():raise FileExistsError("complete report already exists")
    conf={k:v for k,v in vars(args).items()
          if k not in ("resume","out","stop_after","data","code_data","baseline_dir","approved_scale")}
    conf.update(data_hashes=dh,code_hashes=ch,source_hashes=sources,vanilla_report_sha256=vsha,
                params=params,model_config=model.config,torch=str(torch.__version__),python=platform.python_version(),
                platform=platform.platform(),device="CPU",vocab=P.V,
                sampler="R1 code batch seed/step/stream=0; R2 workflow mask sampler seed/step/7723",
                eval_selection="all dev teacher forcing; fixed stratified greedy subset at scheduled final step only",
                compute_proxy="6*trainable_params*processed_positions; excludes attention/scans/routing/optimizer, not iso-FLOPs")
    trace=[];times=[];losses=[];counts=P.counts_zero();start=0;digest="00"*32
    if args.resume:
        last=P.read_checkpoint(cp,conf)
        model.load_state_dict(last["model"]);opt.load_state_dict(last["optimizer"]);torch.set_rng_state(last["rng"])
        trace=last["trace"];times=last["times"];losses=last["losses"];counts=last["counts"];start=last["step"];digest=last["sample_digest"]
    elif cp.exists():raise FileExistsError("choose --resume or new local output")
    end=args.steps if args.stop_after is None else args.stop_after
    if not start<=end<=args.steps:raise ValueError("invalid resumed stop-after")
    # Frozen optimizer/loss/sampler/evaluation from original reviewed R5.
    for step in range(start,end):
        model.train();t=time.perf_counter();opt.zero_grad(set_to_none=True)
        for group in opt.param_groups:group["lr"]=P.lr_schedule(step,args.steps,args.lr)
        stream=P.select_stream(args.schedule,step)
        if stream=="workflow":
            x,y,valid,completion,action=P.agent_batch(train,args.batch,args.context,args.seed,step)
            z=model(x)
            if tuple(z.shape)!=(args.batch,args.context,P.V):raise ValueError("bad workflow logits")
            loss=P.agent_loss(z,y,valid,completion,action,args.objective,args.action_weight)
            P.update_counts(counts,stream,x,valid,completion,action,args.objective,args.action_weight)
            digest=P.digest_batch(digest,step,stream,x,y,valid,completion,action)
        else:
            x,y=P.batch(arrays["code_train"],args.batch,args.context,args.seed,step,0)
            loss=F.cross_entropy(model(x).reshape(-1,P.V),y.reshape(-1))
            P.update_counts(counts,stream,x)
            digest=P.digest_batch(digest,step,stream,x,y)
        if not torch.isfinite(loss):raise FloatingPointError("nonfinite loss")
        loss.backward()
        gn=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        if not torch.isfinite(gn):raise FloatingPointError("nonfinite gradient")
        opt.step();times.append(time.perf_counter()-t);losses.append(float(loss.detach()))
        scheduled=(step+1)%args.eval_every==0 or step+1==args.steps
        if scheduled:
            d=P.evaluate_dev(model,dev,args.context,batch_size=args.batch,
                decode_count=args.decode_count if step+1==args.steps else 0,
                decode_limit=24,decode_seed=args.decode_seed,baseline=baseline_dev,source=P.SOURCE)
            entry=dict(step=step+1,counts=counts.copy(),sample_digest=digest,
                       train_seconds=sum(times),dev=d,code_dev_nll=P.evaluate_code(model,arrays["code_val"],args))
            trace.append(entry);print(json.dumps(entry,allow_nan=False),flush=True)
        if scheduled or step+1==end:
            # Local-only resumable state. Do not upload checkpoint.pt.
            P.checkpoint_write(cp,dict(config=conf,step=step+1,model=model.state_dict(),optimizer=opt.state_dict(),
                rng=torch.get_rng_state(),trace=trace,times=times,losses=losses,counts=counts,sample_digest=digest))
    # Verify live provenance before pause/final aggregate; no result labeled with stale sources.
    if sources!=source_hashes() or (dh,ch)!=recheck_input_hashes(args) or P.sha256(baseline_path(args.baseline_dir,args.target))!=vsha:
        raise ValueError("sources/data/baseline changed during run")
    if end<args.steps:
        print(f"paused at {end}/{args.steps}",flush=True);return None
    if not times or not trace or trace[-1]["step"]!=args.steps:
        raise RuntimeError("incomplete report")
    if digest!=P.PINNED_INPUT_DIGEST or counts!=EXPECTED_COUNTS:
        raise ValueError("exact frozen sample/position budget differs from vanilla/R5")
    med=statistics.median(times[min(5,len(times)-1):])
    report=dict(schema="workflow_r5_pointer_scale_v1",config=conf,trace=trace,train_seconds=sum(times),counts=counts,
                sample_digest=digest,times=times,losses=losses,params_positions_proxy=6*params*counts["total_positions"],
                median_positions_s=args.batch*args.context/med,peak_process_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                source_data_rechecked=True,
                note="Matched seed401 600-step synthetic workflow scale trial; CPU, not iso-FLOPs. No final or commands executed. Checkpoint local-only; publish aggregate report, never weights.")
    report["paired_vanilla"]=compare(report,vanilla,vsha)
    P.json_write(out,report)
    print(json.dumps({k:v for k,v in report.items() if k not in ("trace","times","losses")},indent=2,allow_nan=False),flush=True)
    return report

if __name__=="__main__":run(parser().parse_args())
