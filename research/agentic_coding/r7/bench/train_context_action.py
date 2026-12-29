"""R7 prompt-only neural context contrast: aligned real 256/512 source.
Diagnostic 5-way restricted causal action CE; no full-vocab generation, no
argument or code objective, no command execution, no final data.
"""
from __future__ import annotations
import argparse,hashlib,json,random,resource,statistics,sys,time
from pathlib import Path
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parents[1]
def sibling(name):
    p=ROOT.with_name(name)
    return p if p.is_dir() else ROOT.with_name("spinor-"+name)
R1,R2=sibling("r1"),sibling("r2")
sys.path.insert(0,str(R2/"bench"))
from train_r2 import (load_records,build_model,lr_schedule,sha256,checkpoint_write,json_write)

V=260
CLASSES=("R","W","T","S","O")
CONTEXTS=(256,512)
SEED=701
STEPS=300
BATCH=8
PARAMS=249681
PIN_INITIALIZATION="dd0176c5ff0a5cb37fe29687e3815d6357b51ea7639c6841b0c3e1a7544b96c5"
PIN_MARKER="6b6a1717aab26ef5c73b184385d853ddcd346a04f793e6444aa223a7012ca121"
PIN_DATA={
 "train_256.jsonl":"afb39835d3b2780aadbac0a3299843ff007e3bdf5f731206faee08792842ebe3",
 "train_256.npy":"de4ce8353aac51b3cb3428094c18134ea1787bee1a7de6d3eff3c95fbf35cd67",
 "dev_256.jsonl":"e265c01f1c583de7668ad4c145d7697f858e1697605c4bcf7e35571b7d4e9586",
 "dev_256.npy":"eb120f41be0c6e8bcf87584514931643f3f0587e6b0727475068f0af553633e7",
 "train_512.jsonl":"0499ca2e9acb3f5569520b3b8d2c02fee3609d47cf85cbe3b15f2f44d0730d6f",
 "train_512.npy":"6ac389dc6a683113d7d1b98fad249e81ff8b8b38ad57d9e92d17b74a8d59c569",
 "dev_512.jsonl":"2d8f9409bb9c917afe2f6e635ab51b1398788f18fd46b12ce463584dcf3134d5",
 "dev_512.npy":"203d288c502a301cb85812b010713adbdd08072225d05329cbcc1e77575c8b7b"}
PIN_SOURCES={
 "r2/train_r2.py":"2a7e1f45cf711035858f3b8026f327af6eb5f1279cc57b38d73b70c55c3a92b6",
 "r2/arch/models.py":"84c2d32e0614b5a3fe64223e8fbe9718d78103d673692d7b8332bc306c494891",
 "r2/arch/models_r2.py":"1dc2f0cb336f4176c0b245d01c9615c8124776e04a4313d734db3b67d2d5db0d",
 "r2/arch/upstream/hybrid_attention_benchmark.py":"1806fc6b5e37dfd32d75ccf1a8031aafe68a70d0acc712e485f4496262fdf23c",
 "r2/arch/upstream/nns.py":"0c6bf41c521c9d5c0bcf284c7f5ac017c2ee50251381e455aa2beec4aafc6567",
 "r2/arch/upstream/nns_v3.py":"9a5c07f436c6c8675a6c223e76f2aa0bfbf037d4f852c3c437f2609ad4fe6ee1",
 "r1/train.py":"d2253585cac403e7d424be00d81ae1d4f54da46624a17eb94cafae5e7b97c2f3",
 "r1/r2_records.py":"b91f43f6f3089dad69371f210c1f0b144626f5f74fef4b5f2417ad8cb1e206f8",
 "r1/prepare_agent.py":"9426eba0372cddef2bcff21cd5887debf662878ddc1fa62a02be78407be844c5"}
CLASSICAL_REFERENCE={
 "aggregate_sha256":"9215117efe5dde560dea48f4df409c1ff9fddf77cd5d2b6d7efd71590f38e5ce",
 "method":"prior fixed all_scrub char3–5 + word1–2 TFIDF, C=1 lbfgs balanced class weight, fit train only",
 "256":{"raw":.34647550776583036,"macro":.305222770055778},
 "512":{"raw":.4253285543608124,"macro":.4571624677067142}}
EXPECTED_TRAIN={"R":1713,"W":628,"T":193,"S":154,"O":660}
EXPECTED_DEV={"R":457,"W":161,"T":56,"S":34,"O":129}
# Replaced by independently reproduced dry sampler metadata before source freeze.
PIN_SAMPLER={'256': {'100': {'selection_digest': 'c27d724cb59701f7a4e058c3b5d299d1ece56e0ce07085183c9bbd1b89825586',
                 'input_digest': '839661a8867f0222b1e2f4b081095ce980d80ab3d0863078e8957350ab867c0d',
                 'counts': {'actions': 800,
                            'visible_positions': 152166,
                            'processed_positions': 155200,
                            'padding_positions': 3034,
                            'by_action': {'R': 160, 'W': 160, 'T': 160, 'S': 160, 'O': 160}},
                 'unique_records': 648},
         '200': {'selection_digest': 'e3971b6021f9095490e21f432002b45f3e0e38d49c2b771774cc15a1c7887caa',
                 'input_digest': '49b6fa1e033dd34cbba6e6d7c0233005d821fecaa739435550f739f55fb1e3c4',
                 'counts': {'actions': 1600,
                            'visible_positions': 304774,
                            'processed_positions': 310400,
                            'padding_positions': 5626,
                            'by_action': {'R': 320, 'W': 320, 'T': 320, 'S': 320, 'O': 320}},
                 'unique_records': 1094},
         '300': {'selection_digest': 'e33bce95929f302b17fe30d095d0358466ad4c32c4b3f592b6b7591d3e54af68',
                 'input_digest': 'a5bd15c39c8659d2fa5299606db43ba149e99b18049a2063b524f2db15283459',
                 'counts': {'actions': 2400,
                            'visible_positions': 457108,
                            'processed_positions': 465600,
                            'padding_positions': 8492,
                            'by_action': {'R': 480, 'W': 480, 'T': 480, 'S': 480, 'O': 480}},
                 'unique_records': 1426}},
 '512': {'100': {'selection_digest': 'c27d724cb59701f7a4e058c3b5d299d1ece56e0ce07085183c9bbd1b89825586',
                 'input_digest': '15997f16e76f50da96bc8e7b6ae2ae64271a0c465c8f4abe54a802102248cefc',
                 'counts': {'actions': 800,
                            'visible_positions': 352182,
                            'processed_positions': 360000,
                            'padding_positions': 7818,
                            'by_action': {'R': 160, 'W': 160, 'T': 160, 'S': 160, 'O': 160}},
                 'unique_records': 648},
         '200': {'selection_digest': 'e3971b6021f9095490e21f432002b45f3e0e38d49c2b771774cc15a1c7887caa',
                 'input_digest': '6023adcca98b83515e771cf4dce00b00996dcd2d9dd7a16cd97e21e87a85e732',
                 'counts': {'actions': 1600,
                            'visible_positions': 705798,
                            'processed_positions': 720000,
                            'padding_positions': 14202,
                            'by_action': {'R': 320, 'W': 320, 'T': 320, 'S': 320, 'O': 320}},
                 'unique_records': 1094},
         '300': {'selection_digest': 'e33bce95929f302b17fe30d095d0358466ad4c32c4b3f592b6b7591d3e54af68',
                 'input_digest': '35e0ce5621f15323b891cb188c0e1042e04e68150e2d6a1fda298c4a2cca135c',
                 'counts': {'actions': 2400,
                            'visible_positions': 1058628,
                            'processed_positions': 1080000,
                            'padding_positions': 21372,
                            'by_action': {'R': 480, 'W': 480, 'T': 480, 'S': 480, 'O': 480}},
                 'unique_records': 1426}}}

def source_hashes():
    paths={"r7/train_context_action.py":Path(__file__),
           "r7/test_train_context_action.py":ROOT/"bench"/"test_train_context_action.py",
           "r7/sampler_dry.json":ROOT/"bench"/"sampler_dry.json",
           "r2/train_r2.py":R2/"bench"/"train_r2.py","r1/train.py":R1/"bench"/"train.py",
           "r1/r2_records.py":R1/"bench"/"r2_records.py","r1/prepare_agent.py":R1/"data"/"prepare_agent.py",
           "r2/arch/models.py":R2/"arch"/"models.py","r2/arch/models_r2.py":R2/"arch"/"models_r2.py"}
    for f in ("hybrid_attention_benchmark.py","nns.py","nns_v3.py"):
        paths["r2/arch/upstream/"+f]=R2/"arch"/"upstream"/f
    return {k:sha256(v) for k,v in paths.items()}

def check_review(approval_path,sources,original):
    if original!=PIN_MARKER or any(sources.get(k)!=v for k,v in PIN_SOURCES.items()):
        raise ValueError("frozen context diagnostic source/data review drift")
    a=json.loads(approval_path.read_text())
    if a.get("approved") is not True or a.get("scope")!="R7 aligned 256/512 prompt-only restricted next-action diagnostic only":
        raise ValueError("R7 independent review required")
    if a.get("source_hashes")!=sources or a.get("data_hashes")!=PIN_DATA or a.get("original_review_sha256")!=PIN_MARKER or a.get("sampler")!=PIN_SAMPLER:
        raise ValueError("R7 review marker hash/sampler mismatch")

@dataclass(frozen=True)
class Record:
    key:tuple[str,str]
    label:int
    # Only visible prefix tokens are retained. No completion/text record object.
    tokens:tuple[int,...]

def align(left,right,expected,context):
    """Exact ID intersection, repository and action equality, deterministic sorting.
    Return prompt-only records. Never store completion, repository or raw row.
    """
    def mapping(rows):
        by={}
        for r in rows:
            key=(str(r["trajectory_id"]),str(r["call_id"]))
            if key in by:raise ValueError("duplicate trajectory/call key")
            by[key]=r
        return by
    l,r=mapping(left),mapping(right)
    common=sorted(l.keys()&r.keys())
    if set(l)-set(r):raise ValueError("unexpected T256-only IDs")
    if len(common)!=sum(expected.values()) or len(r)-len(common)!=(1 if len(common)==3348 else 0):
        raise ValueError("matched context coverage mismatch")
    records=[]
    for key in common:
        a,b=l[key],r[key]
        if a["action"]!=b["action"] or a["repository"]!=b["repository"]:
            raise ValueError("matched label/repository mismatch")
        if a["action"] not in CLASSES or set(a["choices"])!=set(CLASSES) or set(b["choices"])!=set(CLASSES):
            raise ValueError("invalid action label/options")
        row=a if context==256 else b
        token=(257,*row["prompt"].encode("utf8"))
        if len(token)>context:raise ValueError("visible prefix exceeds context; no silent clipping")
        records.append(Record(key,CLASSES.index(row["action"]),token))
    actual={k:sum(q.label==i for q in records) for i,k in enumerate(CLASSES)}
    if actual!=expected:raise ValueError("aligned class counts differ")
    return records

def aligned_records(data,context):
    """Previously approved loader checks exact source and data marker;
    this function adds exact intersection and discards all target text.
    """
    if context not in CONTEXTS:raise ValueError("unsupported context")
    train256,dev256,h256=load_records(data,"real",256)
    train512,dev512,h512=load_records(data,"real",512)
    if {**h256,**h512}!=PIN_DATA:raise ValueError("fixed aligned data pin mismatch")
    train=align(train256,train512,EXPECTED_TRAIN,context)
    dev=align(dev256,dev512,EXPECTED_DEV,context)
    if {q.key for q in train}&{q.key for q in dev}:raise ValueError("train/dev call overlap")
    return train,dev

def select_indices(train):
    """Train-only sampler: random permutation of five classes in each 5-draw
    block, then uniform replacement sample within class; exact 480/class.
    """
    pools={c:np.array([i for i,r in enumerate(train) if r.label==c],dtype=np.int64) for c in range(len(CLASSES))}
    rng=np.random.default_rng(np.random.SeedSequence([SEED,7019]))
    order=np.concatenate([rng.permutation(len(CLASSES)) for _ in range(STEPS*BATCH//len(CLASSES))])
    indices=np.array([pools[c][rng.integers(len(pools[c]))] for c in order],dtype=np.int64)
    if len(indices)!=STEPS*BATCH or np.bincount(order,minlength=5).tolist()!=[480]*5:
        raise ValueError("balanced sample budget failed")
    return indices.reshape(STEPS,BATCH)

def make_batch(records,indices):
    """Right-pad dynamically to the longest visible prefix in the batch.
    Input is BOS and prompt bytes ONLY. The gather index points at each
    sequence's actual last visible byte, not any pad or completion byte.
    """
    chosen=[records[int(i)] for i in indices]
    lengths=torch.tensor([len(r.tokens) for r in chosen],dtype=torch.long)
    x=torch.full((len(chosen),int(lengths.max())),256,dtype=torch.long)
    y=torch.tensor([r.label for r in chosen],dtype=torch.long)
    for j,r in enumerate(chosen):x[j,:len(r.tokens)]=torch.tensor(r.tokens,dtype=torch.long)
    return x,lengths,y

def action_logits(model,x,lengths):
    z=model(x)
    if z.shape!=(x.shape[0],x.shape[1],V):raise ValueError("unexpected output shape")
    last=z[torch.arange(x.shape[0],device=x.device),lengths.to(x.device)-1]
    return last[:,[ord(c) for c in CLASSES]]

def selection_digest(prior,step,records,indices):
    h=hashlib.sha256();h.update(bytes.fromhex(prior));h.update(f":{step}:".encode())
    for i in indices:
        r=records[int(i)]
        h.update(json.dumps([list(r.key),r.label],separators=(",",":"),ensure_ascii=True).encode())
    return h.hexdigest()

def input_digest(prior,step,*tensors):
    h=hashlib.sha256();h.update(bytes.fromhex(prior));h.update(f":{step}:".encode())
    for t in tensors:
        a=t.detach().cpu().contiguous().numpy()
        h.update(str(a.shape).encode());h.update(a.dtype.str.encode());h.update(a.tobytes())
    return h.hexdigest()

def counts_zero():
    return dict(actions=0,visible_positions=0,processed_positions=0,padding_positions=0,by_action={k:0 for k in CLASSES})

def update_counts(counts,x,lengths,y):
    counts["actions"]+=len(y);counts["visible_positions"]+=int(lengths.sum())
    counts["processed_positions"]+=x.numel();counts["padding_positions"]+=x.numel()-int(lengths.sum())
    for i,k in enumerate(CLASSES):counts["by_action"][k]+=int((y==i).sum())

def expected(train,indices,requested):
    """Precompute aggregate counts and exact nonreversible digests, no model and
    no dev access. Selected IDs stay local; only digest and count are reported.
    """
    wanted=set(requested)
    if not wanted or min(wanted)<0 or max(wanted)>STEPS:raise ValueError("invalid checkpoints")
    sel="00"*32;inp="00"*32;counts=counts_zero();unique=set();out={}
    if 0 in wanted:out[0]=dict(selection_digest=sel,input_digest=inp,counts=json.loads(json.dumps(counts)),unique_records=0)
    for step in range(max(wanted)):
        idx=indices[step];x,l,y=make_batch(train,idx)
        sel=selection_digest(sel,step,train,idx);inp=input_digest(inp,step,x,l,y)
        update_counts(counts,x,l,y);unique.update(int(i) for i in idx)
        if step+1 in wanted:out[step+1]=dict(selection_digest=sel,input_digest=inp,counts=json.loads(json.dumps(counts)),unique_records=len(unique))
    return out

def verify_counts(counts,sel,inp,expected):
    if counts!=expected["counts"] or sel!=expected["selection_digest"] or inp!=expected["input_digest"]:
        raise ValueError("actual sampled positions/digest drift")

def initialization_digest(model):
    h=hashlib.sha256()
    for k,t in sorted(model.state_dict().items()):
        a=t.detach().cpu().contiguous().numpy()
        h.update(k.encode());h.update(str(a.shape).encode());h.update(a.dtype.str.encode());h.update(a.tobytes())
    return h.hexdigest()

@torch.inference_mode()
def evaluate(model,records):
    model.eval();cm=np.zeros((5,5),dtype=np.int64);total_loss=0.;n=0;visible=processed=0
    for offset in range(0,len(records),BATCH):
        idx=np.arange(offset,min(offset+BATCH,len(records)));x,l,y=make_batch(records,idx)
        z=action_logits(model,x,l)
        total_loss+=float(F.cross_entropy(z,y,reduction="none").double().sum())
        preds=z.argmax(-1)
        for t,p in zip(y.tolist(),preds.tolist()):cm[t,p]+=1
        n+=len(y);visible+=int(l.sum());processed+=x.numel()
    by={}
    for i,k in enumerate(CLASSES):
        count=int(cm[i].sum());correct=int(cm[i,i])
        by[k]={"n":count,"correct":correct,"recall":correct/count}
    minority_n=n-by["R"]["n"];minority_correct=int(np.trace(cm))-by["R"]["correct"]
    return dict(n=n,restricted_action_ce=total_loss/n,accuracy=float(np.trace(cm))/n,
                macro_action_accuracy=statistics.mean(v["recall"] for v in by.values()),
                minority_n=minority_n,minority_correct=minority_correct,by_class=by,confusion=cm.tolist(),confusion_labels=list(CLASSES),
                visible_positions=visible,processed_positions=processed,padding_positions=processed-visible,
                majority_reference={"accuracy":by["R"]["n"]/n,"macro_action_accuracy":.2})

def load_pinned(args):
    sources=source_hashes();original=sha256(args.data/"trajectory_review_approval.json")
    check_review(args.approval,sources,original)
    train,dev=aligned_records(args.data,args.context)
    indices=select_indices(train)
    actual=expected(train,indices,{100,200,300})
    if {str(k):v for k,v in actual.items()}!=PIN_SAMPLER[str(args.context)]:
        raise ValueError("reviewed sampler/data pin mismatch")
    return train,dev,indices,sources,original

def model_for(context):
    if context not in CONTEXTS:raise ValueError("invalid context")
    m=build_model("transformer",V,target_params=250000,max_seq_len=context)
    if sum(p.numel() for p in m.parameters() if p.requires_grad)!=PARAMS:raise ValueError("model parameter budget mismatch")
    return m

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--context",required=True,type=int,choices=CONTEXTS)
    ap.add_argument("--data",type=Path,default=R2/"data")
    ap.add_argument("--approval",type=Path,default=ROOT/"bench"/"context_review_approval.json")
    ap.add_argument("--out",type=Path,default=ROOT/"bench"/"results-context-action-s701")
    ap.add_argument("--resume",action="store_true");ap.add_argument("--stop-after",type=int)
    args=ap.parse_args()
    if args.stop_after is not None and not 1<=args.stop_after<=STEPS:raise ValueError("invalid stop-after")
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
    train,dev,indices,sources,original=load_pinned(args)
    model=model_for(args.context);initial=initialization_digest(model)
    if initial!=PIN_INITIALIZATION:raise ValueError("fixed matched initialization drift")
    opt=torch.optim.AdamW(model.parameters(),lr=.003,betas=(.9,.95),weight_decay=.01)
    conf=dict(context=args.context,seed=SEED,steps=STEPS,batch=BATCH,threads=1,lr=.003,eval_every=100,
              objective="restricted 5-class CE at true visible prefix end; no code/argument CE",params=PARAMS,
              model_config=model.config,initialization_digest=initial,data_hashes=PIN_DATA,source_hashes=sources,
              original_review_sha256=original,review_sha256=sha256(args.approval),torch=str(torch.__version__),
              position_policy="right pad each batch to longest visible prefix, gather true last prompt byte",classes=list(CLASSES),
              classical_reference=CLASSICAL_REFERENCE[str(args.context)],classical_reference_sha256=CLASSICAL_REFERENCE["aggregate_sha256"])
    run_dir=args.out/f"transformer-context{args.context}-action-s701";run_dir.mkdir(parents=True,exist_ok=True)
    cp=run_dir/"checkpoint.pt"
    start=0;counts=counts_zero();sel="00"*32;inp="00"*32;trace=[];times=[];losses=[]
    if args.resume:
        last=torch.load(cp,map_location="cpu",weights_only=True)
        if last["config"]!=conf:raise ValueError("checkpoint provenance mismatch")
        model.load_state_dict(last["model"]);opt.load_state_dict(last["optimizer"]);torch.set_rng_state(last["rng"])
        start=last["step"];counts=last["counts"];sel=last["selection_digest"];inp=last["input_digest"]
        trace=last["trace"];times=last["times"];losses=last["losses"]
        if len(times)!=start or len(losses)!=start:raise ValueError("checkpoint step mismatch")
    elif cp.exists():raise FileExistsError(cp)
    else:trace.append(dict(step=0,dev=evaluate(model,dev)))
    end=STEPS if args.stop_after is None else args.stop_after
    if not start<=end<=STEPS:raise ValueError("resume step range")
    expect=expected(train,indices,{0,start,end,100,200,300})
    verify_counts(counts,sel,inp,expect[start])
    if [r["step"] for r in trace]!=[0,*range(100,start+1,100)]:raise ValueError("checkpoint trace coverage mismatch")
    for r in trace[1:]:verify_counts(r["counts"],r["selection_digest"],r["input_digest"],expect[r["step"]])
    for step in range(start,end):
        model.train();t=time.perf_counter();opt.zero_grad(set_to_none=True)
        for g in opt.param_groups:g["lr"]=lr_schedule(step,STEPS,.003)
        ix=indices[step];x,l,y=make_batch(train,ix)
        sel=selection_digest(sel,step,train,ix);inp=input_digest(inp,step,x,l,y)
        update_counts(counts,x,l,y)
        loss=F.cross_entropy(action_logits(model,x,l),y)
        if not torch.isfinite(loss):raise FloatingPointError("nonfinite objective")
        loss.backward();gn=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        if not torch.isfinite(gn):raise FloatingPointError("nonfinite gradient")
        opt.step();times.append(time.perf_counter()-t);losses.append(float(loss.detach()))
        if (step+1)%100==0 or step+1==end:
            verify_counts(counts,sel,inp,expect[step+1])
            if (step+1)%100==0:
                trace.append(dict(step=step+1,counts=json.loads(json.dumps(counts)),selection_digest=sel,input_digest=inp,dev=evaluate(model,dev)))
                print(json.dumps(trace[-1],allow_nan=False),flush=True)
            checkpoint_write(cp,dict(config=conf,step=step+1,model=model.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),trace=trace,times=times,losses=losses,counts=counts,selection_digest=sel,input_digest=inp))
    if end<STEPS:return
    _,_,_,post_sources,post_original=load_pinned(args)
    if (post_sources,post_original,sha256(args.approval))!=(sources,original,conf["review_sha256"]):
        raise ValueError("post-run data/source/marker drift")
    report=dict(config=conf,trace=trace,counts=counts,unique_records=expect[STEPS]["unique_records"],selection_digest=sel,input_digest=inp,
                source_data_rechecked=True,train_seconds=sum(times),peak_process_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                params_positions_proxy=6*PARAMS*counts["processed_positions"],
                note="Restricted 5-class prompt-only diagnostic, no generation, no code/argument CE or command execution. Context arms same train labels/examples and params, not equal processed positions/FLOPs. Shared CPU timing descriptive.")
    json_write(run_dir/"report.json",report)
if __name__=="__main__":main()
