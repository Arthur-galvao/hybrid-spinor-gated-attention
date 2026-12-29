"""R3 Byte260/BPE512 × tied/untied paired training harness. Dev only.

Explicit CLI runs train; import is side-effect free (except codec thread env).
Never writes model/optimizer states, tokenizers, text, or individual predictions.
"""
from __future__ import annotations
import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F
from . import train_codec as C, measure
from arch import models_tokenizer as M
from bench import workflow_eval as W

ROOT=Path(__file__).resolve().parent
ARMS=((260,"transformer_untied"),(260,"transformer_tied"),
      (512,"transformer_untied"),(512,"transformer_tied"))
WORKFLOW_SHA={
    "train_512.jsonl":"b50cc365487c858957cf83c20798a6abd70eeb2da173dfecdeb44de10aa009b1",
    "dev_512.jsonl":"9db94e75a7b909bec736b9a2206d6fa53a7d2e517792543a5e37bd4975b04ec0",
    "train_512.npy":"3254772753b7a48db2bd10a3c3c0ce413c7cdff6af1bc87331f4df344f091c2c",
    "dev_512.npy":"d864d5a7c9066f278802b20a1988cee68a85fbfce1253b526ff7a6165d8f2601",
}
CHOICES=tuple(map(ord,W.CHOICES))

@dataclass(frozen=True)
class PairedData:
    code_train: tuple[bytes,...]
    code_dev: tuple[bytes,...]
    workflow_train: tuple[dict,...]
    workflow_dev: tuple[dict,...]
    hashes: dict

def load_data(r1_data:Path, r3_data:Path)->PairedData:
    """Whitelisted train/dev filenames only; verify R1 provenance and R3 pins."""
    r1_data=Path(r1_data).resolve();r3_data=Path(r3_data).resolve()
    historic=json.loads((ROOT/"aggregate.json").read_text())
    old=getattr(measure,"R1",None);had=hasattr(measure,"R1")
    try:
        measure.R1=r1_data
        stats=json.loads((r1_data/"code_stats.json").read_text())
        result=[];hashes={}
        for split in ("train","val"):
            p=r1_data/f"code_{split}.npy"
            sha=measure.sha(p)
            if (sha!=historic["data_hashes"][f"R1_code_{split}.npy"] or
                sha!=stats["splits"][split]["sha256"]):
                raise ValueError("R1 source array mismatch")
            a,_=measure.verify_r1_alignment(split,stats["splits"][split])
            hashes[f"code_{split}.npy"]=sha;hashes[f"attribution_{split}.jsonl"]=a
            result.append(tuple(parts[0] for _,parts in measure.code_records(p,r1_data/f"attribution_{split}.jsonl")))
    finally:
        if had:measure.R1=old
        else:delattr(measure,"R1")
    wt,wd,wh,_=W.load_train_dev(r3_data,512)
    if any(wh.get(k)!=v for k,v in WORKFLOW_SHA.items()):
        raise ValueError("R3 workflow train/dev provenance mismatch")
    hashes.update({f"workflow_{k}":v for k,v in wh.items()})
    return PairedData(result[0],result[1],tuple(wt),tuple(wd),hashes)

def _rng(seed:int, step:int, namespace:str)->random.Random:
    # No tokenizer/arm in seed, independent dev/training namespaces.
    return random.Random(int.from_bytes(hashlib.sha256(f"{seed}:{step}:{namespace}".encode()).digest()[:8],"big"))

def _window(document:bytes, budget:int,rng:random.Random)->bytes:
    """At most budget bytes, from inside one document, UTF-8 boundaries intact."""
    if budget<4 or not document:raise ValueError("invalid code byte budget or empty document")
    document.decode("utf8",errors="strict")
    if len(document)<=budget:return document
    i=rng.randrange(len(document)-budget+1);j=i+budget
    while i<j and document[i]&0xC0==0x80:i+=1
    while j>i and j<len(document) and document[j]&0xC0==0x80:j-=1
    out=document[i:j]
    if not out:raise ValueError("empty UTF-8 window")
    out.decode("utf8",errors="strict")
    return out

def sample_code(documents, *, seed, step,batch_size,code_bytes,dev=False):
    if not documents or batch_size<1:raise ValueError("no source/batch")
    rng=_rng(seed,step,"code-dev" if dev else "code-train")
    return tuple((_window(documents[rng.randrange(len(documents))],code_bytes,rng),)
                 for _ in range(batch_size))

def sample_workflow(rows, *,seed,step,batch_size):
    if not rows or batch_size<1:raise ValueError("no workflow source/batch")
    if any(r["split"]!="train" for r in rows):raise ValueError("workflow sampler accepts train only")
    rng=_rng(seed,step,"workflow-train")
    return tuple((rows[i]["prompt"].encode(),rows[i]["completion"].encode())
                 for i in (rng.randrange(len(rows)) for _ in range(batch_size)))

def stream_at(step):
    if step<0:raise ValueError("negative step")
    return "code" if step%2==0 else "workflow"

def sample_step(data:PairedData, *,seed,step,batch_size,code_bytes):
    stream=stream_at(step)
    return stream,(sample_code(data.code_train,seed=seed,step=step,batch_size=batch_size,code_bytes=code_bytes)
                   if stream=="code" else sample_workflow(data.workflow_train,seed=seed,step=step,batch_size=batch_size))

def chain_raw(previous:str,step:int,stream:str,rows):
    """Hash chain of raw paired batches; digest only, no content exported."""
    h=hashlib.sha256(bytes.fromhex(previous));h.update(f"{step}:{stream}\0".encode())
    for row in rows:
        h.update(len(row).to_bytes(4,"little"))
        for b in row:h.update(len(b).to_bytes(8,"little"));h.update(b)
    return h.hexdigest()

def dynamic_batch(codec,rows,context):
    # Encode each exact source record once; fail if any exceeds cap.
    (encoded,)=C.matched_records(rows,[codec],context=context)
    return C.batch_records(encoded,max(len(r.ids)-1 for r in encoded))

def tally(batch:C.TrainingBatch,stream):
    supervised=batch.valid if stream=="code" else batch.completion
    payload=batch.payload if stream=="code" else batch.completion_payload
    return dict(batches=1,records=len(batch.x),allocated_positions=int(batch.x.size),
                padding_positions=int((~batch.valid).sum()),actual_positions=int(batch.valid.sum()),
                raw_payload_bytes=int(batch.target_bytes.sum()),
                supervised_positions=int(supervised.sum()),
                supervised_original_bytes=int(batch.target_bytes[payload].sum()),
                action_positions=int(batch.action.sum()))

def _add(dst,src):
    for k,v in src.items():dst[k]=dst.get(k,0)+v

def _device(model):
    try:return next(model.parameters()).device
    except StopIteration:return torch.device("cpu")

def _tensor(a,device):return torch.as_tensor(a,device=device)
def _logits(model,x,vocab):
    z=model(x)
    if z.shape!=(*x.shape,vocab) or not bool(torch.isfinite(z).all()):
        raise ValueError("non-finite or incorrectly shaped model logits")
    return z

def _nll(model,codec,batch,device):
    x=_tensor(batch.x,device);y=_tensor(batch.y,device)
    z=_logits(model,x,codec.vocab_size)
    ce=F.cross_entropy(z.reshape(-1,codec.vocab_size),y.reshape(-1),reduction="none").reshape_as(y)
    return ce,z

def train_loss(model,codec,batch,stream,action_weight=1.):
    """Framed NLL per supervised original byte + optional workflow action CE."""
    ce,_=_nll(model,codec,batch,_device(model))
    mask=batch.valid if stream=="code" else batch.completion
    payload=batch.payload if stream=="code" else batch.completion_payload
    nbytes=int(batch.target_bytes[payload].sum())
    if nbytes<=0:raise ValueError("empty supervised byte denominator")
    loss=ce[_tensor(mask,ce.device)].sum()/nbytes
    if stream=="workflow" and action_weight:
        loss=loss+action_weight*ce[_tensor(batch.action,ce.device)].mean()
    return loss

def _add_nll(acc,key,metric):
    v=acc.setdefault(key,dict(sum_nats=0.,original_payload_bytes=0,supervised_positions=0))
    for k in ("sum_nats","original_payload_bytes","supervised_positions"):v[k]+=metric[k]

def _finish_nll(acc):
    for v in acc.values():
        v["bits_per_original_payload_byte"]=v["sum_nats"]/(math.log(2)*v["original_payload_bytes"])
    return acc

@torch.inference_mode()
def evaluate_code(model,codec,docs,*,context,budget,batch_size,batches,seed):
    prior=model.training;model.eval();totals={};counts={}
    try:
        for j in range(batches):
            rows=sample_code(docs,seed=seed,step=j,batch_size=batch_size,code_bytes=budget,dev=True)
            b=dynamic_batch(codec,rows,context);_add(counts,tally(b,"code"))
            ce,_=_nll(model,codec,b,_device(model));a=ce.cpu().numpy()
            for frame in (False,True):
                _add_nll(totals,"framed" if frame else "payload",C.normalized_bpb(a,b,scope="all",include_frames=frame))
        return {"loss":_finish_nll(totals),"counts":counts}
    finally:model.train(prior)

def _prefix_tensor(prefixes,device,width=None):
    if not prefixes or any(not p for p in prefixes):raise ValueError("empty prefix")
    x,n=W.right_pad(prefixes,device)
    if width is not None:
        if x.shape[1]>width:raise ValueError("prefix exceeds fixed evaluation width")
        if x.shape[1]<width:x=F.pad(x,(0,width-x.shape[1]),value=C.PAD)
    return x,n

def _next(model,codec,prefixes,device,width=None,suffix_seed=None):
    x,n=_prefix_tensor(prefixes,device,width)
    if suffix_seed is not None:
        if width is None:raise ValueError("perturbation requires fixed width")
        rng=torch.Generator(device="cpu").manual_seed(suffix_seed)
        # Only future positions changed; no gold token/length enters this tensor.
        noise=torch.randint(0,256,x.shape,generator=rng,device="cpu").to(device)
        x=torch.where(torch.arange(x.shape[1],device=device)[None,:]>=n[:,None],noise,x)
    z=_logits(model,x,codec.vocab_size)
    return z[torch.arange(len(prefixes),device=device),n-1]

def _parity_stats(a,b):
    diff=(a-b).abs()
    denom=torch.maximum(a.abs(),b.abs()).clamp_min(1e-12)
    bad=~torch.isclose(a,b,atol=1e-5,rtol=1e-4).all(-1)
    return dict(max_abs=float(diff.max()),max_relative=float((diff/denom).max()),
                mismatched_rows=int(bad.sum()),argmax_disagreement_rows=int((a.argmax(-1)!=b.argmax(-1)).sum()),
                rows=len(a))

def _merge_parity(dst,src):
    for k,v in src.items():
        if k.startswith("max_"):dst[k]=max(dst.get(k,0.),v)
        else:dst[k]=dst.get(k,0)+v

def _fixed_eval_batch(codec,raw,prefixes,context):
    # Width depends only on available prompts plus public fixed target reserve.
    # Teacher future content and length must not control evaluation shape.
    width=min(context,max(map(len,prefixes))+W.TARGET_RESERVE)
    (encoded,)=C.matched_records(raw,[codec],context=width)
    return C.batch_records(encoded,width),width

def _grammar_score(raw:bytes,reference:str):
    """Strict string parse only; no command/path filesystem execution."""
    try:s=raw.decode("utf8",errors="strict")
    except UnicodeDecodeError:s=None
    ref=W.parse_completion(reference);pred=W.parse_completion(s)
    if ref is None:raise ValueError("malformed reference")
    return dict(grammar_valid=pred is not None,exact_completion=s==reference,
                decoded_action_correct=pred is not None and pred[0]==ref[0],
                path_correct=pred is not None and pred[1]==ref[1],
                revision_applicable=ref[2] is not None,
                revision_correct=ref[2] is not None and pred is not None and pred[2]==ref[2],
                value_applicable=ref[3] is not None,
                value_correct=ref[3] is not None and pred is not None and pred[3]==ref[3],
                joint_argument_correct=pred is not None and pred[1:]==ref[1:])

def _greedy(model,codec,rows,context,device,byte_limit=24):
    if not 1<=byte_limit<=W.TARGET_RESERVE:raise ValueError("invalid output byte budget")
    # Greedy free generation from independent prefixes, same limit ORIGINAL bytes.
    p=[C.encode_prefix(codec,r["prompt"]) for r in rows]
    generated=[[] for _ in rows];raw=[b"" for _ in rows];active=list(range(len(rows)))
    stops=["byte_limit"]*len(rows)
    for _ in range(byte_limit): # every payload token decodes at least one byte
        keep=[i for i in active if len(p[i])+len(generated[i])<=context]
        for i in set(active)-set(keep):stops[i]="context"
        if not keep:break
        z=_next(model,codec,[p[i]+tuple(generated[i]) for i in keep],device)
        active=[]
        for i,t in zip(keep,z.argmax(-1).tolist()):
            if t==C.EOS:stops[i]="eos_before_newline";continue
            if C.PAD<=t<=C.SEP:stops[i]="invalid_frame";continue
            piece=codec.decode([t])
            if not piece:raise ValueError("empty payload from codec")
            if len(raw[i])+len(piece)>byte_limit:stops[i]="byte_limit";continue
            raw[i]+=piece;generated[i].append(t)
            # A merge with newline plus trailing text is kept whole; parsing fails.
            if b"\n" in piece:stops[i]="newline";continue
            if len(raw[i])>=byte_limit:stops[i]="byte_limit";continue
            active.append(i)
        if not active:break
    return [(_grammar_score(b,r["completion"]),s) for r,b,s in zip(rows,raw,stops)]

@torch.inference_mode()
def evaluate_workflow(model,codec,rows,*,context,batch_size,decode_count,seed):
    if not rows or any(r["split"]!="dev" for r in rows):raise ValueError("dev-only workflow evaluation")
    prior=model.training;model.eval();device=_device(model);totals={};counts={};actions={};grammar=Counter();stops=Counter()
    parity={"teacher_vs_fixed_prefix":{},"perturbed_future_vs_fixed_prefix":{},"natural_vs_fixed_prefix":{}}
    chosen=set(C.same_record_indices(len(rows),decode_count,seed)) if decode_count else set()
    try:
        for start in range(0,len(rows),batch_size):
            subset=rows[start:start+batch_size]
            raw=tuple((r["prompt"].encode(),r["completion"].encode()) for r in subset)
            independent=[C.encode_prefix(codec,r["prompt"]) for r in subset]
            b,width=_fixed_eval_batch(codec,raw,independent,context);_add(counts,tally(b,"workflow"))
            ce,z=_nll(model,codec,b,device);a=ce.cpu().numpy()
            for frame in (False,True):
                _add_nll(totals,"framed" if frame else "payload",C.normalized_bpb(a,b,scope="completion",include_frames=frame))
            logits=_next(model,codec,independent,device,width=width)
            mask=_tensor(b.action,device)
            teacher=_parity_stats(z[mask],logits)
            perturb=_parity_stats(_next(model,codec,independent,device,width=width,suffix_seed=seed+start),logits)
            natural=_parity_stats(_next(model,codec,independent,device),logits)
            for name,stat in (("teacher_vs_fixed_prefix",teacher),("perturbed_future_vs_fixed_prefix",perturb),
                              ("natural_vs_fixed_prefix",natural)):
                _merge_parity(parity[name],stat)
            if teacher["mismatched_rows"] or perturb["mismatched_rows"]:
                raise ValueError(f"same-shape causal/padding prefix-only mismatch: teacher={teacher}, perturbed={perturb}")
            legal=torch.tensor(CHOICES,device=device)
            constrained=legal[logits[:,legal].argmax(-1)].tolist()
            for r,pred,const in zip(subset,logits.argmax(-1).tolist(),constrained):
                k=r["action"];v=actions.setdefault(k,Counter())
                v["n"]+=1
                v.update(C.action_token_metrics(codec,pred,k))
                v["constrained_action_correct"]+=int(const==ord(k))
            decode=[r for j,r in enumerate(subset,start) if j in chosen]
            if decode:
                for score,stop in _greedy(model,codec,decode,context,device):
                    grammar["n"]+=1;grammar.update(score);stops[stop]+=1
        keys=("raw_action_token_valid","raw_action_token_correct","decoded_leading_byte_valid",
              "decoded_leading_byte_correct","constrained_action_correct")
        n=sum(v["n"] for v in actions.values())
        rates={k:sum(v[k] for v in actions.values())/n for k in keys}
        macro={k:sum(v[k]/v["n"] for v in actions.values())/len(actions) for k in keys}
        decode_rates={}
        if grammar["n"]:
            for k in ("grammar_valid","exact_completion","decoded_action_correct","path_correct","joint_argument_correct"):
                decode_rates[k]=grammar[k]/grammar["n"]
            for field in ("revision","value"):
                n_applicable=grammar[field+"_applicable"]
                decode_rates[field+"_correct"]=grammar[field+"_correct"]/n_applicable if n_applicable else None
        return dict(loss=_finish_nll(totals),counts=counts,action_rates=rates,macro_action_rates=macro,
                    by_action={k:dict(v) for k,v in actions.items()},
                    decode_counts=dict(grammar),decode_rates=decode_rates,decode_stops=dict(stops),
                    causal_parity=parity,action_eval_shape="prompt_only_plus_fixed_24_byte_reserve")
    finally:model.train(prior)

def train_arm(data,codec,name,args,seed):
    torch.manual_seed(seed)
    model=M.build_model(name,codec.vocab_size,250000,args.context,d_model=80).to(args.device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.1)
    metrics={"code":{},"workflow":{}};digest="00"*32;timings=[]
    model.train()
    print(json.dumps(dict(seed=seed,vocab=codec.vocab_size,arm=name,phase="train_start")),flush=True)
    for step in range(args.steps):
        stream,rows=sample_step(data,seed=seed,step=step,batch_size=args.batch,code_bytes=args.code_bytes)
        digest=chain_raw(digest,step,stream,rows)
        t=time.monotonic();b=dynamic_batch(codec,rows,args.context)
        optimizer.zero_grad(set_to_none=True)
        loss=train_loss(model,codec,b,stream,args.action_weight)
        if not torch.isfinite(loss):raise ValueError("nonfinite loss")
        loss.backward();optimizer.step()
        if args.device.startswith("cuda"):torch.cuda.synchronize()
        timings.append(time.monotonic()-t)
        _add(metrics[stream],tally(b,stream))
        if (step+1)%100==0 or step+1==args.steps:
            print(json.dumps(dict(seed=seed,vocab=codec.vocab_size,arm=name,phase="train",steps=step+1)),flush=True)
    print(json.dumps(dict(seed=seed,vocab=codec.vocab_size,arm=name,phase="code_dev")),flush=True)
    code=evaluate_code(model,codec,data.code_dev,context=args.context,budget=args.code_bytes,
                       batch_size=args.batch,batches=args.dev_code_batches,seed=seed)
    print(json.dumps(dict(seed=seed,vocab=codec.vocab_size,arm=name,phase="workflow_dev")),flush=True)
    workflow=evaluate_workflow(model,codec,data.workflow_dev,context=args.context,batch_size=args.eval_batch,
                               decode_count=args.decode_count,seed=seed)
    print(json.dumps(dict(seed=seed,vocab=codec.vocab_size,arm=name,phase="done")),flush=True)
    return dict(config=model.config,codec=codec.resume_identity(),sample_digest=digest,train_counts=metrics,
                step_seconds=timings,code_dev=code,workflow_dev=workflow)

def _args(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--r1-data",type=Path,default=measure.sibling_data("r1"))
    p.add_argument("--r2-data",type=Path,default=measure.sibling_data("r2"))
    p.add_argument("--r3-data",type=Path,default=ROOT.parent/"data")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--steps",type=int,required=True,help="even total steps for exact 1:1 code/workflow mix")
    p.add_argument("--seeds",type=int,nargs="+",default=[101])
    p.add_argument("--context",type=int,default=512)
    p.add_argument("--code-bytes",type=int,default=256)
    p.add_argument("--batch",type=int,default=4)
    p.add_argument("--eval-batch",type=int,default=8)
    p.add_argument("--dev-code-batches",type=int,default=16)
    p.add_argument("--decode-count",type=int,default=64)
    p.add_argument("--device",default="cpu")
    p.add_argument("--lr",type=float,default=3e-4)
    p.add_argument("--action-weight",type=float,default=1.)
    a=p.parse_args(argv)
    if (a.steps<2 or a.steps%2 or a.context!=512 or not 4<=a.code_bytes<=a.context-1 or
        min(a.batch,a.eval_batch,a.dev_code_batches)<1 or a.decode_count<0 or
        len(set(a.seeds))!=len(a.seeds) or any(s<0 for s in a.seeds) or
        not math.isfinite(a.lr) or a.lr<=0 or not math.isfinite(a.action_weight) or a.action_weight<0):
        p.error("invalid paired budget; R3 context fixed at 512")
    a.output=a.output.resolve()
    if a.output.exists() or any(a.output.is_relative_to(d.resolve()) for d in (a.r1_data,a.r2_data,a.r3_data)):
        p.error("output must be a new aggregate outside data directories")
    return a

def source_hashes():
    upstream=ROOT.parent/"arch"/"upstream"
    paths={
        "tokenizer/paired_trainer.py":Path(__file__),
        "tokenizer/train_codec.py":Path(C.__file__),
        "tokenizer/measure.py":Path(measure.__file__),
        "tokenizer/aggregate.json":ROOT/"aggregate.json",
        "arch/models_tokenizer.py":Path(M.__file__),
        "arch/models.py":Path(M.r1.__file__),
        "arch/models_r2.py":Path(M.r3.r2.__file__),
        "arch/models_r3.py":Path(M.r3.__file__),
        "bench/workflow_eval.py":Path(W.__file__)
    }
    for mod in ("hybrid_attention_benchmark","nns","nns_v3"):
        loaded=Path(sys.modules[mod].__file__).resolve()
        expected=(upstream/f"{mod}.py").resolve()
        if loaded!=expected:
            raise ValueError("unexpected upstream module location")
        paths[f"arch/upstream/{mod}.py"]=loaded
    return {k:measure.sha(v) for k,v in paths.items()}

def configure_runtime():
    # A fresh CLI process allows setting the inter-op threadpool once.
    torch.set_num_threads(1)
    if torch.get_num_interop_threads()!=1:
        torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)

def run(argv=None):
    args=_args(argv);configure_runtime()
    pre_sources=source_hashes()
    data=load_data(args.r1_data,args.r3_data)
    codecs={v:C.fit_approved(v,r1_data=args.r1_data,r2_data=args.r2_data) for v in (260,512)}
    all_runs=[]
    for seed in args.seeds:
        arms=[];reference=None
        for v,name in ARMS:
            r=train_arm(data,codecs[v],name,args,seed)
            keyset=("records","raw_payload_bytes","supervised_original_bytes")
            signature=(r["sample_digest"],{s:{k:n[k] for k in keyset} for s,n in r["train_counts"].items()},
                       {k:r["code_dev"]["counts"][k] for k in keyset},
                       {k:r["workflow_dev"]["counts"][k] for k in keyset},
                       r["workflow_dev"]["decode_counts"].get("n",0))
            if reference is None:reference=signature
            elif reference!=signature:raise ValueError("unpaired raw training budget")
            arms.append(dict(vocab=v,name=name,**r))
        all_runs.append(dict(seed=seed,arms=arms))
    params={k:getattr(args,k) for k in ("steps","context","code_bytes","batch","eval_batch","dev_code_batches",
                                        "decode_count","device","lr","action_weight")}
    post_sources=source_hashes()
    if pre_sources!=post_sources:
        raise ValueError("source changed during experiment; refusing aggregate")
    result=dict(protocol="raw bytes/steps matched; tokens, padding, FLOPs not matched",
                params=params,data_hashes=data.hashes,source_hashes=pre_sources,
                source_rechecked=True,torch_version=torch.__version__,
                torch_threads=torch.get_num_threads(),torch_interop_threads=torch.get_num_interop_threads(),
                deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),runs=all_runs)
    with args.output.open("x",encoding="utf8") as f:json.dump(result,f,indent=2);f.write("\n")

if __name__=="__main__":run()
