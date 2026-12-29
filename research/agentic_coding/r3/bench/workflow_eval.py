"""R3 workflow dev-only evaluation helper; no training, final reader or command execution.

Expected model interface: model(LongTensor[B,T]) -> FloatTensor[B,T,260], causal.
R2-style record sampler/loss can consume load_train_dev() records unchanged.
"""
from __future__ import annotations
import hashlib,json,math,re,statistics,random
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

PAD,BOS,EOS,V=256,257,258,260
CHOICES=tuple("RWTS")
CONTEXTS=(128,256,512)
SOURCE="workflow_r3"
TARGET_RESERVE=24
GRAMMAR=re.compile(r"(R|W|T|S):([a-z]\.py)(?::([0-9]+))?(?::([A-Z]))?\n")

def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def parse_completion(s):
    if not isinstance(s,str):return None
    m=GRAMMAR.fullmatch(s)
    if not m:return None
    a,path,rev,val=m.groups()
    if a=="R" and (rev is not None or val is not None):return None
    if a in ("T","S") and (rev is None or val is not None):return None
    if a=="W" and (rev is None or val is None):return None
    return a,path,rev,val

def validate(rows,context,split):
    if context not in CONTEXTS or split not in ("train","dev"):
        raise ValueError("Only R3 train/dev and supported context allowed")
    if not rows:raise ValueError("Empty records")
    seen=set();prompts=set()
    for r in rows:
        if r.get("split")!=split:raise ValueError("Wrong split label")
        if not re.fullmatch(r"p[0-9a-f]{7}",r.get("project","")) or r.get("id")!=r["project"]:
            raise ValueError("Project format mismatch")
        if r["project"] in seen or r["prompt"] in prompts:raise ValueError("Duplicate project/prompt")
        seen.add(r["project"]);prompts.add(r["prompt"])
        p=r["prompt"].encode("utf8");c=r["completion"].encode("utf8")
        if not r["prompt"].startswith("P="+r["project"]+";") or not r["prompt"].endswith(";N="):
            raise ValueError("Invalid prefix structure")
        if len(p)>context-2-TARGET_RESERVE or not 0<len(c)<=TARGET_RESERVE:
            raise ValueError("Fixed target reserve exceeded")
        parsed=parse_completion(r["completion"])
        if not parsed or parsed[0]!=r["action"] or tuple(r["choices"])!=CHOICES:
            raise ValueError("Bad completion/action")
        motifs=r.get("motifs")
        if not isinstance(motifs,list) or len(motifs)>1:
            raise ValueError("Dev/train may contain at most one motif")
    return rows

def load_train_dev(data:Path,context:int,source:str=SOURCE):
    """Explicit R3-only route. Reads train/dev stems, never any final record file."""
    if source!=SOURCE or context not in CONTEXTS:raise ValueError("Invalid explicit R3 source/context")
    data=Path(data)
    stats=json.loads((data/"workflow_stats.json").read_text())
    stem_stats=stats["contexts"][str(context)]
    hashes={};out={}
    for split in ("train","dev"):
        stem=f"{split}_{context}"
        rec_file=data/(stem+".jsonl");arr_file=data/(stem+".npy")
        rows=[json.loads(s) for s in rec_file.read_text().splitlines() if s]
        validate(rows,context,split)
        rebuilt=np.asarray([t for r in rows for t in [BOS,*(r["prompt"]+r["completion"]).encode(),EOS]],np.uint16)
        arr=np.load(arr_file,allow_pickle=False)
        if not np.array_equal(arr,rebuilt):raise ValueError("JSONL/array mismatch")
        hashes[rec_file.name]=sha256(rec_file);hashes[arr_file.name]=sha256(arr_file)
        if hashes[arr_file.name]!=stem_stats[split]["sha256"] or len(rows)!=stem_stats[split]["records"]:
            raise ValueError("Pinned array hash/count mismatch")
        out[split]=rows
    if {r["project"] for r in out["train"]}&{r["project"] for r in out["dev"]}:
        raise ValueError("Group overlap")
    if {r["prompt"].split(";",1)[1] for r in out["train"]}&{r["prompt"].split(";",1)[1] for r in out["dev"]}:
        raise ValueError("Canonical prompt overlap")
    # Aggregate dev references only; final stats never returned to trainer.
    keys=("last_event_action","last_event_exact","last_relevant_action","last_relevant_exact","oracle_exact")
    baseline={k:float(stem_stats["dev"][k]) for k in keys}
    baseline.update(majority_action=max(stem_stats["dev"]["actions"].values())/len(out["dev"]),
                    balanced_random_action=1/len(CHOICES))
    hashes["workflow_stats.json"]=sha256(data/"workflow_stats.json")
    return out["train"],out["dev"],hashes,baseline

def device_of(model):
    try:return next(model.parameters()).device
    except (AttributeError,StopIteration):return torch.device("cpu")

def right_pad(seqs,device):
    lengths=torch.tensor([len(s) for s in seqs],dtype=torch.long,device=device)
    x=torch.full((len(seqs),int(lengths.max())),PAD,dtype=torch.long,device=device)
    for j,seq in enumerate(seqs):x[j,:len(seq)]=torch.tensor(seq,dtype=torch.long,device=device)
    return x,lengths

def checked_logits(model,x):
    z=model(x)
    if tuple(z.shape)!=(x.shape[0],x.shape[1],V) or not torch.isfinite(z).all():
        raise ValueError("Expected finite causal B,T,260 logits")
    return z

def next_logits(model,prefix,device):
    x,n=right_pad(prefix,device)
    z=checked_logits(model,x)
    return z[torch.arange(len(prefix),device=device),n-1]

def prefixes(rows):
    return [[BOS,*r["prompt"].encode("utf8")] for r in rows]

def teacher_forced(model,rows,device,atol=1e-5,rtol=1e-4):
    """Score all completion bytes + EOS by teacher forcing; action from prefix-only.
    Fail closed if causal action at same prefix differs when future target is appended.
    """
    p=prefixes(rows)
    full=[u+[*r["completion"].encode("utf8"),EOS] for u,r in zip(p,rows)]
    x,n=right_pad([s[:-1] for s in full],device)
    y,_=right_pad([s[1:] for s in full],device)
    z=checked_logits(model,x)
    action_logits=next_logits(model,p,device)
    at=torch.tensor([len(u)-1 for u in p],device=device)
    observed=z[torch.arange(len(p),device=device),at]
    if not torch.allclose(observed,action_logits,atol=atol,rtol=rtol):
        raise ValueError("Prefix-only vs teacher-forced action logits differ; causal/padding contract violated")
    ce=F.cross_entropy(z.reshape(-1,V),y.reshape(-1),reduction="none").reshape_as(y)
    out=[]
    allowed=torch.tensor([ord(c) for c in CHOICES],device=device)
    for i,r in enumerate(rows):
        a=int(action_logits[i].argmax().item())
        c=int(allowed[action_logits[i,allowed].argmax()].item())
        idx=int(at[i]);end=int(n[i]);target=ord(r["action"])
        out.append({"completion_nll_sum":float(ce[i,idx:end].double().sum()),
                    "completion_tokens":end-idx,
                    "action_nll":float(-F.log_softmax(action_logits[i],dim=-1)[target]),
                    "unrestricted_correct":a==target,"constrained_correct":c==target,
                    "action_in_allowed":a in set(ord(k) for k in CHOICES)})
    return out

def greedy_completion(model,rows,context,device,limit=TARGET_RESERVE):
    """Batch greedy unrestricted generation, no teacher targets. Stop at newline/EOS,
    special token, context boundary or fixed limit. No execution; no strings returned to reports.
    """
    p=prefixes(rows)
    out=[[] for _ in rows];stops=["limit"]*len(rows);active=list(range(len(rows)))
    if not 1<=limit<=TARGET_RESERVE:raise ValueError("Decode limit outside fixed reserve")
    for _ in range(limit):
        keep=[j for j in active if len(p[j])+len(out[j])<=context]
        for j in set(active)-set(keep):stops[j]="context"
        if not keep:break
        chosen=next_logits(model,[p[j]+out[j] for j in keep],device).argmax(-1).tolist()
        active=[]
        for j,tok in zip(keep,chosen):
            if tok==EOS:stops[j]="eos_before_newline";continue
            if tok>=256:stops[j]="special_token";continue
            out[j].append(tok)
            if tok==10:stops[j]="newline";continue
            active.append(j)
        if not active:break
    ans=[]
    for r,b,stop in zip(rows,out,stops):
        try:text=bytes(b).decode("utf8")
        except UnicodeDecodeError:text=None;stop="invalid_utf8"
        ref=parse_completion(r["completion"]);pred=parse_completion(text)
        exact=text==r["completion"]
        ans.append({"decode_stop":stop,"grammar_valid":pred is not None,
                    "exact_completion":exact,"decoded_action_correct":pred is not None and pred[0]==ref[0],
                    "path_correct":pred is not None and pred[1]==ref[1],
                    "revision_applicable":ref[2] is not None,
                    "revision_correct":ref[2] is not None and pred is not None and pred[2]==ref[2],
                    "value_applicable":ref[3] is not None,
                    "value_correct":ref[3] is not None and pred is not None and pred[3]==ref[3],
                    "joint_argument_correct":pred is not None and pred[1:]==ref[1:]})
    return ans

def heuristic_predictions(prompt):
    """Declared R3 cheap baseline replay: last event and stronger last active-file event."""
    header,history=prompt.split(";H=",1);history=history[:-3] # strip ;N=
    _,goal=header.split(";G=",1)
    files,variants=goal.split("/")
    primary,fallback=files
    events=history.split(";") if history else []
    def predict(h,key):
        if not h:return ("R",f"R:{key}.py\n")
        typ,k,*args=h[-1].split(":")
        if typ in ("e","m","x"):a="R"
        elif typ=="w":a="T"
        elif typ=="r":a="T" if args[-1] in variants else "W"
        elif typ=="t":a={"f":"W","p":"S","e":"T"}[args[-1]]
        else:raise ValueError("Unknown workflow event")
        path=f"{k}.py";rev=args[0] if args else "-1"
        if a=="R":return a,f"R:{path}\n"
        if a=="W":return a,f"W:{path}:{rev}:{variants[0]}\n"
        return a,f"{a}:{path}:{rev}\n"
    active=fallback if f"e:{primary}" in events else primary
    relevant=[event for event in events if event.split(":")[1]==active]
    return predict(events,primary),predict(relevant[-1:],active)

def matched_reference(rows):
    if not rows:return None
    scores=defaultdict(int)
    for r in rows:
        (la,le),(ra,re)=heuristic_predictions(r["prompt"])
        for k,x in (("last_event_action",la==r["action"]),("last_event_exact",le==r["completion"]),
                    ("last_relevant_action",ra==r["action"]),("last_relevant_exact",re==r["completion"])):
            scores[k]+=int(x)
    return {"n":len(rows),**{k:scores[k]/len(rows) for k in ("last_event_action","last_event_exact","last_relevant_action","last_relevant_exact")}}

def groups(r):
    motifs=r["motifs"];n=len(r["prompt"].encode())
    # context and prompt lengths reported separately; fixed byte bucket boundaries.
    bucket=f"{(n//64)*64}-{(n//64)*64+63}"
    return [("all","all"),("action",r["action"]),("motif_combination","+".join(motifs) or "base"),
            ("prompt_length_bytes",bucket),*(("motif",m) for m in (motifs or ["base"]))]

def accumulator():
    return {"n":0,"completion_tokens":0,"completion_nll_sum":0.,"action_nll_sum":0.,
            "unrestricted_correct":0,"constrained_correct":0,"action_in_allowed":0,
            "decoded_n":0,"grammar_valid":0,"exact_completion":0,"decoded_action_correct":0,
            "path_correct":0,"revision_applicable":0,"revision_correct":0,
            "value_applicable":0,"value_correct":0,"joint_argument_correct":0,
            "stops":defaultdict(int)}

def summarize(a):
    result=dict(a);result["stops"]=dict(a["stops"])
    result["completion_nll"]=a["completion_nll_sum"]/a["completion_tokens"] if a["completion_tokens"] else None
    result["action_nll"]=a["action_nll_sum"]/a["n"] if a["n"] else None
    for k in ("unrestricted_correct","constrained_correct","action_in_allowed"):
        result[k+"_rate"]=a[k]/a["n"] if a["n"] else None
    for k in ("grammar_valid","exact_completion","decoded_action_correct","path_correct","joint_argument_correct"):
        result[k+"_rate"]=a[k]/a["decoded_n"] if a["decoded_n"] else None
    for k in ("revision","value"):
        result[k+"_correct_rate"]=a[k+"_correct"]/a[k+"_applicable"] if a[k+"_applicable"] else None
    return result

def decode_indices(rows,count,seed):
    """Frozen label-stratified round-robin over action/motif strata; no model-dependent sampling."""
    if count is None or count>=len(rows):return list(range(len(rows)))
    if count<0:raise ValueError("decode_count")
    buckets=defaultdict(list)
    for i,r in enumerate(rows):buckets[(r["action"],tuple(r["motifs"]))].append(i)
    rng=random.Random(seed)
    for v in buckets.values():rng.shuffle(v)
    keys=sorted(buckets);rng.shuffle(keys);out=[]
    while len(out)<count:
        for k in keys:
            if buckets[k] and len(out)<count:out.append(buckets[k].pop())
    return sorted(out)

@torch.inference_mode()
def evaluate_dev(model,rows,context,batch_size=8,decode_count=None,decode_limit=TARGET_RESERVE,
                 decode_seed=31713,baseline=None,source=SOURCE):
    """Dev only, aggregate outputs. Teacher-forced scores every row; greedy optional fixed subset."""
    if source!=SOURCE or batch_size<1 or not 1<=decode_limit<=TARGET_RESERVE:raise ValueError("Explicit R3 route/batch/decode limit required")
    validate(rows,context,"dev")
    dev=device_of(model);prior=bool(getattr(model,"training",False));model.eval()
    agg=defaultdict(accumulator);by_decode=set(decode_indices(rows,decode_count,decode_seed))
    try:
        for start in range(0,len(rows),batch_size):
            subset=rows[start:start+batch_size]
            teacher=teacher_forced(model,subset,dev)
            ids=[j for j in range(len(subset)) if start+j in by_decode]
            d={j:q for j,q in zip(ids,greedy_completion(model,[subset[j] for j in ids],context,dev,decode_limit))} if ids else {}
            for j,(r,t) in enumerate(zip(subset,teacher)):
                for key in groups(r):
                    a=agg[key];a["n"]+=1
                    a["completion_tokens"]+=t["completion_tokens"]
                    a["completion_nll_sum"]+=t["completion_nll_sum"];a["action_nll_sum"]+=t["action_nll"]
                    for k in ("unrestricted_correct","constrained_correct","action_in_allowed"):a[k]+=int(t[k])
                    if j in d:
                        q=d[j];a["decoded_n"]+=1;a["stops"][q["decode_stop"]]+=1
                        for k in ("grammar_valid","exact_completion","decoded_action_correct","path_correct",
                                  "revision_applicable","revision_correct","value_applicable","value_correct","joint_argument_correct"):
                            a[k]+=int(q[k])
    finally:
        if prior:model.train()
    grouped={}
    for (kind,label),a in sorted(agg.items()):grouped.setdefault(kind,{})[label]=summarize(a)
    action=grouped["action"]
    all_stats=grouped.pop("all")["all"]
    all_stats["macro_constrained_action"]=statistics.mean(a["constrained_correct_rate"] for a in action.values())
    all_stats["macro_unrestricted_action"]=statistics.mean(a["unrestricted_correct_rate"] for a in action.values())
    matched=matched_reference([r for j,r in enumerate(rows) if j in by_decode])
    return {"schema":"workflow_r3_dev_v1","source":SOURCE,"split":"dev","context":context,
            "n":len(rows),"decoded_n":len(by_decode),"decode_limit":decode_limit,
            "decode_seed":decode_seed,"decode_selection":"all" if len(by_decode)==len(rows) else "fixed action/motif stratified",
            "overall":all_stats,"groups":grouped,"baseline_dev":baseline,"baseline_decode_subset":matched,
            "note":"Counts are aggregate only; no commands executed. Completion CE includes EOS, greedy exact includes newline and stops before EOS. Argument rates use parsed full generation and expected applicable denominators."}
