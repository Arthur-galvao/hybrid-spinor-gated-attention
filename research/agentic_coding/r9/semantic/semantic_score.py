"""Aggregate-only safe semantic/code-span scoring for small byte LM.
Candidate selection is not free coding. Only provided safe evaluator may
interpret expression AST; this module never eval/exec or returns generated text.
"""
from __future__ import annotations
from collections import defaultdict
import hashlib,statistics
import numpy as np
import torch
import torch.nn.functional as F
V=260;BOS=257;EOS=258;PAD=256

def _device(model):
    return next(iter(model.parameters()),torch.empty(0)).device

def _tokens(prompt,candidate,context):
    prefix=[BOS,*prompt.encode("utf8")]
    suffix=list(candidate.encode("utf8"))
    if not suffix or len(prefix)+len(suffix)-1>context:
        raise ValueError("empty candidate or prompt+candidate exceeds fixed context")
    seq=prefix+suffix
    return seq[:-1],seq[1:],len(prefix)-1

@torch.inference_mode()
def conditional_mean_nll(model,prompt,candidates,context=128):
    """Teacher-forced mean NLL over every candidate's exact UTF8 bytes only.
    No candidate label/answer supplied to the logits, causal prefix dependence.
    Length normalization fixed for all candidates.
    """
    sequences=[_tokens(prompt,c,context) for c in candidates]
    n=max(len(x) for x,_,_ in sequences);device=_device(model)
    x=torch.full((len(sequences),n),PAD,dtype=torch.long,device=device);y=x.clone()
    masks=torch.zeros_like(x,dtype=torch.bool)
    for i,(a,b,start) in enumerate(sequences):
        x[i,:len(a)]=torch.tensor(a,device=device);y[i,:len(b)]=torch.tensor(b,device=device);masks[i,start:len(a)]=True
    z=model(x)
    if z.shape!=(*x.shape,V):raise ValueError("unexpected model logits")
    ce=F.cross_entropy(z.reshape(-1,V),y.reshape(-1),reduction="none").reshape_as(y)
    vals=[float(ce[i][masks[i]].double().mean()) for i in range(len(sequences))]
    if not all(np.isfinite(vals)):raise ValueError("nonfinite candidate scores")
    return vals

@torch.inference_mode()
def greedy_lines(model,prompts,context=128,limit=40,batch_size=8):
    """Bounded unconstrained byte decoding until LF/EOS. No output is executed,
    and callers must only retain aggregate metrics. Invalid specials/UTF8 return
    None, context overflow is explicit invalid, never silently truncate prefix.
    """
    device=_device(model);out=[]
    for offset in range(0,len(prompts),batch_size):
        prefix=[[BOS,*p.encode("utf8")] for p in prompts[offset:offset+batch_size]]
        gen=[[] for _ in prefix];done=[False]*len(prefix);valid=[True]*len(prefix)
        for _ in range(limit):
            active=[i for i in range(len(prefix)) if not done[i] and len(prefix[i])+len(gen[i])<=context]
            for i in range(len(prefix)):
                if not done[i] and len(prefix[i])+len(gen[i])>context:done[i]=True;valid[i]=False
            if not active:break
            seq=[prefix[i]+gen[i] for i in active];mx=max(map(len,seq))
            x=torch.full((len(seq),mx),PAD,dtype=torch.long,device=device)
            for j,s in enumerate(seq):x[j,:len(s)]=torch.tensor(s,dtype=torch.long,device=device)
            z=model(x)
            if z.shape!=(*x.shape,V):raise ValueError("unexpected decode logits")
            last=z[torch.arange(len(seq),device=device),torch.tensor([len(s)-1 for s in seq],device=device)]
            for i,token in zip(active,last.argmax(-1).tolist()):
                if token in (EOS,10):done[i]=True;continue
                if token>=256:done[i]=True;valid[i]=False;continue
                gen[i].append(token)
        for i,seq in enumerate(gen):
            # A nonterminated max-length decode is invalid, not silently clipped.
            if not done[i] or not valid[i]:out.append(None);continue
            try:out.append(bytes(seq).decode("utf8"))
            except UnicodeDecodeError:out.append(None)
    return out

def saturate(correct,n):
    if n==0:return "no_cases"
    if correct==0:return "floor_all_zero"
    if correct==n:return "ceiling_all_pass"
    return "non_saturated"

def summarize(records):
    """Input records contain only counts, never candidate/prompt/generated text."""
    result={}
    for tier,rows in records.items():
        n=len(rows);exact=sum(r["exact"] for r in rows);valid=sum(r["valid"] for r in rows)
        partial=statistics.mean(r["partial"] for r in rows)
        result[tier]={"n":n,"exact":exact,"exact_rate":exact/n,"valid":valid,"valid_rate":valid/n,
                      "mean_partial_hidden_case_fraction":partial,"saturation":saturate(exact,n)}
    return result

def _unpack(metric):
    """Strict safe interpreter outcome; no text retained in report."""
    if not isinstance(metric,dict) or not all(k in metric for k in ("passed","total","valid")):
        raise ValueError("unexpected safe evaluator schema")
    passed,total=int(metric["passed"]),int(metric["total"]);valid=bool(metric["valid"])
    if total<1 or not 0<=passed<=total or (not valid and passed):raise ValueError("invalid safe evaluator outcome")
    return {"valid":int(valid),"exact":int(valid and passed==total),"partial":passed/total}

def fixed_free_subset(rows,per_tier):
    if per_tier is None:return list(rows)
    if per_tier<1:raise ValueError("invalid fixed free subset")
    counts=defaultdict(int);out=[]
    for row in rows:
        tier=row["tier"]
        if counts[tier]<per_tier:out.append(row);counts[tier]+=1
    return out

@torch.inference_mode()
def expression_dev(model,rows,evaluate_candidate,context=128,decode_limit=40,do_free=True,free_per_tier=8):
    """Fixed dev-only row route; caller gate chooses split, no final reader here.
    All supplied alternatives audited for valid unique semantic pass before scoring.
    """
    model.eval();forced=defaultdict(list);free=defaultdict(list);chance=defaultdict(list);true_nll=defaultdict(list)
    for row in rows:
        tier=row["tier"];prompt=row["prompt"];cands=row["candidates"];correct=int(row["correct_index"])
        if len(cands)!=5 or len(set(cands))!=5 or not 0<=correct<5:raise ValueError("fixed five unique candidates required")
        metrics=[_unpack(evaluate_candidate(row,c)) for c in cands]
        if not all(q["valid"] for q in metrics) or [i for i,q in enumerate(metrics) if q["exact"]]!=[correct]:
            raise ValueError("semantic alternatives not uniquely correct")
        scores=conditional_mean_nll(model,prompt,cands,context)
        choice=min(range(5),key=lambda i:scores[i]);forced[tier].append(metrics[choice]);chance[tier].append(statistics.mean(q["partial"] for q in metrics));true_nll[tier].append(scores[correct])
    if do_free:
        free_rows=fixed_free_subset(rows,free_per_tier)
        generated=greedy_lines(model,[row["prompt"] for row in free_rows],context,decode_limit)
        for row,g in zip(free_rows,generated):
            free[row["tier"]].append({"valid":0,"exact":0,"partial":0.} if g is None else _unpack(evaluate_candidate(row,g)))
    return {"n":len(rows),"forced_selection":summarize(forced),"free_generation":summarize(free) if do_free else None,
            "uniform_chance_exact":.2,"uniform_chance_mean_partial_by_tier":{k:statistics.mean(v) for k,v in chance.items()},
            "true_candidate_conditional_mean_nll_by_tier":{k:statistics.mean(v) for k,v in true_nll.items()},"free_subset_policy":f"first {free_per_tier} per tier in fixed randomized generator order",
            "note":"Five-option conditional byte NLL ranking, semantic tests by bounded interpreter; no arbitrary execution. Free decode is separate, invalid/truncated parse counted failure; saturated exact tiers not rankable."}

@torch.inference_mode()
def code_span_dev(model,rows,context=128,decode_limit=40,do_free=True,free_per_tier=8):
    """Repository-disjoint true continuation ranking, no code execution;
    rows fixed by independent deterministic true/distractor sampling.
    """
    model.eval();by=defaultdict(list);free=defaultdict(list);chance=defaultdict(list);true_nll=defaultdict(list)
    for row in rows:
        tier=row["tier"];cands=row["candidates"];correct=int(row["correct_index"])
        if len(cands)!=5 or len(set(cands))!=5 or not 0<=correct<5:raise ValueError("fixed five span alternatives required")
        scores=conditional_mean_nll(model,row["prompt"],cands,context)
        picked=min(range(5),key=lambda i:scores[i]);truth=cands[correct].encode();pred=cands[picked].encode()
        matches=0
        for a,b in zip(truth,pred):
            if a!=b:break
            matches+=1
        by[tier].append({"valid":1,"exact":int(picked==correct),"partial":matches/len(truth)})
        chance[tier].append(.2);true_nll[tier].append(scores[correct])
    if do_free:
        free_rows=fixed_free_subset(rows,free_per_tier)
        generated=greedy_lines(model,[r["prompt"] for r in free_rows],context,decode_limit)
        for row,g in zip(free_rows,generated):
            truth=row["candidates"][int(row["correct_index"])].encode();p=g.encode() if g is not None else b""
            n=0
            for a,b in zip(truth,p):
                if a!=b:break
                n+=1
            free[row["tier"]].append({"valid":int(g is not None),"exact":int(g is not None and p==truth),"partial":n/len(truth)})
    return {"n":len(rows),"forced_selection":summarize(by),"free_generation":summarize(free) if do_free else None,
            "uniform_chance_exact":.2,"true_candidate_conditional_mean_nll_by_tier":{k:statistics.mean(v) for k,v in true_nll.items()},"free_subset_policy":f"first {free_per_tier} per tier in fixed randomized generator order","note":"Genuine repo-disjoint heldout code continuation ranking; not semantic execution. Partial is common-prefix byte fraction. No raw generated predictions logged."}
