"""Dev-only V260 causal greedy model adapter for the finite R4 host environment.
No actual code execution, training, dynamic imports, or final task access.
"""
from __future__ import annotations
from collections import Counter,defaultdict
from pathlib import Path
import hashlib,json,random
import numpy as np
import torch
from repair_env import RepairEnv,Task,parse_command,MAX_STEPS
from generate_tasks import deserialize
from policies import public_rule,oracle_script,uniform_random,random_repair,rollout

SOURCE="repair_r4"
PAD,BOS,EOS,V=256,257,258,260
COMMAND_RESERVE=32
INVALID_SENTINEL="INVALID"  # host-controlled, known invalid DSL string

def sha256(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def load_dev_tasks(data,source=SOURCE,split="dev"):
    if source!=SOURCE or split!="dev":raise ValueError("Explicit R4 dev route only")
    data=Path(data);p=data/"private_dev_tasks.jsonl"
    stats=json.loads((data/"task_stats.json").read_text())["splits"]["dev"]
    if sha256(p)!=stats["sha256"]:raise ValueError("Dev task source hash mismatch")
    tasks=[deserialize(json.loads(l)) for l in p.read_text().splitlines() if l]
    if len(tasks)!=stats["tasks"] or any(t.split!="dev" for t in tasks):
        raise ValueError("Dev task source split/count mismatch")
    if len({t.project for t in tasks})!=len(tasks):raise ValueError("Duplicate dev project")
    return tasks,{"private_dev_tasks.jsonl":sha256(p),"task_stats.json":sha256(data/"task_stats.json")}

def load_train_oracle(data,source=SOURCE):
    """Explicit train-only route; no Task/goal mappings or dev/final opened."""
    if source!=SOURCE:raise ValueError("Explicit R4 train route only")
    data=Path(data);f=data/"train_oracle.jsonl";a=data/"train_oracle.npy"
    stats=json.loads((data/"baseline_stats.json").read_text())["oracle_traces"]["train"]
    rows=[json.loads(l) for l in f.read_text().splitlines() if l]
    if len(rows)!=stats["records"] or len({r["id"] for r in rows})!=len(rows):
        raise ValueError("Train record count/ID mismatch")
    for r in rows:
        command=parse_command(r["completion"])
        if r.get("split")!="train" or command is None or command[0]!=r["action"] or r["choices"]!=list("RWTS"):
            raise ValueError("Invalid train target/split")
        if not r["prompt"].startswith("P="+r["project"]+";") or not r["prompt"].endswith(";N="):
            raise ValueError("Invalid prompt boundary")
        if len(r["prompt"].encode())+2+COMMAND_RESERVE>512 or len(r["completion"].encode())>COMMAND_RESERVE:
            raise ValueError("Context contract")
    reconstructed=np.asarray([v for r in rows for v in [BOS,*(r["prompt"]+r["completion"]).encode(),EOS]],np.uint16)
    if sha256(a)!=stats["array_sha256"] or not np.array_equal(reconstructed,np.load(a,allow_pickle=False)):
        raise ValueError("Train array integrity mismatch")
    return rows,{f.name:sha256(f),a.name:sha256(a),"baseline_stats.json":sha256(data/"baseline_stats.json")}

def device_of(model):
    try:return next(model.parameters()).device
    except (AttributeError,StopIteration):return torch.device("cpu")

def generate_dsl(model,prompt,context,max_tokens=COMMAND_RESERVE,device=None):
    """Greedy full-vocab bytes. Return command or safe invalid sentinel + stop reason.
    Fixed reserved output size independent of model output. No truncation, no execution.
    """
    if not 1<=max_tokens<=COMMAND_RESERVE:raise ValueError("Generation token cap")
    p=[BOS,*prompt.encode("utf8")]
    if len(p)+COMMAND_RESERVE+1>context:
        return None,"context_limit"
    device=device_of(model) if device is None else device
    out=[]
    for _ in range(max_tokens):
        ids=p+out
        if len(ids)>context:return None,"context_limit"
        x=torch.tensor([ids],dtype=torch.long,device=device)
        z=model(x)
        if tuple(z.shape)!=(1,len(ids),V) or not torch.isfinite(z[0,-1]).all():
            raise ValueError("Expected finite causal 260-vocabulary logits")
        tok=int(z[0,-1].argmax())
        if tok==EOS or tok==10:
            if tok==10:out.append(tok)
            try:s=bytes(out).decode("utf8")
            except UnicodeDecodeError:return INVALID_SENTINEL,"invalid_utf8"
            if parse_command(s) is None:return INVALID_SENTINEL,"malformed"
            return s,"newline" if tok==10 else "eos"
        if tok>=256:return INVALID_SENTINEL,"special_token"
        out.append(tok)
    # Reaching token limit with incomplete terminator is invalid; never execute prefix.
    return INVALID_SENTINEL,"token_limit"

def choose_cases(tasks,count,seed):
    if count is None or count>=len(tasks):return list(tasks)
    if not 1<=count<=len(tasks):raise ValueError("case count")
    groups=defaultdict(list)
    for t in tasks:groups[t.category].append(t)
    rng=random.Random(seed);keys=sorted(groups);rng.shuffle(keys)
    for q in groups.values():rng.shuffle(q)
    out=[]
    while len(out)<count:
        for k in keys:
            if groups[k] and len(out)<count:out.append(groups[k].pop())
    # Fixed order independent of model results; keep deterministic selection.
    return sorted(out,key=lambda t:t.project)

def reference_for_cases(tasks,context,seed,max_steps,max_tokens):
    """Same selected cases and same physical step/context budget, only deterministic policies."""
    all_scores=defaultdict(list)
    for i,t in enumerate(tasks):
        script=iter(oracle_script(t))
        policies={"privileged_oracle":lambda p:next(script,"S:all\n"),"public_rule":public_rule}
        r1=random.Random(seed+i*17+1);r2=random.Random(seed+i*17+2)
        policies["uniform_random"]=lambda p:uniform_random(p,r1)
        policies["random_repair"]=lambda p:random_repair(p,r2)
        for k,fn in policies.items():
            env=RepairEnv(t,max_steps=max_steps)
            while not env.done:
                p=env.prompt()
                if len(p.encode())+2+COMMAND_RESERVE>context:env.abort_context();break
                cmd=fn(p)
                env.step(cmd if len(cmd.encode("utf8"))<=max_tokens else INVALID_SENTINEL)
            all_scores[k].append((t.category,env.score()))
    return {k:group_scores(v) for k,v in all_scores.items()}

def summarize(scores):
    n=len(scores)
    return {"tasks":n,"submit_rate":sum(s["submitted"] for s in scores)/n,
        "hidden_pass_rate_at_submit":sum(s["hidden_pass"] for s in scores)/n,
        "hidden_pass_rate_conditional_submit":sum(s["hidden_pass"] for s in scores)/max(1,sum(s["submitted"] for s in scores)),
        "exact_patch_rate":sum(s["exact_patch"] for s in scores)/n,
        "mean_steps":sum(s["steps"] for s in scores)/n,
        "mean_invalid_commands":sum(s["invalid_commands"] for s in scores)/n,
        "mean_tests":sum(s["tests_run"] for s in scores)/n,
        "step_limit_rate":sum(s["terminal"]=="step_limit" for s in scores)/n,
        "context_limit_rate":sum(s["terminal"]=="context_limit" for s in scores)/n}

def group_scores(pairs):
    grouped=defaultdict(list)
    for category,s in pairs:grouped[category].append(s)
    return {"all":summarize([s for _,s in pairs]),
            "by_category":{k:summarize(v) for k,v in sorted(grouped.items())}}

@torch.inference_mode()
def evaluate_tasks(model,tasks,context=512,max_steps=MAX_STEPS,max_tokens=COMMAND_RESERVE,
                   case_count=None,case_seed=4617,baseline_seed=42017,source=SOURCE):
    """In-memory DEV-only evaluator; returns aggregate scores, no model strings."""
    if source!=SOURCE or not tasks or any(t.split!="dev" for t in tasks):
        raise ValueError("Dev tasks only")
    if context<1 or not 1<=max_steps<=MAX_STEPS or not 1<=max_tokens<=COMMAND_RESERVE:
        raise ValueError("Invalid limits")
    if len({t.project for t in tasks})!=len(tasks):raise ValueError("Duplicate dev tasks")
    selected=choose_cases(tasks,case_count,case_seed)
    scores=[];decode=Counter();decode_by_category=defaultdict(Counter)
    device=device_of(model);old=bool(getattr(model,"training",False));model.eval()
    try:
        for task in selected:
            env=RepairEnv(task,max_steps=max_steps)
            while not env.done:
                prompt=env.prompt()
                cmd,reason=generate_dsl(model,prompt,context,max_tokens,device)
                counts=decode_by_category[task.category]
                decode[reason]+=1;counts[reason]+=1
                if cmd is None:env.abort_context();break
                # Model string enters strict finite parser only; malformed already replaced by sentinel.
                parsed=parse_command(cmd)
                decode["attempted"]+=1;counts["attempted"]+=1
                if parsed is not None:
                    decode["syntactic_valid"]+=1;counts["syntactic_valid"]+=1
                env.step(cmd)
            scores.append((task.category,env.score()))
    finally:
        if old:model.train()
    def decode_summary(c):
        n=c["attempted"]
        return {"counts":dict(c),"attempted":n,
                "terminated_valid_command_rate":c["syntactic_valid"]/n if n else None,
                "token_limit_rate":c["token_limit"]/n if n else None,
                "invalid_generation_rate":(n-c["syntactic_valid"])/n if n else None}
    baseline=reference_for_cases(selected,context,baseline_seed,max_steps,max_tokens)
    return {"schema":"repair_r4_dev_v1","source":SOURCE,"split":"dev","tasks":len(selected),
            "limits":{"context":context,"steps":max_steps,"tokens_per_command":max_tokens,
                      "fixed_context_reserve":COMMAND_RESERVE},
            "selection":{"case_count":case_count,"case_seed":case_seed,"baseline_seed":baseline_seed,
                         "method":"all" if len(selected)==len(tasks) else "fixed category-stratified"},
            "model":group_scores(scores),
            "generation":{"overall":decode_summary(decode),"by_category":{k:decode_summary(v) for k,v in sorted(decode_by_category.items())}},
            "baseline_same_cases":baseline,
            "note":"Hidden tests run only at S; failures without submit count as zero task success. Generated strings parsed by finite host DSL only; aggregate output, no prompts, task IDs or commands."}

def evaluate_dev(model,data,**kwargs):
    tasks,source_hashes=load_dev_tasks(data,kwargs.get("source",SOURCE))
    report=evaluate_tasks(model,tasks,**kwargs)
    report["source_hashes"]=source_hashes
    return report
