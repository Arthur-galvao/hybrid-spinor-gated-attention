"""Reference policies for synthetic closed-loop repair; public rule only reads text."""
from __future__ import annotations
import random,re
from repair_env import Expr,apply,OPS,KS,FILE_RE,RepairEnv,Task

def parse_public(prompt:str):
    """Parse only public issue and actual chronological environment observations."""
    m=re.fullmatch(r"P=(p[0-9a-f]{7});files=([a-z.yp,]+);fix=(.*?);H=(.*);N=",prompt)
    if not m:raise ValueError("Invalid public prompt")
    project,inventory,spec,history=m.groups()
    files=inventory.split(",")
    if any(not re.fullmatch(FILE_RE,k) for k in files):raise ValueError("Invalid public inventory")
    requirements={}
    for entry in spec.split(";"):
        f,cases=entry.split(":",1)
        requirements[f]=tuple(tuple(map(int,c.split(">"))) for c in cases.split(","))
    events=history.split(";") if history else []
    known={}
    for event in events:
        typ,*parts=event.split(":")
        if typ=="R":
            f,op,k=parts;known[f]=Expr(op,int(k))
        elif typ=="W":
            f,field,value,ok=parts
            if f in known:
                old=known[f]
                known[f]=Expr(value,old.k) if field=="op" else Expr(old.op,int(value))
    return project,files,requirements,events,known

def solve_spec(cases):
    matches=[Expr(op,k) for op in OPS for k in KS if all(apply(Expr(op,k),x)==y for x,y in cases)]
    if len(matches)!=1:raise ValueError("Impossible or ambiguous public requirement")
    return matches[0]

def public_rule(prompt):
    """Finite public enumeration; no hidden cases, gold patch, private task or state access."""
    _,files,requirements,events,known=parse_public(prompt)
    for f,cases in requirements.items():
        goal=solve_spec(cases)
        if f not in known:return f"R:{f}\n"
        e=known[f]
        if e.op!=goal.op:return f"W:{f}:op:{goal.op}\n"
        if e.k!=goal.k:return f"W:{f}:k:{goal.k}\n"
    if events and events[-1].startswith(f"T:{sum(len(v) for v in requirements.values())}/{sum(len(v) for v in requirements.values())}:"):
        return "S:all\n"
    return "T:all\n"

def oracle_script(task:Task):
    """Privileged upper bound knows initial/target mapping, but actually executes finite DSL steps."""
    out=[]
    for f in task.targets:
        out.append(f"R:{f}\n")
        old=task.initial[f];goal=task.goals[f]
        if old.op!=goal.op:out.append(f"W:{f}:op:{goal.op}\n")
        if old.k!=goal.k:out.append(f"W:{f}:k:{goal.k}\n")
    out.extend(("T:all\n","S:all\n"))
    return out

def uniform_random(prompt,rng):
    _,files,_,_,_=parse_public(prompt)
    a=rng.choice("RWTS")
    if a=="R":return f"R:{rng.choice(files)}\n"
    if a=="W":
        f=rng.choice(files);field=rng.choice(("op","k"));value=rng.choice(OPS if field=="op" else KS)
        return f"W:{f}:{field}:{value}\n"
    return f"{a}:all\n"

def random_repair(prompt,rng):
    """Stronger random-edit baseline: read each target, randomize one field on an
    observed mismatch, test, retry up to budget, submit on passing public tests.
    No enumeration of desired expression."""
    _,files,requirements,events,known=parse_public(prompt)
    for f in requirements:
        if f not in known:return f"R:{f}\n"
    if events and events[-1].startswith("W:"):return "T:all\n"
    if events and events[-1].startswith("T:"):
        n=sum(len(v) for v in requirements.values())
        if events[-1].startswith(f"T:{n}/{n}:"):return "S:all\n"
    bad=[f for f,spec in requirements.items() if any(apply(known[f],x)!=y for x,y in spec)]
    if not bad:return "T:all\n"
    f=rng.choice(bad);e=known[f];field=rng.choice(("op","k"))
    choices=OPS if field=="op" else KS
    value=rng.choice([v for v in choices if v!=(e.op if field=="op" else e.k)])
    if len(events)>=10:return "S:all\n" # budget-aware submit, not hidden-score feedback
    return f"W:{f}:{field}:{value}\n"

def rollout(task:Task,policy,context_limit=512):
    env=RepairEnv(task);trace=[]
    for _ in range(env.max_steps):
        p=env.prompt()
        if len(p.encode("utf8"))+2+32>context_limit:
            env.abort_context();break
        command=policy(p)
        obs=env.step(command)
        trace.append({"prompt":p,"completion":command,"action":command[0] if command else "",
                      "observation":obs,"step":env.steps})
        if env.done:break
    assert env.done
    return trace,env.score()
