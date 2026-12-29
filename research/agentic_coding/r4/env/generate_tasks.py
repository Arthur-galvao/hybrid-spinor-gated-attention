"""Balanced synthetic task generation; data files are host-only evaluation inputs."""
from __future__ import annotations
from pathlib import Path
from collections import Counter
import hashlib,json,random
from dataclasses import asdict
from repair_env import Expr,Task,OPS,KS
ROOT=Path(__file__).resolve().parent
TRAIN_CATEGORIES=("op","k")
FINAL_CATEGORIES=("op+k","two_op","two_k","op_and_k")
def different(rng,seq,x):return rng.choice([a for a in seq if a!=x])
def make_task(rng,category,split,project):
    two=category.startswith("two_") or category=="op_and_k"
    n=2 if two else 1
    # Train/dev vary zero or one distractor; final combines composition with two.
    distractors=2 if split=="final" else rng.randrange(2)
    files=[k+".py" for k in rng.sample("abcdefghijklmnopqrstuvwyz",n+distractors)]
    targets=tuple(files[:n]);initial={};goals={}
    for i,f in enumerate(files):
        goal=Expr(rng.choice(OPS),rng.choice(KS));g=goal
        if f in targets:
            fields={"op":("op",),"k":("k",),"op+k":("op","k"),"two_op":("op",),
                    "two_k":("k",),"op_and_k":(("op",) if i==0 else ("k",))}[category]
            g=Expr(different(rng,OPS,goal.op) if "op" in fields else goal.op,
                   different(rng,KS,goal.k) if "k" in fields else goal.k)
        initial[f]=g;goals[f]=goal
    # Inventory order randomized; target ordering also randomized after bug role assignment.
    order=list(initial);rng.shuffle(order)
    targets=list(targets);rng.shuffle(targets)
    return Task(project,split,category,{k:initial[k] for k in order},{k:goals[k] for k in order},tuple(targets))

def canonical(task):
    return tuple(sorted((k,task.initial[k].op,task.initial[k].k,task.goals[k].op,task.goals[k].k,k in task.targets) for k in task.initial))

def generate(seed,split,n,seen,projects):
    cats=FINAL_CATEGORIES if split=="final" else TRAIN_CATEGORIES
    order=[cats[i%len(cats)] for i in range(n)];rng=random.Random(seed);rng.shuffle(order)
    out=[]
    for cat in order:
        for tries in range(1000):
            p=f"p{rng.randrange(16**7):07x}"
            if p in projects:continue
            task=make_task(rng,cat,split,p);key=canonical(task)
            if key in seen:continue
            seen.add(key);projects.add(p);out.append(task);break
        else:raise RuntimeError("Duplicate rejection exhausted")
    return out

def serialize(t):
    return {"project":t.project,"split":t.split,"category":t.category,
            "initial":{k:asdict(v) for k,v in t.initial.items()},
            "goals":{k:asdict(v) for k,v in t.goals.items()},"targets":list(t.targets)}

def deserialize(x):
    return Task(x["project"],x["split"],x["category"],
                {k:Expr(**v) for k,v in x["initial"].items()},
                {k:Expr(**v) for k,v in x["goals"].items()},tuple(x["targets"]))

def main():
    seen=set();projects=set();stats={"split_rule":"train/dev one faulty field; final composite faults (two fields or two target files) and two distractors","splits":{}}
    for split,n,seed in (("train",1600,40101),("dev",400,40102),("final",400,40103)):
        ts=generate(seed,split,n,seen,projects)
        f=ROOT/f"private_{split}_tasks.jsonl"
        f.write_text("".join(json.dumps(serialize(t))+"\n" for t in ts))
        stats["splits"][split]={"tasks":len(ts),"categories":dict(Counter(t.category for t in ts)),
          "target_ops":dict(Counter(t.goals[f].op for t in ts for f in t.targets)),
          "distractors":dict(Counter(len(t.initial)-len(t.targets) for t in ts)),
          "sha256":hashlib.sha256(f.read_bytes()).hexdigest()}
    (ROOT/"task_stats.json").write_text(json.dumps(stats,indent=2)+"\n")
    print(json.dumps(stats,indent=2))
if __name__=="__main__":main()
