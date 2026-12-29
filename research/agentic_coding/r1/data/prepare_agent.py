"""Generate tiny disjoint coding-tool next-action proxy (no imported or executed code)."""
from pathlib import Path
import numpy as np
import json, random, hashlib
ROOT=Path(__file__).resolve().parent
BOS,EOS=257,258
CHOICES="RWTS"
# No copied repository names, issue text, benchmark tasks, or execution. State is explicit.
# R=read current code, W=write intended edit, T=test changed code, S=stop after passed tests.
TASKS=("fix null case","fix index bug","fix bad sum","fix parse bug","fix key error","fix overflow",
       "fix path join","fix stale value","fix empty list","fix bad sort","fix duplicate","fix invalid flag")
STATUS=("code unseen","code read; bug remains","edit made; tests pending","edit made; tests passed")
TEMPLATES=(
    "Goal: {task}\nFile: {path}\nState: {status}\nTool(R/W/T/S): ",
    "Task {task}; file {path}; {status}.\nNext R/W/T/S: ",
    "Project {path}\nNeed: {task}\nProgress: {status}\nAction R/W/T/S: ",
    "File {path}; request {task}.\nNow: {status}\nChoose tool R/W/T/S: ",
)
def generate(n, split, seed):
    rng=random.Random(seed)
    out=[]
    order=[i%4 for i in range(n)]
    rng.shuffle(order)
    # Guaranteed disjoint identifier prefix; no reuse within split.
    for idx,k in enumerate(order):
        path=f"{split[0]}{idx:05x}/{rng.choice(('util','core','main','io','calc','ops'))}.py"
        task=rng.choice(TASKS)
        prompt=rng.choice(TEMPLATES).format(task=task,path=path,status=STATUS[k])
        action=CHOICES[k]
        # Distinct structured completion; classify action by exact next byte first.
        arg=path if k in (0,1) else ("pytest" if k==2 else "done")
        completion=f"{action}:{arg}\n"
        out.append(dict(id=f"{split}-{idx:05d}",prompt=prompt,completion=completion,action=action,choices=list(CHOICES),project=path.split("/")[0]))
    return out
def tok(rec):
    return [BOS,*rec["prompt"].encode("utf-8"),*rec["completion"].encode("utf-8"),EOS]
def write_np(records,name):
    values=np.asarray([x for r in records for x in tok(r)],dtype=np.uint16)
    p=ROOT/name; np.save(p,values)
    return {"records":len(records),"tokens":len(values),"sha256":hashlib.sha256(p.read_bytes()).hexdigest()}
def main():
    train,val=generate(12000,"train",834),generate(1200,"heldout",835)
    assert not {r["project"] for r in train}&{r["project"] for r in val}
    assert not {r["prompt"] for r in train}&{r["prompt"] for r in val}
    assert max(len(r["prompt"].encode()) for r in val)<128
    assert all(sum(r["action"]==a for r in val)==300 for a in CHOICES)
    stats={"type":"synthetic tool/state proxy, not real agentic coding benchmark",
           "encoding":{"bytes":"0..255","pad":256,"bos":257,"eos":258,"sep":259},
           "train":write_np(train,"agent_train.npy"),"val":write_np(val,"agent_val.npy"),
           "heldout_action_counts":{a:sum(r["action"]==a for r in val) for a in CHOICES},
           "heldout_max_prompt_bytes":max(len(r["prompt"].encode()) for r in val),
           "limitations":"Same task concepts and template distribution, disjoint project/path IDs and prompts. Action tied to explicit state; no multi-step execution, editing correctness, or generalization claim."}
    with (ROOT/"agent_eval.jsonl").open("w") as f:
        for row in val: f.write(json.dumps(row,sort_keys=True)+"\n")
    (ROOT/"agent_stats.json").write_text(json.dumps(stats,indent=2)+"\n")
    print(json.dumps(stats,indent=2))
if __name__=="__main__": main()
