"""R2 synthetic teacher-forced next-action proxy distinct from R1, with blind template shift."""
import json,random,hashlib
from pathlib import Path
from collections import Counter
import numpy as np
ROOT=Path(__file__).resolve().parent
TRAIN_TASKS=("timezone format","missing annotation","wrong checksum","retry timer","decimal rounding","bad join key","stale cursor","unicode width","missing footer","case folding")
# Blind concept names and prompt grammar independently held out from train/dev.
FINAL_TASKS=("wrong MIME type","wrong CSS unit","missing nonce","bad alias","header escaping","off-by-day","incorrect sort key","wrong MIME boundary")
STATES=(
    ("0","0","0","0"), # seen, changed, tested, pass
    ("1","0","0","0"),
    ("1","1","0","0"),
    ("1","1","1","1"),
)
TRAIN_TEMPLATES=(
    "Repair {task} in {path}.\nSeen={seen}; changed={changed}; tested={tested}; pass={passed}.\nA:",
    "{path} | {task}\nseen:{seen} changed:{changed} tested:{tested} pass:{passed}\nNext:",
    "Work: {task}\nFile={path}\nStatus(seen changed tested pass): {seen}{changed}{tested}{passed}\nA:",
)
FINAL_TEMPLATES=(
    "Issue: {task}\nLocation: {path}\nProgress: seen {seen}, changed {changed}, tested {tested}, pass {passed}\nA:",
    "{task}. Target {path}.\nObserved flags: seen={seen} changed={changed} tested={tested} pass={passed}.\nNext:",
)
def make(n,split,seed):
    rng=random.Random(seed);order=[i%4 for i in range(n)];rng.shuffle(order)
    final=split=="final";tasks=FINAL_TASKS if final else TRAIN_TASKS
    templates=FINAL_TEMPLATES if final else TRAIN_TEMPLATES
    out=[]
    for i,k in enumerate(order):
        path=f"{split[0]}{i:05x}/{rng.choice(('api','fmt','cfg','net','buf','tbl'))}.py"
        seen,changed,tested,passed=STATES[k];act="RWTS"[k]
        task=rng.choice(tasks)
        prompt=rng.choice(templates).format(task=task,path=path,seen=seen,changed=changed,tested=tested,passed=passed)
        target=f"{act}:{path if k in (0,1) else ('pytest' if k==2 else 'done')}\n"
        # Identical structure to R1 metric, disjoint task vocabulary and final grammar.
        assert len(prompt.encode())+1<=128
        out.append({"id":f"r2-{split}-{i}","project":path.split("/")[0],"prompt":prompt,
                    "completion":target,"action":act,"choices":list("RWTS")})
    return out
def main():
    rows={x:make(n,x,seed) for x,n,seed in (("train",10000,9274),("dev",1000,9275),("final",1000,9276))}
    stats={"type":"synthetic binary workflow-state next-action proxy; not actual coding","final_locked":True,
           "final_shift":"distinct task concepts and template grammar, same four underlying transition rules; train/dev share grammar, projects disjoint","splits":{}}
    seen_projects=set();seen_prompts=set()
    for split,rr in rows.items():
        p={r["project"] for r in rr};q={r["prompt"] for r in rr}
        assert not p&seen_projects and not q&seen_prompts
        seen_projects|=p;seen_prompts|=q
        # Train and dev output. Final local-only file; evaluation once after model frozen.
        f=ROOT/f"proxy_{split}.jsonl";f.write_text("".join(json.dumps(r,sort_keys=True)+"\n" for r in rr))
        a=np.asarray([t for r in rr for t in [257,*(r["prompt"]+r["completion"]).encode(),258]],np.uint16)
        f=ROOT/f"proxy_{split}.npy";np.save(f,a)
        stats["splits"][split]={"records":len(rr),"tokens":len(a),"sha256":hashlib.sha256(f.read_bytes()).hexdigest(),"action_counts":dict(Counter(r["action"] for r in rr)),"max_prompt_bytes":max(len(r["prompt"].encode()) for r in rr)}
    (ROOT/"proxy_stats.json").write_text(json.dumps(stats,indent=2)+"\n");print(json.dumps(stats,indent=2))
if __name__=="__main__":main()
