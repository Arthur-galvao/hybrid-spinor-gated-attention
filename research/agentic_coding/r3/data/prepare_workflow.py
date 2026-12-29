"""Generate balanced, compositional workflow next-action data with exact arguments."""
import json,random,hashlib,itertools
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from workflow import infer,encode_prompt,answer,parse_prompt,ACTIONS
ROOT=Path(__file__).resolve().parent
# Causal motifs are triggered by explicit observable events. Train/dev at most one;
# final at least two co-occurring, different schedules/cross-effects.
TRAIN_RECIPES=[(),("missing",),("stale",),("writefail",),("testfail",),("transient",),("overwrite",)]
FINAL_RECIPES=[("missing","stale"),("missing","testfail"),("stale","writefail"),
 ("stale","testfail"),("writefail","testfail"),("transient","overwrite"),
 ("missing","writefail","testfail"),("testfail","overwrite"),("stale","overwrite"),
 ("missing","transient","overwrite"),("writefail","overwrite")]
TARGET_RESERVED=24
def make_path(rng):
    return tuple(rng.sample("abcdefghijklmnopqrstuvwyz",3))
def distractor(rng,key,rev):
    return f"r:{key}:{rev}:{rng.choice('ABCDEFGHIJKLMNPQRSTUVWXYZ')}"
def simulate(rng,recipe):
    primary,fallback,other=make_path(rng)
    variants=tuple(rng.sample("ABCDGHJKLMNPRSTUVWXYZ",2))
    wrong=rng.choice([x for x in "EFIOQ" if x not in variants])
    h=[];fired=set();states=[]
    remote={primary:[1,wrong],fallback:[1,wrong]}
    def emit(event,motif=None):
        h.append(event)
        if motif:fired.add(motif)
        states.append((tuple(h),tuple(sorted(fired))))
    states.append((tuple(h),tuple()))
    for _ in range(40):
        act,path,*args=infer(primary,fallback,variants,h);k=path[0]
        rev,val=remote[k]
        if act=="R":
            if k==primary and "missing" in recipe and "missing" not in fired:
                emit(f"e:{k}","missing");continue
            emit(f"r:{k}:{rev}:{val}")
            if "stale" in recipe and "stale" not in fired:
                remote[k]=[rev+1,wrong]
                # External modification, then delayed old read. Latest known revision must win.
                emit(f"m:{k}:{rev+1}")
                emit(f"r:{k}:{rev}:{val}","stale")
        elif act=="W":
            expected,new=args
            if "writefail" in recipe and "writefail" not in fired:
                remote[k]=[rev+1,wrong]
                emit(f"x:{k}:{rev+1}","writefail");continue
            assert int(expected)==rev
            remote[k]=[rev+1,new];emit(f"w:{k}:{rev+1}:{new}")
        elif act=="T":
            assert int(args[0])==rev
            if "testfail" in recipe and "testfail" not in fired:
                emit(f"t:{k}:{rev}:f","testfail")
            elif "transient" in recipe and "transient" not in fired:
                emit(f"t:{k}:{rev}:e","transient")
            else:emit(f"t:{k}:{rev}:p")
        elif act=="S":
            if "overwrite" in recipe and "overwrite" not in fired:
                # Stale success after external overwrite must NOT imply task done.
                remote[k]=[rev+1,wrong]
                emit(f"m:{k}:{rev+1}")
                emit(f"t:{k}:{rev}:p","overwrite")
            else:break
    assert set(recipe)==fired
    # Only prefixes after *all* requested causal motifs actually observed.
    eligible=[]
    for hist,motifs in states:
        if set(motifs)==set(recipe):
            eligible.append(hist)
    return primary,fallback,other,variants,eligible

def example(rng,recipe,T,project,desired,split):
    p,f,d,v,histories=simulate(rng,recipe)
    histories=[h for h in histories if infer(p,f,v,h)[0]==desired]
    rng.shuffle(histories)
    for hist in histories:
        # Purely irrelevant other-file reads appended *before* next action.
        # Longer contexts permit longer key-value distractor chains.
        if T==128: noise_options=range(0,4)
        elif T==256: noise_options=range(5,15)
        else: noise_options=range(15,34)
        n=rng.choice(list(noise_options))
        noise=[distractor(rng,d,j+1) for j in range(n)]
        hh=list(hist)+noise
        prompt=encode_prompt(project,p,f,v,hh)
        # Fit *fixed* target budget independent of label (all targets <24 ASCII bytes).
        while len(prompt.encode())>T-2-TARGET_RESERVED and noise:
            noise.pop()
            hh=list(hist)+noise
            prompt=encode_prompt(project,p,f,v,hh)
        if len(prompt.encode())>T-2-TARGET_RESERVED:continue
        completion=answer(prompt)
        assert completion[0]==desired and len(completion.encode())<=TARGET_RESERVED
        return {"id":project,"project":project,"prompt":prompt,"completion":completion,
                "action":desired,"choices":list(ACTIONS),"motifs":list(recipe),
                "history_events":len(hh),"distractor_events":len(noise),
                "active_file":completion.split(":")[1].strip(),
                "split":split}
    return None

def generate(T,split,n,seed,excluded=None,excluded_projects=None):
    rng=random.Random(seed);wanted=[a for a in ACTIONS for _ in range(n//4)]
    rng.shuffle(wanted);recipes=FINAL_RECIPES if split=="final" else TRAIN_RECIPES
    out=[];seen=set() if excluded is None else set(excluded);projects=set() if excluded_projects is None else set(excluded_projects)
    for desired in wanted:
        for tries in range(300):
            recipe=rng.choice(recipes)
            project=f"p{rng.randrange(16**7):07x}"
            if project in projects:continue
            z=example(rng,recipe,T,project,desired,split)
            if z is None:continue
            _,p,f,v,h=parse_prompt(z["prompt"])
            # Exact complete task history/prompt stripped of synthetic project ID cannot duplicate.
            key=(p,f,v,tuple(h))
            if key in seen:continue
            seen.add(key);projects.add(project);out.append(z);break
        else:raise RuntimeError(f"failed balanced {split} context {T} {desired}")
    return out

def canonical(z):
    _,p,f,v,h=parse_prompt(z['prompt'])
    return p,f,v,tuple(h)

def last_event_baseline(prompt):
    _,p,f,v,h=parse_prompt(prompt)
    if not h:return "R"
    typ,key,*fields=h[-1].split(":")
    if typ in ("e","m","x"):return "R"
    if typ=="w":return "T"
    if typ=="r":return "T" if fields[-1] in v else "W"
    if typ=="t":return {"f":"W","p":"S","e":"T"}[fields[-1]]
    raise ValueError()

def last_event_exact(prompt):
    _,p,f,v,h=parse_prompt(prompt)
    if not h:return f"R:{p}.py\n"
    typ,key,*fields=h[-1].split(":")
    action=last_event_baseline(prompt)
    path=f"{key}.py"
    rev=fields[0] if fields else "-1"
    if action=="R":return f"R:{path}\n"
    if action=="W":return f"W:{path}:{rev}:{v[0]}\n"
    return f"{action}:{path}:{rev}\n"

def last_relevant_baseline(prompt):
    project,p,f,v,h=parse_prompt(prompt)
    # Stronger heuristic: choose fallback if any prior primary missing observation;
    # ignore other-file noise, but remember only the latest observation of active file.
    k=f if f"e:{p}" in h else p
    hh=[event for event in h if event.split(":")[1]==k]
    compact=encode_prompt(project,k,p if k==f else f,v,hh[-1:])
    return last_event_baseline(compact),last_event_exact(compact)

def metrics(rows):
    # Distinct exact target labels among examples ending in same visible event.
    groups=defaultdict(set)
    for z in rows:
        _,p,f,v,h=parse_prompt(z["prompt"])
        if h:groups[h[-1]].add(z["action"])
    ambiguous=sum(len(groups.get(parse_prompt(z["prompt"])[-1][-1],()))>1 for z in rows if parse_prompt(z["prompt"])[-1])
    return {"records":len(rows),"actions":dict(Counter(z["action"] for z in rows)),
     "recipe_counts":dict(Counter("+".join(z["motifs"]) or "base" for z in rows)),
     "oracle_exact":sum(answer(z["prompt"])==z["completion"] for z in rows)/len(rows),
     "last_event_action":sum(last_event_baseline(z["prompt"])==z["action"] for z in rows)/len(rows),
     "last_event_exact":sum(last_event_exact(z["prompt"])==z["completion"] for z in rows)/len(rows),
     "last_relevant_action":sum(last_relevant_baseline(z["prompt"])[0]==z["action"] for z in rows)/len(rows),
     "last_relevant_exact":sum(last_relevant_baseline(z["prompt"])[1]==z["completion"] for z in rows)/len(rows),
     "ambiguous_same_last_observation_fraction":ambiguous/len(rows),
     "max_prompt_bytes":max(len(z["prompt"].encode()) for z in rows),
     "mean_distractors":sum(z["distractor_events"] for z in rows)/len(rows)}
def main():
    stats={"vocab":260,"encoding":"UTF8 bytes 0-255, PAD256 BOS257 EOS258 SEP259",
       "target_reserve":TARGET_RESERVED,"train_recipes":[list(r) for r in TRAIN_RECIPES],
       "final_recipes":[list(r) for r in FINAL_RECIPES],"contexts":{}}
    all_canonical=set();all_projects=set()
    for T in (128,256,512):
        sets={}
        for k,n,seed in (("train",6000,38111),("dev",800,38112),("final",800,38113)):
            rows=generate(T,k,n,seed+T,all_canonical,all_projects)
            keys={canonical(z) for z in rows}
            assert not keys&all_canonical
            all_canonical.update(keys)
            projects={z['project'] for z in rows}
            assert not projects&all_projects
            all_projects.update(projects);sets[k]=rows
        project_seen=set();prompt_seen=set()
        for split,rows in sets.items():
            pp={z["project"] for z in rows};qq={z["prompt"] for z in rows}
            assert not pp&project_seen and not qq&prompt_seen
            project_seen|=pp;prompt_seen|=qq
            fn=ROOT/f"{split}_{T}.jsonl"
            fn.write_text("".join(json.dumps(z,sort_keys=True)+"\n" for z in rows))
            a=np.asarray([x for z in rows for x in [257,*(z["prompt"]+z["completion"]).encode(),258]],np.uint16)
            fn=ROOT/f"{split}_{T}.npy";np.save(fn,a)
            m=metrics(rows);m["tokens"]=len(a);m["sha256"]=hashlib.sha256(fn.read_bytes()).hexdigest()
            stats["contexts"].setdefault(str(T),{})[split]=m
        print(T,{k:(v["records"],v["last_event_action"]) for k,v in stats["contexts"][str(T)].items()},flush=True)
    (ROOT/"workflow_stats.json").write_text(json.dumps(stats,indent=2)+"\n")
if __name__=="__main__":main()
