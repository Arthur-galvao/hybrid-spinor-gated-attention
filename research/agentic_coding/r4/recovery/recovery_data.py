"""R4 train-only recovery curriculum, separate from frozen successful-only source.
No model training; no dev/final task/trace readers; novice events safely simulated.
"""
from __future__ import annotations
from pathlib import Path
from collections import Counter,defaultdict
import hashlib,json,random,sys
import numpy as np
ROOT=Path(__file__).resolve().parent
ENV=ROOT.parent/"env"
sys.path.insert(0,str(ENV))
from repair_env import RepairEnv,Task,OPS,KS,Expr,parse_command
from generate_tasks import deserialize
from policies import parse_public,public_rule,solve_spec
from model_eval import load_train_oracle,SOURCE as CLEAN_SOURCE

SOURCE="repair_r4_recovery"
SCENARIOS=("invalid_read","wrong_edit_failed_test","invalid_write_failed_test")
RECORDS_PER_ACTION_CATEGORY=800
CONTEXT=256
RESERVE=32
BOS,EOS=257,258

def sha256(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load_existing_train(env=ENV):
    """Only explicit train task/trace paths, preserving frozen source SHA."""
    env=Path(env)
    p=env/"private_train_tasks.jsonl";stats=json.loads((env/"task_stats.json").read_text())["splits"]["train"]
    if sha256(p)!=stats["sha256"]:raise ValueError("Train task source drift")
    tasks=[deserialize(json.loads(l)) for l in p.read_text().splitlines() if l]
    if len(tasks)!=1600 or len(tasks)!=stats["tasks"] or any(t.split!="train" for t in tasks):
        raise ValueError("Train-only task contract")
    clean,hashes=load_train_oracle(env,source=CLEAN_SOURCE)
    if len(clean)!=6400 or {r["project"] for r in clean}!={t.project for t in tasks}:
        raise ValueError("Clean train/project mismatch")
    if len({t.project for t in tasks})!=len(tasks):raise ValueError("Duplicate train task")
    hashes.update({"private_train_tasks.jsonl":sha256(p),"task_stats.json":sha256(env/"task_stats.json")})
    return tasks,clean,hashes

def rng_for(project,scenario):
    n=int.from_bytes(hashlib.sha256((project+":"+scenario+":recovery-r1").encode()).digest()[:8],"little")
    return random.Random(n)

def novice_prefix(env,scenario,rng):
    """Induce visible errors. Commands are safe finite host calls ONLY, never labels.
    Do not access private task/goal/initial state; derive choices from public text.
    """
    _,files,requirements,_,known=parse_public(env.prompt())
    if len(requirements)!=1 or known:raise ValueError("Expected untouched single-target train task")
    f=next(iter(requirements));missing=rng.choice([k+".py" for k in "abcdefghijklmnopqrstuvwyz" if k+".py" not in files])
    if scenario=="invalid_read":
        c=f"R:{missing}\n";obs=env.step(c)
        assert obs==f"E:path:{missing}"
    elif scenario=="invalid_write_failed_test":
        obs=env.step(f"W:{missing}:op:ADD\n")
        assert obs==f"E:path:{missing}"
        obs=env.step("T:all\n")
        assert obs.startswith("T:") and not obs.startswith("T:3/3:")
    elif scenario=="wrong_edit_failed_test":
        # Read first to learn current expression, solve public requirement only.
        obs=env.step(f"R:{f}\n")
        _,_,req,_,state=parse_public(env.prompt())
        before=state[f];desired=solve_spec(req[f])
        diffs=("op" if before.op!=desired.op else "", "k" if before.k!=desired.k else "")
        fields=[x for x in diffs if x]
        if len(fields)!=1:raise ValueError("Original train task must have one faulty field")
        field=fields[0];domain=OPS if field=="op" else KS
        current=before.op if field=="op" else before.k
        target=desired.op if field=="op" else desired.k
        value=rng.choice([x for x in domain if x not in (current,target)])
        obs=env.step(f"W:{f}:{field}:{value}\n")
        assert obs.startswith("W:") and obs.endswith(":ok")
        obs=env.step("T:all\n")
        assert obs.startswith("T:") and not obs.startswith("T:3/3:")
    else:raise ValueError("Unknown novice scenario")

def assert_safe_teacher(prompt,cmd):
    """Teacher command legality and submit contract independent of private Task."""
    _,files,requirements,events,known=parse_public(prompt)
    parsed=parse_command(cmd)
    if parsed is None:raise ValueError("Invalid teacher command")
    if parsed[0] in ("R","W") and parsed[1] not in files:raise ValueError("Teacher path absent")
    if cmd!=public_rule(prompt):raise ValueError("Teacher not based on public policy")
    if parsed[0]=="S":
        target_count=sum(len(spec) for spec in requirements.values())
        if not events or not events[-1].startswith(f"T:{target_count}/{target_count}:"):
            raise ValueError("Premature submit without visible passing public test")
        if any(f not in known or known[f]!=solve_spec(spec) for f,spec in requirements.items()):
            raise ValueError("Submit without observed correct required state")
    return parsed[0]

def recovery_rollout(task,scenario):
    if task.split!="train" or scenario not in SCENARIOS:raise ValueError("Train-only recovery route")
    env=RepairEnv(task);novice_prefix(env,scenario,rng_for(task.project,scenario));records=[]
    novice_steps=env.steps
    while not env.done:
        p=env.prompt();cmd=public_rule(p);act=assert_safe_teacher(p,cmd)
        # Only pre-action prefix and legal teacher command, never future observation.
        r={"id":f"{task.project}-recover-{scenario}-{env.steps+1}","project":task.project,
           "prompt":p,"completion":cmd,"action":act,"choices":list("RWTS"),"step":env.steps+1,
           "category":task.category,"split":"train","record_type":"recovery","scenario":scenario,
           "novice_steps":novice_steps}
        records.append(r);env.step(cmd)
    score=env.score()
    if not score["submitted"] or not score["hidden_pass"] or not score["exact_patch"]:
        raise ValueError("Public recovery teacher failed on train task")
    return records

def fits(row,context=CONTEXT):
    return len(row["prompt"].encode())+2+RESERVE<=context and len(row["completion"].encode())<=RESERVE

def select_recovery(pool):
    """Exact 800 per action/category, uniform across available novice scenarios."""
    selected=[];rng=random.Random(41177)
    buckets=defaultdict(list)
    for r in pool:buckets[(r["action"],r["category"],r["scenario"])].append(r)
    for a in "RWTS":
        for cat in ("op","k"):
            scenarios=[s for s in SCENARIOS if (a,cat,s) in buckets]
            if not scenarios:raise ValueError("No scenario candidates")
            for i,s in enumerate(scenarios):
                quota=RECORDS_PER_ACTION_CATEGORY//len(scenarios)+(i<RECORDS_PER_ACTION_CATEGORY%len(scenarios))
                rows=buckets[(a,cat,s)]
                if len(rows)<quota:raise ValueError(f"Insufficient recovery bucket {a},{cat},{s}")
                # Stable enumeration from source file and deterministic shuffle.
                rr=list(rows);rng.shuffle(rr);selected.extend(rr[:quota])
    return selected

def generate(env=ENV,out=ROOT):
    tasks,clean,source_hashes=load_existing_train(env);pool=[];excluded=Counter()
    for t in tasks:
        for scenario in SCENARIOS:
            for r in recovery_rollout(t,scenario):
                if fits(r):pool.append(r)
                else:excluded[f"{r['scenario']}:{r['action']}"]+=1
    # Whole record context test; no truncation. Quotas applied only after exclusion.
    selected=select_recovery(pool)
    clean_aug=[dict(r,record_type="clean",scenario="none",novice_steps=0) for r in clean]
    if not all(fits(r) for r in clean_aug):raise ValueError("Frozen clean does not fit T256 reserve")
    rows=clean_aug+selected
    # Stable shuffle prevents mixture ordering cue; record metadata not model inputs.
    random.Random(41178).shuffle(rows)
    assert len(selected)==len(clean_aug)==6400
    assert len({r["id"] for r in rows})==len(rows)
    assert len({(r["prompt"],r["completion"]) for r in rows})==len(rows)
    assert Counter((r["record_type"],r["action"],r["category"]) for r in rows)==Counter({
        (kind,a,k):800 for kind in ("clean","recovery") for a in "RWTS" for k in ("op","k")})
    out=Path(out);out.mkdir(parents=True,exist_ok=True);f=out/"train_recovery_mix.jsonl"
    f.write_text("".join(json.dumps(r,sort_keys=True)+"\n" for r in rows))
    tok=np.asarray([v for r in rows for v in [BOS,*(r["prompt"]+r["completion"]).encode(),EOS]],np.uint16)
    a=out/"train_recovery_mix.npy";np.save(a,tok)
    stats={"source":SOURCE,"origin":"repair_r4 existing train only; no dev/final task/trace opened",
           "source_hashes":source_hashes,"context":CONTEXT,"fixed_target_reserve":RESERVE,
           "train_tasks":len(tasks),"candidate_recovery_pool":len(pool),"context_filtered_records":dict(excluded),
           "records":len(rows),"record_type_counts":dict(Counter(r["record_type"] for r in rows)),
           "actions":dict(Counter(r["action"] for r in rows)),
           "category_counts":dict(Counter(r["category"] for r in rows)),
           "scenario_counts":dict(Counter(r["scenario"] for r in selected)),
           "scenario_action_counts":{f"{s}:{a}":n for (s,a),n in sorted(Counter((r["scenario"],r["action"]) for r in selected).items())},
           "record_type_action_category":{f"{t}:{a}:{c}":n for (t,a,c),n in sorted(Counter((r["record_type"],r["action"],r["category"]) for r in rows).items())},
           "max_prompt_bytes":max(len(r["prompt"].encode()) for r in rows),
           "max_recovery_prompt_bytes":max(len(r["prompt"].encode()) for r in selected),
           "tokens":len(tok),"array_sha256":sha256(a),"jsonl_sha256":sha256(f),
           "note":"Novice invalid path/wrong edit/failed test events only in prior observations. Teacher public rule, no hidden/gold input. Successful clean and recovery records exactly 50/50; matching sampler/training schedule required for future compare. No training performed."}
    (out/"recovery_stats.json").write_text(json.dumps(stats,indent=2)+"\n")
    return stats

def load_recovery_train(data=ROOT,source=SOURCE):
    """Explicit future train route; no dev/final paths or Task private mapping."""
    if source!=SOURCE:raise ValueError("Explicit recovery train source required")
    data=Path(data);f=data/"train_recovery_mix.jsonl";a=data/"train_recovery_mix.npy"
    stats=json.loads((data/"recovery_stats.json").read_text())
    if stats["source"]!=SOURCE or stats["jsonl_sha256"]!=sha256(f) or stats["array_sha256"]!=sha256(a):
        raise ValueError("Recovery data hash mismatch")
    rows=[json.loads(l) for l in f.read_text().splitlines() if l]
    if len(rows)!=stats["records"] or len({r["id"] for r in rows})!=len(rows):
        raise ValueError("Recovery record count/ID")
    for r in rows:
        if r["split"]!="train" or not fits(r) or r["choices"]!=list("RWTS") or r["record_type"] not in ("clean","recovery"):
            raise ValueError("Recovery train route/context contract")
        if assert_safe_teacher(r["prompt"],r["completion"])!=r["action"]:raise ValueError("Action mismatch")
    reconstructed=np.asarray([v for r in rows for v in [BOS,*(r["prompt"]+r["completion"]).encode(),EOS]],np.uint16)
    if not np.array_equal(reconstructed,np.load(a,allow_pickle=False)):raise ValueError("Array/record mismatch")
    return rows,{f.name:sha256(f),a.name:sha256(a),"recovery_stats.json":sha256(data/"recovery_stats.json")}

if __name__=="__main__":print(json.dumps(generate(),indent=2))
