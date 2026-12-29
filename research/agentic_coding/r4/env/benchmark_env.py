"""Generate train/dev public-rule traces and aggregate baseline rollouts. No model training."""
import hashlib,json,random
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from repair_env import *
from policies import *
from generate_tasks import deserialize
ROOT=Path(__file__).resolve().parent
BOS,EOS=257,258

def load_host_tasks(split):
    if split not in ("train","dev","final"):raise ValueError("split")
    p=ROOT/f"private_{split}_tasks.jsonl"
    # Host-only: private initial/goal mapping is never returned to an agent policy.
    return [deserialize(json.loads(l)) for l in p.read_text().splitlines()]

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

def aggregate(task_scores):
    groups=defaultdict(list)
    for task,s in task_scores:
        groups[task.category].append(s)
    return {"all":summarize([s for _,s in task_scores]),
            "by_category":{k:summarize(v) for k,v in sorted(groups.items())}}

def main():
    stats={"method":"Synthetic closed-loop DSL; case pass checked at submit, no code execution or model scoring.",
           "public_inputs":list(PUBLIC_X),"hidden_test_count_per_file":len(HIDDEN_X),
           "split_evaluation":{},"oracle_traces":{}}
    for split in ("train","dev","final"):
        tasks=load_host_tasks(split);traces=[];runs=defaultdict(list)
        for i,task in enumerate(tasks):
            privileged=iter(oracle_script(task));_,s=rollout(task,lambda p: next(privileged))
            runs["privileged_oracle"].append((task,s))
            tt,s=rollout(task,public_rule);runs["public_rule"].append((task,s))
            # Predetermined baselines; final task/trace details not published or used for tuning.
            for name,fn,j in (("uniform_random",uniform_random,1),("random_repair",random_repair,2)):
                rng=random.Random(400000+i*17+j)
                _,bs=rollout(task,lambda p:fn(p,rng));runs[name].append((task,bs))
            if split in ("train","dev"):
                for z in tt:
                    # Supervised prefix/next command; observations only when already in prefix.
                    # No newly observed response or private target exposed as an input.
                    traces.append({"id":task.project+f"-{z['step']}","project":task.project,
                                   "prompt":z["prompt"],"completion":z["completion"],"action":z["action"],
                                   "choices":list("RWTS"),"step":z["step"],"category":task.category,"split":split})
        stats["split_evaluation"][split]={k:aggregate(v) for k,v in runs.items()}
        if split in ("train","dev"):
            # fixed reserve 32 command bytes for future generation; context 512 only.
            assert all(len(r["prompt"].encode())+2+32<=512 and len(r["completion"].encode())<=32 for r in traces)
            f=ROOT/f"{split}_oracle.jsonl";f.write_text("".join(json.dumps(z,sort_keys=True)+"\n" for z in traces))
            tok=np.asarray([b for r in traces for b in [BOS,*(r["prompt"]+r["completion"]).encode(),EOS]],np.uint16)
            g=ROOT/f"{split}_oracle.npy";np.save(g,tok)
            stats["oracle_traces"][split]={"records":len(traces),"tokens":len(tok),
                  "actions":dict(Counter(r["action"] for r in traces)),
                  "max_prompt_bytes":max(len(r["prompt"].encode()) for r in traces),
                  "array_sha256":hashlib.sha256(g.read_bytes()).hexdigest()}
        print(split,{k:v["all"]["hidden_pass_rate_at_submit"] for k,v in stats["split_evaluation"][split].items()},flush=True)
    (ROOT/"baseline_stats.json").write_text(json.dumps(stats,indent=2)+"\n")
if __name__=="__main__":main()
