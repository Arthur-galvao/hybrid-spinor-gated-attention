"""Compact teacher-forced examples derived from real repair trajectories, never executed."""
import re,json,hashlib,random
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
ROOT=Path(__file__).resolve().parent
BOS,EOS=257,258
CHOICES="RWT SO".replace(" ","")
PERMISSIVE={"MIT","Apache-2.0","BSD-2-Clause","BSD-3-Clause","ISC","Unlicense","0BSD","Zlib","PSF-2.0"}
BENCH=re.compile(r"humaneval|human_eval|mbpp|swe[_-]bench|livecodebench|codewars|leetcode|projecteuler",re.I)
def safe_text(s):
    s=str(s or "")
    # Minimal credential/email obfuscation; not a comprehensive redaction or safety guarantee.
    s=re.sub(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}","[email]",s)
    s=re.sub(r"(?i)(?:sk-[a-zA-Z0-9_-]{16,}|gh[pousr]_[a-zA-Z0-9]{16,}|AKIA[A-Z0-9]{16})","[token]",s)
    return re.sub(r"\s+"," ",s).strip()
def clip(s,n,tail=False):
    b=safe_text(s).encode()
    return (b[-n:] if tail else b[:n]).decode("utf8","ignore") if n>0 else ""
def action(command):
    """Conservative observable shell-text classifier, never runs nor interprets commands."""
    x=command.lower()
    if "complete_task_and_submit_final_output" in x:return "S"
    write=bool(re.search(r"\b(?:apply_patch|tee|touch|mkdir|rm|mv|cp)\b|\bsed\s+[^\n;]*-i\b|(?<![<=>])>(?![=>])|\.write_(?:text|bytes)\s*\(|\.write\(",x))
    test=bool(re.search(r"\b(?:pytest|unittest|tox|nox)\b|\b(?:npm|pnpm|yarn)\s+(?:run\s+)?test\b|\bmake\s+test\b|\b(?:cargo|go)\s+test\b",x))
    read=bool(re.search(r"\b(?:cat|ls|pwd|find|grep|rg|head|tail|nl|which|file)\b|\bgit\s+(?:diff|show|status|log)\b|\bsed\s+[^\n;]*-n\b",x))
    if write and test:return "O"
    if write:return "W"
    if test:return "T"
    if read:return "R"
    return "O" # ambiguous, unclassified, python execution, setup etc
def issue_text(u):
    m=re.search(r"<pr_description>(.*?)</pr_description>",u,re.S|re.I)
    return (m.group(1) if m else u).replace("Consider the following PR description:","").strip()
def user_issue(messages):
    # Dedup key only: first observed user text, never used directly to form earlier prompts.
    return issue_text(next((m.get("content") or "" for m in messages if m["role"]=="user"),""))
def call_command(c):
    f=c.get("function") or {}
    if f.get("name")!="bash":return None
    try:
        x=json.loads(f.get("arguments") or "{}")
        return x["command"] if isinstance(x.get("command"),str) else None
    except (TypeError,ValueError,KeyError):return None
def records(row,T):
    msgs=row["messages"]; issue=None
    # Prompt only contains earlier messages; tool output linked to real call id.
    # Actual new call id is metadata, not predicted (often arbitrary).
    history=[]; call_map={}
    labels=Counter()
    for m in msgs:
        role=m.get("role")
        if role=="user":
            # Use only the first user message if it was already observed.
            if issue is None:issue=issue_text(m.get("content") or "")
        elif role=="tool":
            cid=m.get("tool_call_id") or "missing"
            if cid not in call_map:continue # orphan tool observations excluded
            history.append(("O",cid,clip(m.get("content"),128,tail=True)))
        elif role=="assistant":
            if issue is None:continue # no prior user/task; never peek ahead
            pending=[]
            for c in m.get("tool_calls") or []:
                cmd=call_command(c)
                if cmd is None or not cmd.strip():continue
                cid=c.get("id") or "missing"
                act=action(cmd);labels[act]+=1
                # Prefix includes role, prior actual call ID, prior command or observation snippet.
                # At each T, issue and tail history are compressed with deterministic byte budgets.
                # Truncate current target command separately; structural, not full command exactness.
                cmd_budget=min(40,T//4)
                target=f"{act}:bash:{clip(cmd,cmd_budget)}\n"
                # Fixed reserved target budget independent of ground truth length/class.
                max_prompt=T-2-len("R:bash:\n".encode())-cmd_budget
                hbudget=max_prompt//2
                task=clip(issue,max_prompt-hbudget-18)
                past=[]
                for kind,prev_id,text in reversed(history):
                    entry=f"{kind}[{prev_id}]:{text}\n"
                    if len(entry.encode())>hbudget:
                        idprefix=f"{kind}[{prev_id}]:"
                        avail=hbudget-len(idprefix.encode())-1
                        if avail<0:continue
                        entry=idprefix+clip(text,avail,tail=True)+"\n"
                    hbudget-=len(entry.encode());past.append(entry)
                    if hbudget<8:break
                prefix=f"U:{task}\n"+"".join(reversed(past))+"A:"
                if len((prefix+target).encode())+2>T:raise ValueError("Budget failure")
                yield {"trajectory_id":row["trajectory_id"],"repository":row["repository"],"call_id":cid,
                       "prompt":prefix,"completion":target,"action":act,"choices":list(CHOICES)}
                # Sibling calls in same assistant message are not made visible to one another.
                pending.append((cid,act,clip(cmd,128)))
            for cid,act,text in pending:
                call_map[cid]=act;history.append(("A",cid,text))
def main():
    license_data=json.loads((ROOT/"license_allowlist.json").read_text())
    rows=[json.loads(l) for p in sorted(ROOT.glob("raw_group_*.jsonl")) for l in p.open()]
    rng=random.Random(20261229);rng.shuffle(rows)
    seen=set();issues=set();selected=defaultdict(list);reject=Counter()
    for row in rows:
        repo=row["repository"];tid=row["trajectory_id"]
        if license_data.get(repo,{}).get("spdx") not in PERMISSIVE:
            reject["no_verified_current_permissive_repo_license"]+=1;continue
        issue=user_issue(row["messages"])
        if BENCH.search(repo+" "+issue):reject["benchmark_marker"]+=1;continue
        # exact task/decorated trajectory dedup across splits
        digest=hashlib.sha256(safe_text(issue).encode()).hexdigest()
        if tid in seen or digest in issues:reject["duplicate_task_or_id"]+=1;continue
        seen.add(tid);issues.add(digest)
        split="dev" if int(hashlib.sha256(repo.lower().encode()).hexdigest()[:8],16)%10<3 else "train"
        selected[split].append(row)
    assert selected["train"] and selected["dev"],"Empty split; stay blocked"
    assert {r["repository"].lower() for r in selected["train"]}.isdisjoint({r["repository"].lower() for r in selected["dev"]})
    stats={"source":"SWE-at-Scale/SWE-at-Scale-Trajectories", "revision":"5b07a4343abee4680f5ff28cf10ef2d38eb11059",
           "official_validation_touched":False,"rows_raw":len(rows),"exclude":dict(reject),"splits":{},
           "license_gate":"Apache-2.0 dataset card, current public GitHub permissive repo SPDX allowlist, originating exact revisions absent/not fully verified. Research only, no publication/weights redistribution pending provenance.",
           "representation":"teacher-forced next shell text, R/W/T/S/O heuristic classifications, no execution, no gold patches or reasoning_content, only prior user/observation; fixed target token budget independent of label, parallel siblings not revealed to one another, snippets clipped; source commands not fully preserved.",
           "split":"repo-hash 70/30, official train only; exact normalized issue/trajectory-id dedup, no near duplicate guarantee"}
    global_prompts=defaultdict(set)
    for split in ("train","dev"):
        rows=selected[split]
        base={"trajectories":len(rows),"repos":len({r["repository"].lower() for r in rows}),"contexts":{}}
        for T in (128,256,512):
            recs=[z for r in rows for z in records(r,T)]
            # Remove exact prompt collisions across splits after truncation. Within split preserve distinct target if same prompt.
            pred=[]
            ipped=set()
            local_prompts=set()
            removed=0
            for z in recs:
                ph=hashlib.sha256(z["prompt"].encode()).hexdigest()
                if ph in global_prompts[T]:removed+=1;continue
                local_prompts.add(ph)
                h=hashlib.sha256((z["prompt"]+z["completion"]).encode()).hexdigest()
                if h not in ipped:ipped.add(h);pred.append(z)
            recs=pred
            global_prompts[T].update(local_prompts)
            path=ROOT/f"{split}_{T}.jsonl"
            path.write_text("".join(json.dumps(r,sort_keys=True)+"\n" for r in recs))
            tokens=np.asarray([t for r in recs for t in [BOS,*(r["prompt"]+r["completion"]).encode(),EOS]],np.uint16)
            np.save(ROOT/f"{split}_{T}.npy",tokens)
            base["contexts"][str(T)]={"records":len(recs),"removed_cross_split_prompt_collision":removed,"tokens":len(tokens),"sha256":hashlib.sha256((ROOT/f"{split}_{T}.npy").read_bytes()).hexdigest(),"action_counts":dict(Counter(r["action"] for r in recs)),"max_len":max(len((r["prompt"]+r["completion"]).encode())+2 for r in recs)}
        stats["splits"][split]=base
    (ROOT/"trajectory_stats.json").write_text(json.dumps(stats,indent=2)+"\n");print(json.dumps(stats,indent=2))
if __name__=="__main__":main()
