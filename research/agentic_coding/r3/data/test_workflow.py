"""Independent path-filtered reference + manual causal test cases."""
import json,hashlib
from pathlib import Path
from collections import Counter
import numpy as np
from workflow import answer,encode_prompt,parse_prompt,ACTIONS
ROOT=Path(__file__).resolve().parent

def reference(path,events):
    rev=-1;content=None;missing=False;test=None
    for event in events:
        opcode,key,*args=event.split(":")
        if key!=path:continue
        if opcode=="e":
            missing=True;content=None;test=None;continue
        n=int(args[0])
        if opcode=="t":
            if n==rev and content is not None:test=args[1]
        elif n>=rev:
            if opcode in ("m","x"):
                content=None;test=None
            elif opcode=="w":
                content=args[1];test=None
            elif opcode=="r":
                if (n,args[1])!=(rev,content):test=None
                content=args[1]
            rev=n;missing=False
    return missing,rev,content,test

def independent(prompt):
    _,p,f,v,h=parse_prompt(prompt)
    path=f if reference(p,h)[0] else p
    missing,rev,content,test=reference(path,h)
    file=f"{path}.py"
    if missing:raise ValueError
    if content is None:return f"R:{file}\n"
    if content not in v:return f"W:{file}:{rev}:{v[0]}\n"
    if test=="f":return f"W:{file}:{rev}:{v[1-v.index(content)]}\n"
    return f"{'S' if test=='p' else 'T'}:{file}:{rev}\n"

def prompt(h):return encode_prompt("x123","a","b",("X","Y"),h)
cases=[
 ([], "R:a.py\n"),
 (["r:a:1:Q"],"W:a.py:1:X\n"),
 (["r:a:1:Q","w:a:2:X"],"T:a.py:2\n"),
 (["r:a:1:Q","w:a:2:X","t:a:2:f"],"W:a.py:2:Y\n"),
 (["r:a:1:Q","w:a:2:X","t:a:2:f","w:a:3:Y","t:a:3:p"],"S:a.py:3\n"),
 (["r:a:1:Q","w:a:2:X","t:a:2:p","m:a:3","r:a:2:X","t:a:2:p"],"R:a.py\n"),
 (["e:a"],"R:b.py\n"),
 (["e:a","r:b:1:Q","x:b:2"],"R:b.py\n"),
 (["r:a:1:Q","w:a:2:X","t:a:2:e"],"T:a.py:2\n"),
 (["r:a:1:Q","w:a:2:X","t:a:2:f","r:c:4:X","t:c:4:p"],"W:a.py:2:Y\n"),
 (["e:a","r:b:1:X","t:b:1:f","m:b:2","r:b:1:X","r:c:9:Y"],"R:b.py\n"),
 (["r:a:1:X","t:a:1:p","r:a:1:X"],"S:a.py:1\n"),
]
for hist,expected in cases:
    x=prompt(hist)
    assert answer(x)==expected==independent(x)
    # Project identifier irrelevant; same visible state, same answer.
    assert answer(x.replace("P=x123","P=z987"))==expected
print("12 manual causal cases + project-id invariance passed")
def actual_motifs(hist,p,f):
    observed=set();latest={}
    for event in hist:
        typ,key,*args=event.split(":")
        if key not in (p,f):continue
        if typ=="e":observed.add("missing");continue
        revision=int(args[0])
        if typ=="r" and revision<latest.get(key,-1):observed.add("stale")
        if typ=="t" and revision<latest.get(key,-1) and args[1]=="p":observed.add("overwrite")
        if typ=="x":observed.add("writefail")
        if typ=="t" and args[1]=="f":observed.add("testfail")
        if typ=="t" and args[1]=="e":observed.add("transient")
        if typ in ("r","m","x","w"):latest[key]=max(revision,latest.get(key,-1))
    return observed

stats=json.load(open(ROOT/"workflow_stats.json"))
all_project=set();all_canonical=set();all_recipes={"train":set(),"dev":set(),"final":set()}
for T in (128,256,512):
 for split in ("train","dev","final"):
    fn=ROOT/f"{split}_{T}.jsonl"
    rows=[json.loads(l) for l in fn.open()]
    f=ROOT/f"{split}_{T}.npy";a=np.load(f)
    rebuilt=np.asarray([x for z in rows for x in [257,*(z["prompt"]+z["completion"]).encode(),258]],np.uint16)
    assert np.array_equal(a,rebuilt)
    assert hashlib.sha256(f.read_bytes()).hexdigest()==stats["contexts"][str(T)][split]["sha256"]
    assert len(set(z["project"] for z in rows))==len(rows)
    assert Counter(z["action"] for z in rows)==Counter({c:len(rows)//4 for c in ACTIONS})
    for z in rows:
        assert independent(z["prompt"])==z["completion"]
        assert len(z["prompt"].encode())<=T-2-24
        assert len(z["completion"].encode())<=24
        assert len((z["prompt"]+z["completion"]).encode())+2<=T
        assert z["action"]==z["completion"][0]
        assert __import__("re").fullmatch(r"p[0-9a-f]{7}",z["project"])
        assert z["project"] not in all_project
        all_project.add(z["project"])
        _,p,f,v,h=parse_prompt(z["prompt"])
        key=p,f,v,tuple(h)
        assert key not in all_canonical
        all_canonical.add(key)
        motifs=tuple(z["motifs"]);all_recipes[split].add(motifs)
        assert actual_motifs(h,p,f)==set(motifs), (motifs,actual_motifs(h,p,f))
        assert len(motifs)>=2 if split=="final" else len(motifs)<=1
    print(T,split,"independent exact oracle, framing, balance, digest, canonical/project disjoint passed")
assert all_recipes["final"].isdisjoint(all_recipes["train"]|all_recipes["dev"])
print(f"All {len(all_project)} examples pass; final recipe compositions disjoint")
