"""Predeclared one-policy T256 packing from visible T512 prefix and native visible length cap.
No target ID/label, no future or external history, no final; CPU prompt-only probe.
"""
from __future__ import annotations
import argparse,hashlib,json,re,sys
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
PINNED_DIAG={"diagnose_actions.py":"65e6cc7bfd401c8a18d4f170ef66500c7f1bc1d6c48eee3f8d6ef685b2988c72",
             "matched_context_ablation.py":"080ae6ae259686ba733d23589df1feca25e12578b55e93ca70396464ec72dc46"}
PINNED_PREP={"prepare_trajectories.py":"9518e3a88f98884ea132eaf6df1fb13f41a892f868b93ee3e265149115cc2ed1",
             "test_prepare.py":"73c35c6761eea3fcf6c02d5c18c255825f212fd4e43eaa7f26cb443707ad1922"}
APPROVAL_SHA="93204ecf86819f7e5c7414c86a214be1db48d7f00b55abbff729b64520e932b8"
MAX_PROMPT=206 # T256 − BOS/EOS2 − fixed target maximum (R:bash:\n 8 + command40)
POLICY={"name":"latest_A_O_fixed_cap",
        "cap":"min(206, native T256 visible UTF8 prompt bytes); original fixed target reserve is label-independent",
        "issue_line_budget":"min(48,max(16,cap//4)) including U: and newline",
        "history_budgets":"remaining=cap−issue_budget−terminal2; A=floor(remaining/2), O=remaining−A",
        "selection":"latest recognized prior A and latest recognized O from visible T512 only, chronological order",
        "clipping":"UTF8-safe issue head, assistant command head, observation tail; role prefixes/suffixes protected",
        "identifiers":"alias selected prior observed role IDs to 0/1 in chronological first appearance, preserve same-ID association",
        "missing":"no fabricated roles or unused-budget redistribution","terminal":"A:"}
ENTRY=re.compile(r"^([AO])\[([^\]]+)\]:(.*)$")

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def head(text,n):return text.encode("utf8")[:max(0,n)].decode("utf8","ignore")
def tail(text,n):return text.encode("utf8")[-n:].decode("utf8","ignore") if n>0 else ""

def parse_visible(prefix):
    if not isinstance(prefix,str):raise ValueError("Visible prompt string required")
    lines=prefix.split("\n")
    if len(lines)<2 or not lines[0].startswith("U:") or lines[-1]!="A:":
        raise ValueError("Malformed visible prefix boundary")
    entries=[]
    for i,line in enumerate(lines[1:-1]):
        m=ENTRY.fullmatch(line)
        if not m:raise ValueError("Unexpected prior role syntax")
        entries.append((i,*m.groups()))
    return lines[0][2:],entries

def pack(prefix512:str,native256_visible_len:int)->str:
    """Pure function. Only visible source prefix and visible byte cap; not row/label/gold."""
    if type(native256_visible_len) is not int or native256_visible_len<32:
        raise ValueError("Invalid native visible length")
    cap=min(MAX_PROMPT,native256_visible_len)
    issue,entries=parse_visible(prefix512)
    issue_budget=min(48,max(16,cap//4))
    remain=cap-issue_budget-2
    budgets={"A":remain//2,"O":remain-remain//2}
    latest={}
    for entry in entries:latest[entry[1]]=entry
    selected=sorted(latest.values(),key=lambda x:x[0])
    output=["U:"+head(issue,issue_budget-3)+"\n"]
    aliases={}
    for _,role,old_id,body in selected:
        if old_id not in aliases:aliases[old_id]=str(len(aliases))
        prefix=f"{role}[{aliases[old_id]}]:"
        available=budgets[role]-len(prefix.encode())-1
        if available<0:raise ValueError("Role syntax cannot fit fixed budget")
        output.append(prefix+(head(body,available) if role=="A" else tail(body,available))+"\n")
    output.append("A:")
    result="".join(output)
    if len(result.encode("utf8"))>cap:raise ValueError("Packing cap violation")
    parse_visible(result)
    return result

def audit_inputs(data,diag):
    data=Path(data);diag=Path(diag)
    if sha(data/"trajectory_review_approval.json")!=APPROVAL_SHA:
        raise ValueError("Original trajectory approval pin mismatch")
    approval=json.loads((data/"trajectory_review_approval.json").read_text())
    if approval.get("approved") is not True:raise ValueError("Original marker not approved")
    for k,v in PINNED_PREP.items():
        if sha(data/k)!=v or approval["reviewed_source_hashes"].get(k)!=v:raise ValueError("Original fixed target reserve source pin mismatch")
    for k,v in PINNED_DIAG.items():
        if sha(diag/k)!=v:raise ValueError("Diagnostic source mismatch")
    files=("train_256.jsonl","dev_256.jsonl","train_512.jsonl","dev_512.jsonl")
    actual={k:sha(data/k) for k in files}
    if any(approval["hashes"].get(k)!=v for k,v in actual.items()):raise ValueError("Current approved JSONL data SHA mismatch")
    return {"source_sha256":sha(Path(__file__)),"test_source_sha256":sha(Path(__file__).with_name("test_pack_visible_context.py")),
            "policy":POLICY,"original_approval_sha256":APPROVAL_SHA,
            "prep_source_hashes":PINNED_PREP,"diagnostic_source_hashes":PINNED_DIAG,"source_data_hashes":actual}
def verify_gate(marker,payload):
    a=json.loads(Path(marker).read_text())
    if a.get("approved") is not True or any(a.get(k)!=v for k,v in payload.items()):
        raise ValueError("Independent packing review missing/mismatched")
    return sha(marker)

def counts(rows):
    lengths=[];issue_len=[];hist=[];priorA=priorO=both=linked=0
    groups=defaultdict(Counter)
    for r in rows:
        p=r["prompt"];issue,entries=parse_visible(p);lengths.append(len(p.encode()));issue_len.append(len(issue.encode()))
        hist.append(sum(len(f"{role}[{cid}]:{body}\n".encode()) for _,role,cid,body in entries))
        a=[x for x in entries if x[1]=="A"];o=[x for x in entries if x[1]=="O"]
        priorA+=bool(a);priorO+=bool(o);both+=bool(a and o);linked+=bool(a and o and a[-1][2]==o[-1][2])
        groups[p][r["action"]]+=1
    conflicts=[c for c in groups.values() if len(c)>1]
    return {"n":len(rows),"prompt_bytes_mean":float(np.mean(lengths)),"prompt_bytes_min":min(lengths),"prompt_bytes_max":max(lengths),
            "issue_bytes_mean":float(np.mean(issue_len)),"history_bytes_mean":float(np.mean(hist)),
            "recognized_previous_A_count":priorA,"recognized_previous_O_count":priorO,
            "recognized_both_count":both,"latest_A_O_same_visible_ID_count":linked,
            "unique_prompts":len(groups),"ambiguous_groups":len(conflicts),
            "records_in_ambiguous_groups":sum(sum(c.values()) for c in conflicts),
            "observed_duplicate_group_majority_ceiling":sum(max(c.values()) for c in groups.values())/len(rows)}
def scrub_conflicts(texts,labels):
    groups=defaultdict(Counter)
    for text,action in zip(texts,labels):groups[text][action]+=1
    conflicts=[c for c in groups.values() if len(c)>1]
    return {"unique_prefixes":len(groups),"ambiguous_prefix_groups":len(conflicts),
            "records_in_ambiguous_groups":sum(sum(c.values()) for c in conflicts),
            "observed_duplicate_group_majority_ceiling":sum(max(c.values()) for c in groups.values())/len(texts)}

def overlap_counts(train,dev,view):
    a={view(r) for r in train};b=[view(r) for r in dev]
    return {"shared_unique_prefixes":len(a&set(b)),"dev_records_with_train_prefix":sum(x in a for x in b)}

def run(data,diag,marker,out):
    payload=audit_inputs(data,diag);gate=verify_gate(marker,payload)
    sys.path.insert(0,str(diag))
    from matched_context_ablation import load_matched
    from diagnose_actions import views,fit_tfidf,metric,HP
    from sklearn.linear_model import LogisticRegression
    dataset,alignment,approval_sha=load_matched(data)
    if approval_sha!=APPROVAL_SHA or alignment["train"]["matched"]!=3348 or alignment["dev"]["matched"]!=837:
        raise ValueError("Unexpected matched set")
    by={}
    for split in ("train","dev"):
        native=dataset[split];packed=[]
        for r256,r512 in zip(native[256],native[512]):
            # Alignment already verified; pass only visible strings/length to pack.
            p=pack(r512["prompt"],len(r256["prompt"].encode("utf8")))
            packed.append(dict(r512,prompt=p))
        by[split]={"native256":native[256],"native512":native[512],"packed256":packed}
    result={"schema":"r7_visible_packing_prompt_probe_v1","source_pins":payload,"approval_sha256":gate,
            "matched_alignment":alignment,"policy":POLICY,
            "classifier":"fixed balanced scrubbed char3-5 + word1-2 TFIDF C1 lbfgs; train fit only",
            "fixed_hyperparameters":{**HP["classifier"],"class_weight":"balanced"},
            "feature_parameters":{k:HP[k] for k in ("char","word")},"arms":{}}
    for arm in ("native256","native512","packed256"):
        train,dev=by["train"][arm],by["dev"][arm]
        yt=[r["action"] for r in train];yd=[r["action"] for r in dev]
        xt=[views(r)["all_scrub"] for r in train];xd=[views(r)["all_scrub"] for r in dev]
        X,D,vocab=fit_tfidf(xt,xd,"combined")
        cfg=dict(HP["classifier"]);cfg["class_weight"]="balanced"
        model=LogisticRegression(**cfg);model.fit(X,yt)
        a={"train_coverage":counts(train),"dev_coverage":counts(dev),
           "raw_prompt_overlap":overlap_counts(train,dev,lambda r:r["prompt"]),
           "scrub_prompt_overlap":overlap_counts(train,dev,lambda r:views(r)["all_scrub"]),
           "scrub_conflicts_train":scrub_conflicts(xt,yt),"scrub_conflicts_dev":scrub_conflicts(xd,yd),
           "vocabulary":vocab,"train":metric(yt,model.predict(X)),"dev":metric(yd,model.predict(D)),
           "solver_iterations":model.n_iter_.tolist()}
        result["arms"][arm]=a
        print(arm,a["dev"]["accuracy"],a["dev"]["macro_action_accuracy"],flush=True)
    for split in ("train","dev"):
        n=[len(r["prompt"].encode()) for r in by[split]["native256"]]
        p=[len(r["prompt"].encode()) for r in by[split]["packed256"]]
        if any(a>b for a,b in zip(p,n)):raise ValueError("Native cap violated")
        result[f"{split}_packed_budget"]={"all_rows_at_or_below_native_visible_bytes":True,
                                          "same_length":sum(a==b for a,b in zip(p,n)),
                                          "mean_unused_native_bytes":float(np.mean(np.array(n)-np.array(p)))}
    if audit_inputs(data,diag)!=payload or sha(marker)!=gate:raise ValueError("Post-probe source drift")
    result["note"]="One predeclared pure visible-prefix transform, same matched records. Recognized syntax coverage not semantic verification. No raw/records exported, no dev hyperparameter selection, no LLM training/final."
    Path(out).write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--data",type=Path,required=True);p.add_argument("--diagnostic-dir",type=Path,required=True)
    p.add_argument("--approval",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();run(a.data,a.diagnostic_dir,a.approval,a.out)
