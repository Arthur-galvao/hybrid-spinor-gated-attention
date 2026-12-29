"""Matched-record T256 vs T512 prompt-only context ablation.
Aligned only approved train/dev by trajectory_id, call_id; IDs never features.
Fixed balanced TFIDF char+word C1 same as diagnostic, no tuning/final.
"""
import argparse,json
from pathlib import Path
from collections import Counter
import numpy as np
from sklearn.linear_model import LogisticRegression
from diagnose_actions import (PINNED,HP,LABELS,views,metric,fit_tfidf,position_features,sha)
PINS512={"train_512.jsonl":"0499ca2e9acb3f5569520b3b8d2c02fee3609d47cf85cbe3b15f2f44d0730d6f",
         "dev_512.jsonl":"2d8f9409bb9c917afe2f6e635ab51b1398788f18fd46b12ce463584dcf3134d5"}
ALL_PINS={**PINNED,**PINS512}

def load_matched(data):
    data=Path(data);approval=json.loads((data/"trajectory_review_approval.json").read_text())
    if approval.get("approved") is not True or any(approval.get("hashes",{}).get(k)!=v for k,v in ALL_PINS.items()):
        raise ValueError("Approved context source pins mismatch")
    by={};overlap={}
    for split in ("train","dev"):
        ix={}
        for context in (256,512):
            name=f"{split}_{context}.jsonl";p=data/name
            if sha(p)!=ALL_PINS[name]:raise ValueError("Context file hash mismatch")
            rows=[json.loads(l) for l in p.read_text().splitlines() if l]
            keys=[(r["trajectory_id"],r["call_id"]) for r in rows];cnt=Counter(keys)
            if any(v>1 for v in cnt.values()):raise ValueError("Duplicate trajectory/call key prevents exact alignment")
            ix[context]={key:r for key,r in zip(keys,rows)}
        shared=sorted(set(ix[256])&set(ix[512]),key=lambda x:(x[0],str(x[1])))
        if not shared:raise ValueError("No matched intersection")
        mismatch=sum(ix[256][k]["action"]!=ix[512][k]["action"] for k in shared)
        repo_mismatch=sum(ix[256][k]["repository"].lower()!=ix[512][k]["repository"].lower() for k in shared)
        if mismatch or repo_mismatch:raise ValueError("Matched action/repository mismatch")
        overlap[split]={"rows256":len(ix[256]),"rows512":len(ix[512]),"matched":len(shared),
                        "only256":len(set(ix[256])-set(shared)),"only512":len(set(ix[512])-set(shared)),
                        "label_mismatch":mismatch,"repo_mismatch":repo_mismatch}
        # Align by ID, then discard call ID/completion from features.
        by[split]={T:[{field:ix[T][k][field] for field in ("prompt","action","repository","trajectory_id")} for k in shared] for T in (256,512)}
        if [r["action"] for r in by[split][256]]!=[r["action"] for r in by[split][512]]:raise ValueError("Order mismatch")
    for T in (256,512):
        for field in ("repository","trajectory_id","prompt"):
            if {r[field].lower() for r in by["train"][T]}&{r[field].lower() for r in by["dev"][T]}:
                raise ValueError("Matched train/dev overlap")
    return by,overlap,sha(data/"trajectory_review_approval.json")

def coverage(rows):
    X=np.asarray([position_features(r) for r in rows],float)
    return {"records":len(rows),"action_counts":dict(Counter(r["action"] for r in rows)),
            "mean_prompt_bytes":float(X[:,0].mean()),"mean_issue_bytes":float(X[:,1].mean()),
            "mean_history_bytes":float(X[:,2].mean()),"recognized_previous_assistant_fraction":float(np.mean(X[:,3]>0)),
            "recognized_previous_observation_fraction":float(np.mean(X[:,4]>0))}
def run(data,out):
    by,overlap,approval_sha=load_matched(data)
    report={"schema":"r2_matched_context_prompt_classifier_v1","source":"approved real compact train/dev only",
            "pins":ALL_PINS,"approval_sha256":approval_sha,"source_sha256":sha(Path(__file__)),
            "diagnostic_source_sha256":sha(Path(__file__).with_name("diagnose_actions.py")),
            "alignment":"unique exact (trajectory_id,call_id) intersection separately by split, matched action and repository, discard call IDs before features",
            "overlap":overlap,"fixed_features":"all_scrub char3–5 + word1–2 TFIDF, C=1 lbfgs balanced class weight, train vocab/IDF/fit only",
            "fixed_hyperparameters":{**HP["classifier"],"class_weight":"balanced"},"feature_parameters":{k:HP[k] for k in ("char","word")},
            "contexts":{}}
    for T in (256,512):
        train,dev=by["train"][T],by["dev"][T]
        xt=[views(r)["all_scrub"] for r in train];xd=[views(r)["all_scrub"] for r in dev]
        yt=[r["action"] for r in train];yd=[r["action"] for r in dev]
        X,D,vocab=fit_tfidf(xt,xd,"combined")
        cfg=dict(HP["classifier"]);cfg["class_weight"]="balanced"
        clf=LogisticRegression(**cfg);clf.fit(X,yt)
        pred=clf.predict(D)
        report["contexts"][str(T)]={"train_coverage":coverage(train),"dev_coverage":coverage(dev),
            "vocabulary":vocab,"train":metric(yt,clf.predict(X)),"dev":metric(yd,pred),
            "solver_iterations":clf.n_iter_.tolist()}
        print(T,report["contexts"][str(T)]["dev"]["accuracy"],report["contexts"][str(T)]["dev"]["macro_action_accuracy"],flush=True)
    report["note"]="Matched rows and labels, separate train-only vocab+fit per context. Differences descriptive, no tuning/LLM training/official final. Role visibility counts recognized by compact prefix syntax, not verified semantic tool state."
    Path(out).write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--data",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();run(a.data,a.out)
