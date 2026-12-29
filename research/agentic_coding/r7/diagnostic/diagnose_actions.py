"""Read-only prompt-only classification of approved compact real trajectory action labels.
No command execution, no raw prompt/feature output, train vocabulary+fit only; no final reader.
Fixed hyperparameters before development evaluation.
"""
from __future__ import annotations
import argparse,hashlib,json,re
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
import scipy.sparse as sp
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix,precision_recall_fscore_support

LABELS=tuple("RWT SO".replace(" ","")) # frozen dataset choice order
PINNED={
 "train_256.jsonl":"afb39835d3b2780aadbac0a3299843ff007e3bdf5f731206faee08792842ebe3",
 "dev_256.jsonl":"e265c01f1c583de7668ad4c145d7697f858e1697605c4bcf7e35571b7d4e9586"}
HP={"char":{"analyzer":"char","ngram_range":[3,5],"min_df":2,"max_features":50000,"sublinear_tf":True,"lowercase":False,"norm":"l2"},
    "word":{"analyzer":"word","ngram_range":[1,2],"min_df":2,"max_features":20000,"sublinear_tf":True,"lowercase":True,"norm":"l2","token_pattern":r"(?u)\b\w+\b"},
    "classifier":{"C":1.0,"solver":"lbfgs","max_iter":500,"random_state":812,"class_weight":[None,"balanced"]},
    "position_control":{"features":["prompt_bytes","issue_bytes","history_bytes","prior_A_count","prior_O_count","last_role_A","last_role_O","prior_id_bytes_sum","prior_id_bytes_max"],"scaler":"train-fit StandardScaler","classifier":"same fixed C/solver/weights"},
    "variants":["all_raw:char","all_raw:word","all_raw:combined","all_scrub:combined","issue_only_scrub:combined","history_only_scrub:combined"]}
ROLE=re.compile(r"^([AO])\[([^\]]+)\]:(.*)$",re.M)

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(data):
    data=Path(data);approval=json.loads((data/"trajectory_review_approval.json").read_text())
    if approval.get("approved") is not True or any(approval.get("hashes",{}).get(k)!=v for k,v in PINNED.items()):
        raise ValueError("Approved trajectory split marker mismatch")
    out={}
    for split in ("train","dev"):
        name=f"{split}_256.jsonl";p=data/name
        if sha(p)!=PINNED[name]:raise ValueError("Approved prompt file hash mismatch")
        rr=[json.loads(l) for l in p.read_text().splitlines() if l]
        for r in rr:
            if r["action"] not in LABELS or r["action"] not in r["choices"] or not r["prompt"].startswith("U:") or not r["prompt"].endswith("A:"):
                raise ValueError("Prompt/action contract")
        # Explicit minimal extraction: completion, gold command, patch, and test labels
        # are never provided to any feature or classifier.
        out[split]=[{k:r[k] for k in ("prompt","action","repository","trajectory_id")} for r in rr]
    t,d=out["train"],out["dev"]
    for k in ("repository","trajectory_id","prompt"):
        if {r[k].lower() for r in t}&{r[k].lower() for r in d}:raise ValueError("Train/dev overlap")
    return t,d

def scrub(row):
    p=row["prompt"]
    # Scrub only explicit role-linked call IDs and exact metadata strings if
    # visible in prompt. No metadata is inserted as a model feature.
    p=re.sub(r"(?m)^([AO])\[[^\]]+\]:",r"\1[ID]:",p)
    for k in ("repository","trajectory_id"):
        value=row[k]
        if isinstance(value,str) and len(value)>=5 and value!="missing":
            p=re.sub(re.escape(value),"ID",p,flags=re.I)
    return p

def views(row):
    raw=row["prompt"];s=scrub(row)
    issue,_,hist=s.partition("\n")
    return {"all_raw":raw,"all_scrub":s,"issue_only_scrub":issue,
            "history_only_scrub":hist[:-2] if hist.endswith("A:") else hist}

def metric(y,pred):
    cm=confusion_matrix(y,pred,labels=LABELS)
    precision,recall,f1,support=precision_recall_fscore_support(y,pred,labels=LABELS,zero_division=0)
    return {"n":len(y),"accuracy":float(np.mean(np.asarray(y)==np.asarray(pred))),
            "macro_action_accuracy":float(np.mean(recall)),"macro_f1":float(np.mean(f1)),
            "by_class":{k:{"n":int(support[j]),"correct":int(cm[j,j]),"predicted":int(cm[:,j].sum()),
                           "recall":float(recall[j]),"precision":float(precision[j]),"f1":float(f1[j])} for j,k in enumerate(LABELS)},
            "confusion_labels":list(LABELS),"confusion":cm.tolist()}

def ambiguity(rows,view):
    buckets=defaultdict(Counter)
    for r in rows:buckets[views(r)[view]][r["action"]]+=1
    ambiguous=[c for c in buckets.values() if len(c)>1]
    return {"n":len(rows),"unique_prefixes":len(buckets),
            "ambiguous_prefix_groups":len(ambiguous),"records_in_ambiguous_groups":sum(sum(c.values()) for c in ambiguous),
            "observed_group_majority_upper_accuracy":sum(max(c.values()) for c in buckets.values())/len(rows)}
# Prior visible snippet taxonomy (heuristic, not a shell parser/execution).
def prior_action(text):
    x=text.lower()
    if "complete_task_and_submit_final_output" in x:return "S"
    w=bool(re.search(r"\b(?:apply_patch|tee|touch|mkdir|rm|mv|cp)\b|\bsed\s+[^\n;]*-i\b|(?<![<=>])>(?![=>])|\.write_(?:text|bytes)\s*\(|\.write\(",x))
    t=bool(re.search(r"\b(?:pytest|unittest|tox|nox)\b|\b(?:npm|pnpm|yarn)\s+(?:run\s+)?test\b|\bmake\s+test\b|\b(?:cargo|go)\s+test\b",x))
    r=bool(re.search(r"\b(?:cat|ls|pwd|find|grep|rg|head|tail|nl|which|file)\b|\bgit\s+(?:diff|show|status|log)\b|\bsed\s+[^\n;]*-n\b",x))
    if w and t:return "O"
    if w:return "W"
    if t:return "T"
    if r:return "R"
    return "O"

def state(row):
    entries=ROLE.findall(row["prompt"])
    prior=next((text for role,_,text in reversed(entries) if role=="A"),None)
    act=prior_action(prior) if prior is not None else "unknown"
    last_role=entries[-1][0] if entries else "none"
    status="unknown"
    if act=="T" and entries and last_role=="O":
        txt=entries[-1][2]
        # Only explicit numeric pytest-style result, avoiding generic code mentions.
        fail=bool(re.search(r"\b[1-9]\d* failed\b",txt,re.I))
        passed=bool(re.search(r"\b[1-9]\d* passed\b",txt,re.I))
        if fail:status="test_failed"
        elif passed:status="test_passed"
    return last_role,act,status

def baselines(train,dev):
    counts=Counter(r["action"] for r in train);y=[r["action"] for r in dev]
    majority=max(LABELS,key=lambda a:counts[a]);n=len(dev)
    result={"majority":metric(y,[majority]*n)}
    states=defaultdict(Counter);act_only=defaultdict(Counter)
    for r in train:
        st=state(r);states[st][r["action"]]+=1;act_only[st[1]][r["action"]]+=1
    result["repeat_previous_visible_command_or_majority"]=metric(y,[state(r)[1] if state(r)[1] in LABELS else majority for r in dev])
    result["test_status_or_repeat"]=metric(y,[("W" if state(r)[2]=="test_failed" else "S" if state(r)[2]=="test_passed" else state(r)[1] if state(r)[1] in LABELS else majority) for r in dev])
    for balanced in (False,True):
        def choose(st):
            c=states.get(st) or act_only.get(st[1]) or counts
            return max(LABELS,key=lambda k:c[k]/counts[k] if balanced else c[k])
        result[f"train_conditional_prior_{'balanced' if balanced else 'unweighted'}"]=metric(y,[choose(state(r)) for r in dev])
    return result

def position_features(row):
    p=row["prompt"];u,_,h=p.partition("\n");entries=ROLE.findall(p)
    nA=sum(role=="A" for role,_,_ in entries);nO=sum(role=="O" for role,_,_ in entries)
    ids=[len(cid.encode()) for _,cid,_ in entries];last=entries[-1][0] if entries else "none"
    return [len(p.encode()),len(u.encode()),len(h.encode()),nA,nO,int(last=="A"),int(last=="O"),
            sum(ids),max(ids,default=0)]

def position_summary(rows):
    out={}
    for label in LABELS:
        X=np.asarray([position_features(r) for r in rows if r["action"]==label],float)
        out[label]={"n":len(X),"prompt_bytes_mean":float(X[:,0].mean()),"prompt_bytes_min":int(X[:,0].min()),
                    "prompt_bytes_max":int(X[:,0].max()),"issue_bytes_mean":float(X[:,1].mean()),
                    "history_bytes_mean":float(X[:,2].mean()),"previous_assistant_visible":int((X[:,3]>0).sum()),
                    "previous_observation_visible":int((X[:,4]>0).sum()),
                    "mean_visible_prior_call_id_bytes":float(X[:,7].mean())}
    return out

def prompt_summary(rows):
    vs=[views(r) for r in rows];states=[state(r) for r in rows]
    return {"rows":len(rows),"repo_count":len({r["repository"].lower() for r in rows}),
            "trajectory_count":len({r["trajectory_id"] for r in rows}),"action_counts":dict(Counter(r["action"] for r in rows)),
            "mean_prompt_bytes":float(np.mean([len(r["prompt"].encode()) for r in rows])),
            "mean_issue_bytes":float(np.mean([len(v["issue_only_scrub"].encode()) for v in vs])),
            "mean_history_bytes":float(np.mean([len(v["history_only_scrub"].encode()) for v in vs])),
            "some_history_fraction":float(np.mean([bool(ROLE.search(r["prompt"])) for r in rows])),
            "previous_assistant_visible_fraction":float(np.mean([s[1]!="unknown" for s in states])),
            "previous_test_status_count":sum(s[2]!="unknown" for s in states),
            "prompt_scrub_changed_count":sum(v["all_raw"]!=v["all_scrub"] for v in vs),
            "position_by_action":position_summary(rows),
            "ambiguity":{v:ambiguity(rows,v) for v in ("all_raw","all_scrub","issue_only_scrub","history_only_scrub")}}

def fit_tfidf(x_train,x_dev,kind):
    vecs=[];tr=[];dv=[]
    for k in ([kind] if kind!="combined" else ["char","word"]):
        cfg=dict(HP[k]);cfg["ngram_range"]=tuple(cfg["ngram_range"])
        vec=TfidfVectorizer(**cfg,dtype=np.float64)
        # Only x_train controls vocabulary/IDF. Dev transformation uses frozen trained object.
        a=vec.fit_transform(x_train);b=vec.transform(x_dev)
        vecs.append((k,len(vec.vocabulary_)));tr.append(a);dv.append(b)
    return (tr[0],dv[0],dict(vecs)) if len(tr)==1 else (sp.hstack(tr,format="csr"),sp.hstack(dv,format="csr"),dict(vecs))

def run(data,out):
    train,dev=load(data);yt=[r["action"] for r in train];yd=[r["action"] for r in dev]
    tv=[views(r) for r in train];dv=[views(r) for r in dev]
    report={"schema":"r2_prompt_only_action_diagnostic_v1","source":"approved real compact T256","split":"repo-disjoint DEV only",
            "pins":PINNED,"fixed_hyperparameters":HP,"sklearn_version":sklearn.__version__,
            "label_order":list(LABELS),"train":prompt_summary(train),"dev":prompt_summary(dev),
            "baselines":baselines(train,dev),"models":{}}
    for variant in HP["variants"]:
        view,kind=variant.split(":");xt=[x[view] for x in tv];xd=[x[view] for x in dv]
        X,D,vocab=fit_tfidf(xt,xd,kind)
        result={"train_vocabulary_sizes":vocab,"train_feature_dim":int(X.shape[1]),
                "dev_zero_feature_rows":int(np.sum(np.diff(D.indptr)==0))}
        for w in HP["classifier"]["class_weight"]:
            cfg=dict(HP["classifier"]);cfg["class_weight"]=w
            clf=LogisticRegression(**cfg);clf.fit(X,yt)
            pred=clf.predict(D)
            result["balanced" if w else "unweighted"]={"dev":metric(yd,pred),"train":metric(yt,clf.predict(X)),
                                                           "solver_iterations":clf.n_iter_.tolist()}
            print(variant,w,result["balanced" if w else "unweighted"]["dev"]["accuracy"],
                  result["balanced" if w else "unweighted"]["dev"]["macro_action_accuracy"],flush=True)
        report["models"][variant]=result
    # Additional requested position-only control: fixed features, train scaler/fit only.
    P=np.asarray([position_features(r) for r in train]);Q=np.asarray([position_features(r) for r in dev])
    scale=StandardScaler().fit(P);P=scale.transform(P);Q=scale.transform(Q)
    report["position_only_control"]={}
    for w in HP["classifier"]["class_weight"]:
        cfg=dict(HP["classifier"]);cfg["class_weight"]=w
        clf=LogisticRegression(**cfg);clf.fit(P,yt)
        result=metric(yd,clf.predict(Q));report["position_only_control"]["balanced" if w else "unweighted"]=result
        print("position_only",w,result["accuracy"],result["macro_action_accuracy"],flush=True)
    report["note"]="Prompt-only TFIDF fits vocabulary/IDF/logistic on train only; no dev tuning or final access. Metadata used only to check split and redact visible identifiers. Prior-action/test status is shallow heuristic from prior clipped snippets. Ambiguity ceilings empirical within duplicate groups, not Bayes bound. Predicates are action labels, not actual command/code correctness."
    Path(out).write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--data",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();run(a.data,a.out)
