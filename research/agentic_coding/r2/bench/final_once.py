"""Locked R2 shifted proxy evaluation. Do not run before selection is frozen.

The protocol lock is explicit and non-cryptographic: an independent reviewer
authorizes a selection manifest pinning checkpoint hashes and the final data
hashes. The script writes an exclusive receipt before reading held-out rows.
Failed partial evaluation consumes the lock, requiring explicit reviewer action.
"""
import argparse,json,os,sys
from pathlib import Path
from types import SimpleNamespace
import torch
import numpy as np
from train_r2 import ROOT,R1,sha256,build_model,eval_record_dev,json_write

def main():
    p=argparse.ArgumentParser()
    p.add_argument("selection",type=Path);p.add_argument("--data",type=Path,default=ROOT/"data")
    p.add_argument("--report",type=Path,default=ROOT/"bench"/"final_report.json")
    a=p.parse_args()
    selection=json.loads(a.selection.read_text())
    if selection.get("reviewer_approved") is not True or selection.get("selection_frozen") is not True or not selection.get("checkpoints"):
        raise ValueError("selection manifest must pin and approve every arm before final data")
    checkpoints=[]
    for c in selection["checkpoints"]:
        cp=Path(c["path"])
        if sha256(cp)!=c["sha256"]:raise ValueError("checkpoint mismatch")
        checkpoint=torch.load(cp,map_location="cpu",weights_only=True)
        conf=checkpoint["config"]
        if conf["source"]!="proxy" or checkpoint["step"]!=conf["steps"]:raise ValueError("not a complete approved proxy run")
        # Current architecture & trainer sources must be identical to selection.
        code_paths=[ROOT/"bench"/"train_r2.py",ROOT/"arch"/"models.py",ROOT/"arch"/"models_r2.py",R1/"bench"/"train.py",R1/"bench"/"r2_records.py",*sorted((ROOT/"arch"/"upstream").glob("*.py"))]
        if {q.name:sha256(q) for q in code_paths}!=conf["source_hashes"]:raise ValueError("source provenance mismatch")
        checkpoints.append((c,checkpoint))
    receipt=a.report.with_suffix(".lock")
    fd=os.open(receipt,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    with os.fdopen(fd,"w") as f:
        f.write(json.dumps({"selection_hash":sha256(a.selection),"status":"consumed; inspect final report"})+"\n")
    files=[a.data/"proxy_final.jsonl",a.data/"proxy_final.npy"]
    if {q.name:sha256(q) for q in files}!=selection["final_hashes"]:raise ValueError("final data hashes changed")
    rows=[json.loads(s) for s in files[0].read_text().splitlines() if s]
    rebuilt=np.asarray([t for row in rows for t in [257,*(row["prompt"]+row["completion"]).encode("utf8"),258]],dtype=np.uint16)
    if not np.array_equal(rebuilt,np.load(files[1],allow_pickle=False)):raise ValueError("final encoding mismatch")
    results=[]
    torch.set_num_interop_threads(1);torch.set_num_threads(2)
    for c,checkpoint in checkpoints:
        conf=checkpoint["config"]
        model=build_model(conf["name"],260,target_params=conf["target"],max_seq_len=conf["context"])
        model.load_state_dict(checkpoint["model"])
        args=SimpleNamespace(**conf)
        score=eval_record_dev(model,rows,args,decode=True)
        results.append({"checkpoint_sha256":c["sha256"],"model":conf["name"],"seed":conf["seed"],"metrics":score})
    json_write(a.report,{"selection_sha256":sha256(a.selection),"final_hashes":selection["final_hashes"],"results":results,"note":"Shifted synthetic state/tool proxy, not agentic coding performance; never executed generated outputs."})
if __name__=="__main__":main()
