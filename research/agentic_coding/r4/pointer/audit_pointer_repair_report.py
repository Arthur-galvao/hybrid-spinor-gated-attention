"""Aggregate-only audit for matched R4 pointer seed601 vs clean Transformer."""
import argparse,json
from pathlib import Path
EXPECTED="0f5729ae98c5c4a040d88c9d033f2a5e474cf887efdccffa6a2017cc2e5bca04"
def audit(new,old):
    n=new["config"];o=old["config"]
    assert new["schema"]=="repair_r4_pointer_train_v1" and n["name"]=="transformer_pointer_copy" and o["name"]=="transformer"
    assert new["sample_digest"]==old["sample_digest"]==EXPECTED
    assert new["counts"]==old["counts"] and new["unique_train_records_sampled"]==old["unique_train_records_sampled"]==2009
    keys=("source","target","seed","context","batch","steps","threads","lr","objective","action_weight","decode_count","case_seed","baseline_seed","max_steps","decode_limit","lr_schedule","sampler","train_hashes","expected_dev_hashes")
    assert all(n[k]==o[k] for k in keys)
    assert n["params"]==249122 and o["params"]==249681
    assert new["dev"]["source_hashes"]==old["dev"]["source_hashes"]
    assert new["dev"]["baseline_same_cases"]==old["dev"]["baseline_same_cases"]
    assert new["dev"]["selection"]==old["dev"]["selection"] and new["dev"]["limits"]==old["dev"]["limits"]
    a=old["dev"]["model"]["all"];b=new["dev"]["model"]["all"]
    result={"schema":"repair_r4_pointer_matched_summary_v1","cases":new["dev"]["tasks"],"sample_digest":EXPECTED,"counts":new["counts"],
            "clean":{"params":o["params"],"train_seconds":old["train_seconds"],"eval_seconds":old["eval_seconds"],"median_positions_s":old["median_positions_s"],
                     "last20_loss":sum(old["losses"][-20:])/20,"dev":old["dev"]["model"],"generation":old["dev"]["generation"]},
            "pointer":{"params":n["params"],"train_seconds":new["train_seconds"],"eval_seconds":new["eval_seconds"],"median_positions_s":new["median_positions_s"],
                       "last20_loss":sum(new["losses"][-20:])/20,"dev":new["dev"]["model"],"generation":new["dev"]["generation"]},
            "absolute_hidden_pass_delta":b["hidden_pass_rate_at_submit"]-a["hidden_pass_rate_at_submit"],
            "baseline_same_cases":new["dev"]["baseline_same_cases"],
            "note":"Known pointer copy mechanism; matched clean data, sampled tensors, seed, processed budget, approximate parameter count, not FLOPs. Single-seed synthetic DEV result only, no raw/final or real coding claim."}
    return result
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("pointer",type=Path);p.add_argument("clean",type=Path);a=p.parse_args()
    print(json.dumps(audit(json.loads(a.pointer.read_text()),json.loads(a.clean.read_text())),indent=2,allow_nan=False))
