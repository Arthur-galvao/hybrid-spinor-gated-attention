"""Aggregate-only matched seed601 clean vs recovery report audit."""
import argparse,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def audit(new,old,dry):
    c=new["config"];oc=old["config"]
    assert c["source"]=="repair_r4_recovery" and c["schedule"]=="repair_recovery_mix_only"
    assert new["sample_digest"]==dry["sample_digest"] and new["counts"]==dry["counts"]
    assert new["unique_train_records_sampled"]==dry["unique_records"]
    keys=("name","target","seed","context","batch","steps","threads","lr","objective","action_weight","decode_count",
          "case_seed","baseline_seed","max_steps","decode_limit","params","model_config","lr_schedule","sampler")
    assert all(c[k]==oc[k] for k in keys)
    assert new["counts"]["processed_positions"]==old["counts"]["processed_positions"]
    assert new["dev"]["source_hashes"]==old["dev"]["source_hashes"]==c["expected_dev_hashes"]
    assert new["dev"]["baseline_same_cases"]==old["dev"]["baseline_same_cases"]
    assert new["dev"]["selection"]==old["dev"]["selection"] and new["dev"]["limits"]==old["dev"]["limits"]
    b=old["dev"]["model"]["all"];n=new["dev"]["model"]["all"]
    return {"schema":"repair_r4_recovery_matched_summary_v1","cases":new["dev"]["tasks"],
            "clean":{"counts":old["counts"],"train_seconds":old["train_seconds"],"eval_seconds":old["eval_seconds"],
                     "median_positions_s":old["median_positions_s"],"last20_loss":sum(old["losses"][-20:])/20,
                     "dev":old["dev"]["model"],"generation":old["dev"]["generation"]},
            "recovery":{"counts":new["counts"],"verified_digest":new["sample_digest"],"unique_records":new["unique_train_records_sampled"],
                        "train_seconds":new["train_seconds"],"eval_seconds":new["eval_seconds"],"median_positions_s":new["median_positions_s"],
                        "last20_loss":sum(new["losses"][-20:])/20,"dev":new["dev"]["model"],"generation":new["dev"]["generation"]},
            "absolute_hidden_pass_delta":n["hidden_pass_rate_at_submit"]-b["hidden_pass_rate_at_submit"],
            "baseline_same_cases":new["dev"]["baseline_same_cases"],
            "note":"Same seed/config/processed budget, new training distribution/different draws. Unrestricted dev only; no raw paired task outcomes, final, real coding or architecture claim."}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("new",type=Path);p.add_argument("old",type=Path);a=p.parse_args()
    s=audit(json.loads(a.new.read_text()),json.loads(a.old.read_text()),json.loads((ROOT/"prospective_seed601_digest.json").read_text()))
    print(json.dumps(s,indent=2,allow_nan=False))
