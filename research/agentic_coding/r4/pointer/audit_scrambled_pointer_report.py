"""Aggregate-only R4 matched pointer copy vs scrambled vs vanilla control."""
import argparse,json
from pathlib import Path
EXPECTED="0f5729ae98c5c4a040d88c9d033f2a5e474cf887efdccffa6a2017cc2e5bca04"
def audit(scrambled,copy,clean):
    s=scrambled["config"];c=copy["config"];v=clean["config"]
    assert scrambled["schema"]=="repair_r4_pointer_scrambled_train_v1"
    assert s["name"]=="transformer_pointer_scrambled" and c["name"]=="transformer_pointer_copy" and v["name"]=="transformer"
    assert s["params"]==c["params"]==249122 and v["params"]==249681
    assert scrambled["sample_digest"]==copy["sample_digest"]==clean["sample_digest"]==EXPECTED
    assert scrambled["counts"]==copy["counts"]==clean["counts"]
    assert scrambled["unique_train_records_sampled"]==copy["unique_train_records_sampled"]==clean["unique_train_records_sampled"]==2009
    keys=("source","target","seed","context","batch","steps","threads","lr","objective","action_weight","decode_count","case_seed","baseline_seed","max_steps","decode_limit","lr_schedule","sampler","train_hashes","expected_dev_hashes")
    assert all(s[k]==c[k]==v[k] for k in keys)
    # Model config identical except variant and copy mode.
    assert {k:x for k,x in s["model_config"].items() if k not in ("variant","copy_mode")}=={k:x for k,x in c["model_config"].items() if k not in ("variant","copy_mode")}
    assert s["model_config"]["copy_mode"]=="scrambled" and c["model_config"]["copy_mode"]=="copy"
    for k in ("source_hashes","baseline_same_cases","selection","limits"):
        assert scrambled["dev"][k]==copy["dev"][k]==clean["dev"][k]
    out={"schema":"repair_r4_pointer_three_arm_summary_v1","cases":scrambled["dev"]["tasks"],
         "sample_digest":EXPECTED,"counts":scrambled["counts"],"same_case_baselines":scrambled["dev"]["baseline_same_cases"]}
    for name,r in (("vanilla",clean),("copy",copy),("scrambled",scrambled)):
        out[name]={"params":r["config"]["params"],"train_seconds":r["train_seconds"],"eval_seconds":r["eval_seconds"],
                   "median_positions_s":r["median_positions_s"],"last20_loss":sum(r["losses"][-20:])/20,
                   "dev":r["dev"]["model"],"generation":r["dev"]["generation"]}
    out["copy_minus_scrambled_hidden_pass"]=copy["dev"]["model"]["all"]["hidden_pass_rate_at_submit"]-scrambled["dev"]["model"]["all"]["hidden_pass_rate_at_submit"]
    out["note"]="Matched single-seed clean inputs and architecture controls; copy vs scrambled equal params/initialization; synthetic DEV aggregate only, no per-task pairing or final/real coding claim."
    return out
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("scrambled",type=Path);p.add_argument("copy",type=Path);p.add_argument("clean",type=Path);a=p.parse_args()
    print(json.dumps(audit(*[json.loads(x.read_text()) for x in (a.scrambled,a.copy,a.clean)]),indent=2,allow_nan=False))
