"""Post-run descriptive paired aggregate, no per-task or model data read."""
import json,math,argparse
from pathlib import Path
def audit(s):
    assert s["schema"]=="repair_r4_constrained_paired_v1" and s["split"]=="dev" and s["cases"]==24
    a=s["unrestricted"]["all"];b=s["constrained"]["all"];paired=s["paired_hidden_pass"]
    assert sum(paired.values())==24
    assert round(24*a["hidden_pass_rate_at_submit"])==paired["both_pass"]+paired["unrestricted_only"]==2
    assert round(24*b["hidden_pass_rate_at_submit"])==paired["both_pass"]+paired["constrained_only"]
    assert b["mean_invalid_commands"]==0
    nc=paired["unrestricted_only"]+paired["constrained_only"]
    p=min(1.,2*sum(math.comb(nc,k) for k in range(min(paired["unrestricted_only"],paired["constrained_only"])+1))/2**nc) if nc else 1.
    u=s["unrestricted_compute"];c=s["constrained_compute"]
    return {"cases":24,"unrestricted":a,"constrained":b,"paired":paired,"paired_exact_mcnemar_p_descriptive":p,
            "compute_ratios":{"wall_seconds":c["wall_seconds"]/u["wall_seconds"],"model_calls":c["model_calls"]/u["model_calls"],
                              "processed_positions":c["processed_positions"]/u["processed_positions"]},
            "unrestricted_compute":u,"constrained_compute":c,"same_case_random_repair":s["baseline_same_cases"]["random_repair"]["all"],
            "note":"Small dev-only paired inference scaffolding experiment, no architecture or final claim."}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("aggregate",type=Path);a=p.parse_args()
    print(json.dumps(audit(json.loads(a.aggregate.read_text())),allow_nan=False,indent=2))
