"""Regression tests for chronological features and label-independent prefix construction."""
from prepare_trajectories import records,action
import json
def user(x):return {"role":"user","content":x}
def assistant(cmd,cid):
    return {"role":"assistant","tool_calls":[{"id":cid,"function":{"name":"bash","arguments":json.dumps({"command":cmd})}}]}
def tool(cid,x):return {"role":"tool","tool_call_id":cid,"content":x}
def row(msgs):return {"trajectory_id":"test","repository":"test/test","messages":msgs}
for T in (128,256,512):
    base=[user("Repair long task: "+"x"*500),assistant("cat previous.py","c0"),tool("c0","observed output "+"y"*400)]
    short=list(records(row(base+[assistant("ls","c1")]),T))[-1]
    long=list(records(row(base+[assistant("pytest "+"z"*1000,"c1")]),T))[-1]
    assert short["prompt"]==long["prompt"],"Target length/class leaked into prefix"
    assert short["completion"]!=long["completion"]
    assert not list(records(row([assistant("ls","c1"),user("future-secret")]),T))
    future=list(records(row(base+[assistant("ls","c1"),user("FUTURE_SECRET")]),T))
    assert all("FUTURE_SECRET" not in x["prompt"] for x in future)
    siblings=assistant("ls","c1")
    siblings["tool_calls"]+=assistant("cat secret_sibling.py","c2")["tool_calls"]
    parts=list(records(row(base+[siblings]),T))
    assert parts[-1]["prompt"]==parts[-2]["prompt"],"Sibling target leaked as context"
    assert all(len((x['prompt']+x['completion']).encode())+2<=T for x in parts)
    print(f"context {T}: target-length/class invariance, future-user exclusion, sibling exclusion, budget passed")
for c,x in {"echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && cat patch.txt":"S","pytest tests":"T","sed -i s/a/b/g file":"W","sed -n '1,30p' file":"R","git diff":"R","python hello.py":"O","pytest && touch f":"O"}.items():
    assert action(c)==x
print("7 heuristic action cases passed")
