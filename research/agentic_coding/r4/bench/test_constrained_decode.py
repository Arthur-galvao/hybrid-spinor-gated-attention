import unittest
from collections import Counter
import torch
from constrained_decode import *
from model_eval import SOURCE
from repair_env import Task,Expr
from policies import public_rule

def task(split="dev"):
    return Task("p0123456",split,"op",{"a.py":Expr("SUB",2),"b.py":Expr("MIN",1)},
                {"a.py":Expr("ADD",2),"b.py":Expr("MIN",1)},("a.py",))

class Mock(torch.nn.Module):
    """Causal logits from visible prompt only; no private task references."""
    def __init__(self,policy,noncausal=False):
        super().__init__();self.policy=policy;self.noncausal=noncausal
    def forward(self,x):
        z=torch.full((*x.shape,V),-4.,device=x.device)
        for i,seq in enumerate(x.tolist()):
            raw=bytes(t for t in seq[1:] if t<256)
            marker=raw.find(b";N=")
            if marker<0:continue
            end=marker+3
            prompt=raw[:end].decode("utf8")
            target=[*self.policy(prompt).encode(),EOS]
            # Actual token sequence independent of later candidate bytes.
            for j in range(end,len(seq)):
                k=j-end;token=target[k] if k<len(target) else EOS
                z[i,j,token]=10.
            if self.noncausal and end+1<len(seq) and seq[end+1]<256:
                z[i,end,seq[end+1]]=11.
        return z

class ShapeOnlyMock(Mock):
    def forward(self,x):
        z=super().forward(x)
        # Causal mock with batch/sequence-shape-only numerical offset to all
        # logits. Natural shape comparisons would fail despite no future use.
        z=z+(x.shape[0]+x.shape[1])*.01
        return z

class Test(unittest.TestCase):
    def test_inventory_only(self):
        p="P=p0123456;files=a.py,b.py;fix=a.py:-5>-3,0>2,5>7;H=;N="
        q="P=pabcdef0;files=b.py,a.py;fix=b.py:-5>1,0>1,5>5;H=R:b.py:MAX:4;T:0/3:b.py=4,4,5;N="
        a=candidate_commands(p);b=candidate_commands(q)
        self.assertEqual(a,b);self.assertEqual(len(a),22)
        self.assertEqual(sum(c.startswith("R:") for c in a),2)
        self.assertEqual(sum(c.startswith("W:") for c in a),18)
        self.assertNotIn("R:z.py\n",a)
        self.assertIn("S:all\n",a);self.assertIn("T:all\n",a)
        self.assertEqual(len(candidate_commands(p.replace("a.py,b.py","a.py"))),12)
        for bad in [p.replace("a.py,b.py","a.py,a.py"),p.replace("a.py,b.py","../a.py"),
                    p.replace("a.py,b.py","a.py,b.py,c.py,d.py,e.py")]:
            with self.assertRaises(ValueError):candidate_commands(bad)
    def test_complete_command_score(self):
        p=RepairEnv(task()).prompt()
        model=Mock(lambda _: "W:b.py:k:4\n")
        cmd,counts=score_candidates(model,p)
        self.assertEqual(cmd,"W:b.py:k:4\n")
        self.assertEqual(counts["candidates_scored"],22)
        self.assertEqual(counts["legal_candidates"],22)
        self.assertEqual(counts["candidate_target_tokens"],sum(len(x.encode())+1 for x in candidate_commands(p)))
        self.assertGreater(counts["candidate_batch_positions"],0)
    def test_same_shape_prefix_sanity(self):
        p=RepairEnv(task()).prompt()
        cmd,c=score_candidates(ShapeOnlyMock(lambda _:"T:all\n"),p)
        self.assertEqual(cmd,"T:all\n")
        self.assertEqual(c["prefix_check_positions"],c["candidate_batch_positions"])
    def test_no_partial_context(self):
        p=RepairEnv(task()).prompt()
        cmd,c=score_candidates(Mock(public_rule),p,context=16)
        self.assertIsNone(cmd);self.assertEqual(c,{"context_limit":1})
    def test_causal_leak_rejected(self):
        with self.assertRaisesRegex(ValueError,"Causal/padding"):
            score_candidates(Mock(public_rule,noncausal=True),RepairEnv(task()).prompt())
    def test_closed_loop_and_paired(self):
        r=evaluate_paired(Mock(public_rule),[task()])
        self.assertEqual(r["unrestricted"]["all"]["hidden_pass_rate_at_submit"],1.)
        self.assertEqual(r["constrained"]["all"]["hidden_pass_rate_at_submit"],1.)
        self.assertEqual(r["constrained"]["all"]["mean_invalid_commands"],0.)
        self.assertEqual(r["paired_hidden_pass"]["both_pass"],1)
        self.assertEqual(r["constrained_compute"]["candidate_compute"]["candidates_scored"],88)
        self.assertEqual(r["constrained_compute"]["model_calls"],8) # 4 batches + 4 prefix checks
        self.assertEqual(r["baseline_same_cases"]["public_rule"]["all"]["hidden_pass_rate_at_submit"],1.)
    def test_nondev_rejected(self):
        with self.assertRaisesRegex(ValueError,"Dev tasks"):
            evaluate_paired(Mock(public_rule),[task("final")])
    def test_pair_table(self):
        a=[("op",{"hidden_pass":True}),("k",{"hidden_pass":False}),("op",{"hidden_pass":False})]
        b=[("op",{"hidden_pass":False}),("k",{"hidden_pass":True}),("op",{"hidden_pass":False})]
        self.assertEqual(paired(a,b),{"both_pass":0,"unrestricted_only":1,"constrained_only":1,"both_fail":1})
if __name__=="__main__":
    torch.set_num_threads(1);unittest.main()
