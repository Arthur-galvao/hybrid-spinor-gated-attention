import json,tempfile,unittest
from pathlib import Path
import torch
from model_eval import *
from repair_env import Expr
from policies import public_rule
from test_repair_env import fixture

class MockModel(torch.nn.Module):
    def __init__(self,policy,termination="newline"):
        super().__init__();self.policy=policy;self.termination=termination
    def forward(self,x):
        z=torch.zeros((1,x.shape[1],V),dtype=torch.float,device=x.device)
        s=bytes(x[0,1:].tolist()).decode("utf8",errors="ignore")
        boundary=s.index(";N=")+3
        prompt,text=s[:boundary],s[boundary:]
        target=self.policy(prompt)
        if self.termination=="eos":target=target.rstrip("\n")
        b=target.encode()
        k=len(text.encode())
        nxt=b[k] if k<len(b) else EOS
        z[0,-1,nxt]=10.
        return z
class Special(torch.nn.Module):
    def forward(self,x):
        z=torch.zeros((1,x.shape[1],V),device=x.device);z[0,-1,PAD]=10.;return z
class Nan(torch.nn.Module):
    def forward(self,x):
        return torch.full((1,x.shape[1],V),float("nan"))
class TestModel(unittest.TestCase):
    def test_perfect_closed_loop(self):
        model=MockModel(public_rule);model.train()
        report=evaluate_tasks(model,[fixture()],context=256)
        self.assertTrue(model.training)
        a=report["model"]["all"]
        self.assertEqual(a["hidden_pass_rate_at_submit"],1.)
        self.assertEqual(a["exact_patch_rate"],1.)
        self.assertEqual(a["mean_steps"],4.)
        self.assertEqual(a["mean_invalid_commands"],0.)
        self.assertEqual(report["generation"]["overall"]["terminated_valid_command_rate"],1.)
        self.assertEqual(report["baseline_same_cases"]["public_rule"]["all"]["hidden_pass_rate_at_submit"],1.)
        text=json.dumps(report)
        self.assertNotIn("p0123456",text);self.assertNotIn("W:a.py",text)
    def test_eos_completion(self):
        q=evaluate_tasks(MockModel(public_rule,"eos"),[fixture()],context=256)
        self.assertEqual(q["generation"]["overall"]["counts"]["eos"],4)
        self.assertEqual(q["model"]["all"]["hidden_pass_rate_at_submit"],1.)
    def test_injection_invalid(self):
        q=evaluate_tasks(MockModel(lambda _:"W:../x.py:k:2\n"),[fixture()],context=512,max_steps=3)
        self.assertEqual(q["generation"]["overall"]["counts"]["malformed"],3)
        self.assertEqual(q["model"]["all"]["mean_invalid_commands"],3)
        self.assertEqual(q["model"]["all"]["submit_rate"],0.)
    def test_valid_path_syntax_invalid_inventory(self):
        q=evaluate_tasks(MockModel(lambda _:"R:z.py\n"),[fixture()],context=512,max_steps=2)
        self.assertEqual(q["generation"]["overall"]["terminated_valid_command_rate"],1.)
        self.assertEqual(q["model"]["all"]["mean_invalid_commands"],2)
    def test_no_submit(self):
        q=evaluate_tasks(MockModel(lambda _:"R:a.py\n"),[fixture()],context=512,max_steps=3)
        a=q["model"]["all"]
        self.assertEqual(a["submit_rate"],0.);self.assertEqual(a["step_limit_rate"],1.)
        self.assertEqual(a["hidden_pass_rate_at_submit"],0.)
        self.assertEqual(a["mean_invalid_commands"],0.)
    def test_hidden_only_failure(self):
        def policy(p):
            # Fix intended file then corrupt distractor; public tests pass but submit fails.
            _,_,_,events,_=__import__("policies").parse_public(p)
            if not events:return "R:a.py\n"
            if len(events)==1:return "W:a.py:op:ADD\n"
            if len(events)==2:return "W:b.py:k:4\n"
            if len(events)==3:return "T:all\n"
            return "S:all\n"
        q=evaluate_tasks(MockModel(policy),[fixture()],context=256)
        a=q["model"]["all"]
        self.assertEqual(a["submit_rate"],1.)
        self.assertEqual(a["hidden_pass_rate_at_submit"],0.)
        self.assertEqual(a["exact_patch_rate"],0.)
        self.assertEqual(a["mean_tests"],1.)
        self.assertEqual(a["mean_invalid_commands"],0.)
    def test_token_limit_no_partial_execution(self):
        q=evaluate_tasks(MockModel(lambda _:"W:a.py:op:ADD"),[fixture()],context=256,max_steps=2,max_tokens=4)
        self.assertEqual(q["generation"]["overall"]["counts"]["token_limit"],2)
        self.assertEqual(q["model"]["all"]["mean_invalid_commands"],2)
        self.assertEqual(q["model"]["all"]["hidden_pass_rate_at_submit"],0.)
    def test_special_and_nan(self):
        q=evaluate_tasks(Special(),[fixture()],context=256,max_steps=1)
        self.assertEqual(q["generation"]["overall"]["counts"]["special_token"],1)
        with self.assertRaises(ValueError):evaluate_tasks(Nan(),[fixture()],context=256,max_steps=1)
    def test_context_no_truncation(self):
        q=evaluate_tasks(Nan(),[fixture()],context=16)
        self.assertEqual(q["generation"]["overall"]["counts"]["context_limit"],1)
        self.assertEqual(q["model"]["all"]["context_limit_rate"],1.)
        self.assertEqual(q["generation"]["overall"]["attempted"],0)
    def test_final_route_rejected(self):
        t=fixture("final")
        with self.assertRaisesRegex(ValueError,"Dev tasks"):
            evaluate_tasks(MockModel(public_rule),[t])
        with self.assertRaisesRegex(ValueError,"dev route"):
            load_dev_tasks("/does/not/exist",split="final")
        with self.assertRaisesRegex(ValueError,"train route"):
            load_train_oracle("/does/not/exist",source="real")
    def test_explicit_train_dev_loaders(self):
        # Only train/dev source files; original fixture final is never read by adapter.
        root=Path(__file__).resolve().parent
        tr,h=load_train_oracle(root,SOURCE);d,hh=load_dev_tasks(root,SOURCE)
        self.assertEqual(len(tr),6400);self.assertEqual(len(d),400)
        self.assertTrue(all("final" not in k for k in (h|hh)))
        self.assertTrue(all(t.split=="dev" for t in d))
        self.assertEqual([x.project for x in choose_cases(d,10,42)],[x.project for x in choose_cases(d,10,42)])
        self.assertEqual(Counter(t.category for t in choose_cases(d,10,42)),{"op":5,"k":5})
if __name__=="__main__":
    torch.set_num_threads(1);unittest.main()
