import json,hashlib,re,unittest
from pathlib import Path
from unittest.mock import patch
from collections import Counter
import numpy as np
import repair_env as e
from repair_env import Expr,Task,RepairEnv,OPS,KS,PUBLIC_X,HIDDEN_X,apply,parse_command
from policies import public_rule,oracle_script,rollout,solve_spec,parse_public
from generate_tasks import deserialize,canonical
ROOT=Path(__file__).resolve().parent

def fixture(split="dev"):
    return Task("p0123456",split,"op",{"a.py":Expr("SUB",2),"b.py":Expr("MIN",1)},
                {"a.py":Expr("ADD",2),"b.py":Expr("MIN",1)},("a.py",))

class Test(unittest.TestCase):
    def test_finite_signatures(self):
        domain=[Expr(op,k) for op in OPS for k in KS]
        self.assertEqual(len(domain),20)
        self.assertFalse(set(PUBLIC_X)&set(HIDDEN_X))
        for xx in (PUBLIC_X,HIDDEN_X):
            self.assertEqual(len({tuple(apply(f,x) for x in xx) for f in domain}),20)
            self.assertTrue(all(-24<=apply(f,x)<=24 for f in domain for x in xx))
        for f in domain:
            self.assertEqual(solve_spec(tuple((x,apply(f,x)) for x in PUBLIC_X)),f)
        with self.assertRaises(ValueError):Expr("DIV",1)
        with self.assertRaises(ValueError):Expr("ADD",True)
        with self.assertRaises(ValueError):apply(Expr("ADD",1),100)
    def test_parser(self):
        for cmd in ["R:a.py","W:a.py:op:ADD\n","W:a.py:k:4","T:all\n","S:all"]:
            self.assertIsNotNone(parse_command(cmd))
        for cmd in ["python foo.py","R:../a.py","R:a.py\nT:all","R:a.py;T:all","W:a.py:op:exec",
                    "W:a.py:k:0","W:a.py:k:5","W:a.py:k:+1","W:a.py:k:1\r\n",
                    " W:a.py:k:1","T:all ","S:all\n\n","R:é.py","R:"+"a"*100,None]:
            self.assertIsNone(parse_command(cmd))
    def test_hidden_untouched_until_submit(self):
        t=fixture();calls=[];orig=e.apply
        def log(expr,x):
            calls.append(x);return orig(expr,x)
        with patch.object(e,"apply",log):
            env=RepairEnv(t)
            self.assertNotIn("SUB",env.prompt()) # initial expression only read result
            with self.assertRaises(RuntimeError):env.score()
            self.assertEqual(env.step("R:a.py"),"R:a.py:SUB:2")
            self.assertEqual(env.step("W:a.py:op:ADD"),"W:a.py:op:ADD:ok")
            self.assertEqual(env.step("T:all"),"T:3/3:a.py=-3,2,7")
            self.assertFalse(set(calls)&set(HIDDEN_X))
            self.assertEqual(env.step("S:all"),"S:pass")
            self.assertTrue(set(HIDDEN_X)<=set(calls))
            self.assertTrue(env.score()["hidden_pass"]);self.assertTrue(env.score()["exact_patch"])
            self.assertEqual(env.score()["steps"],4)
            with self.assertRaises(RuntimeError):env.step("T:all")
    def test_invalid_no_side_effect(self):
        env=RepairEnv(fixture())
        for x in ["W:a.py:k:9","W:z.py:op:ADD","R:a.py\nS:all","x\nSECRET"]:
            self.assertTrue(env.step(x).startswith("E:"))
        self.assertNotIn("SECRET",env.prompt())
        self.assertEqual(env.step("R:a.py"),"R:a.py:SUB:2")
        self.assertEqual(env.step("S:all"),"S:fail")
        self.assertEqual(env.score()["invalid_commands"],4);self.assertFalse(env.score()["exact_patch"])
    def test_timeout_no_hidden(self):
        t=fixture();calls=[];orig=e.apply
        with patch.object(e,"apply",lambda expr,x:(calls.append(x) or orig(expr,x))):
            env=RepairEnv(t,max_steps=2)
            env.step("R:a.py");env.step("T:all")
            self.assertTrue(env.done);self.assertFalse(env.score()["submitted"])
            self.assertIsNone(env.score()["hidden_pass_count"]);self.assertFalse(set(calls)&set(HIDDEN_X))
    def test_context_limit_no_model_no_hidden(self):
        t=fixture();calls=[];orig=e.apply
        with patch.object(e,"apply",lambda expr,x:(calls.append(x) or orig(expr,x))):
            trace,s=rollout(t,lambda prompt:self.fail("Oversized prompt reached policy"),context_limit=16)
            self.assertFalse(trace);self.assertEqual(s["terminal"],"context_limit")
            self.assertIsNone(s["hidden_pass_count"]);self.assertFalse(set(calls)&set(HIDDEN_X))
    def test_distractor_hidden_regression(self):
        env=RepairEnv(fixture())
        env.step("W:a.py:op:ADD");env.step("W:b.py:k:4")
        self.assertEqual(env.step("T:all"),"T:3/3:a.py=-3,2,7")
        self.assertEqual(env.step("S:all"),"S:fail")
        self.assertFalse(env.score()["exact_patch"]);self.assertFalse(env.score()["hidden_pass"])
    def test_public_policy(self):
        t=fixture();trace,s=rollout(t,public_rule)
        self.assertTrue(s["hidden_pass"]);self.assertEqual([x["action"] for x in trace],list("RWTS"))
        self.assertTrue(all(x["completion"]==public_rule(x["prompt"]) for x in trace))
        self.assertEqual(len(oracle_script(t)),4)
        with self.assertRaises(TypeError):t.initial["a.py"]=Expr("ADD",1)
    def test_two_faults(self):
        t=Task("p0123456","final","op+k",{"a.py":Expr("SUB",3)},{"a.py":Expr("ADD",2)},("a.py",))
        trace,s=rollout(t,public_rule)
        self.assertEqual([x["action"] for x in trace],list("RWWTS"));self.assertTrue(s["hidden_pass"])
    def test_data_provenance_and_replay(self):
        stats=json.loads((ROOT/"task_stats.json").read_text());base=json.loads((ROOT/"baseline_stats.json").read_text())
        seen=set();projects=set()
        for split in ("train","dev","final"):
            f=ROOT/f"private_{split}_tasks.jsonl"
            self.assertEqual(hashlib.sha256(f.read_bytes()).hexdigest(),stats["splits"][split]["sha256"])
            data=[deserialize(json.loads(l)) for l in f.read_text().splitlines()]
            self.assertEqual(len(data),stats["splits"][split]["tasks"])
            if split=="final":self.assertEqual(len({t.category for t in data}),4)
            else:self.assertEqual(Counter(t.category for t in data),{"op":len(data)//2,"k":len(data)//2})
            for t in data:
                self.assertNotIn(t.project,projects);projects.add(t.project)
                key=canonical(t);self.assertNotIn(key,seen);seen.add(key)
                fields=[sum((t.initial[f].op!=t.goals[f].op,t.initial[f].k!=t.goals[f].k)) for f in t.targets]
                self.assertEqual(sum(fields),1 if split!="final" else 2)
                self.assertEqual(len(t.initial)-len(t.targets),2 if split=="final" else int(len(t.initial)>len(t.targets)))
            # Only train/dev oracle traces; do not read/produce final trace examples.
            if split in ("train","dev"):
                rows=[json.loads(l) for l in (ROOT/f"{split}_oracle.jsonl").read_text().splitlines()]
                groups={}
                for r in rows:groups.setdefault(r["project"],[]).append(r)
                self.assertEqual(set(groups),{t.project for t in data})
                for t in data:
                    env=RepairEnv(t)
                    rs=groups[t.project];self.assertEqual(len(rs),4)
                    for i,r in enumerate(rs,1):
                        self.assertEqual(r["id"],t.project+f"-{i}")
                        self.assertEqual(r["prompt"],env.prompt())
                        self.assertEqual(r["completion"],public_rule(r["prompt"]))
                        self.assertNotIn("observation",r)
                        self.assertLessEqual(len(r["prompt"].encode())+2+32,512)
                        env.step(r["completion"])
                    self.assertTrue(env.score()["hidden_pass"])
                arr=ROOT/f"{split}_oracle.npy"
                a=np.asarray([b for r in rows for b in [257,*(r["prompt"]+r["completion"]).encode(),258]],np.uint16)
                self.assertTrue(np.array_equal(a,np.load(arr,allow_pickle=False)))
                self.assertEqual(hashlib.sha256(arr.read_bytes()).hexdigest(),base["oracle_traces"][split]["array_sha256"])
                self.assertEqual(Counter(r["action"] for r in rows),{a:len(data) for a in "RWTS"})
        self.assertFalse((ROOT/"final_oracle.jsonl").exists())
        self.assertEqual(len(projects),2400)
if __name__=="__main__":unittest.main()
