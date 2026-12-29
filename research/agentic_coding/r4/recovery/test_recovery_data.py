import json,shutil,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from collections import Counter
import numpy as np
from recovery_data import *
import repair_env
from repair_env import Expr,Task,PUBLIC_X,HIDDEN_X,apply

def fixture(category="op",distractor=1,initial_op="SUB",split="train"):
    initial={"a.py":Expr(initial_op,2)} if category=="op" else {"a.py":Expr("ADD",3)}
    goals={"a.py":Expr("ADD",2)}
    if distractor:initial["b.py"]=goals["b.py"]=Expr("MIN",distractor)
    return Task("p0123456",split,category,initial,goals,("a.py",))

class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stats=json.loads((ROOT/"recovery_stats.json").read_text())
        cls.rows,cls.hashes=load_recovery_train(ROOT,SOURCE)
    def test_causal_legal_public_teacher(self):
        for cat in ("op","k"):
            for scenario in SCENARIOS:
                t=fixture(cat);calls=[];original_apply=repair_env.apply
                original_teacher=assert_safe_teacher
                def logged(expr,x):
                    calls.append(x);return original_apply(expr,x)
                def checked(prompt,command):
                    self.assertFalse(set(calls)&set(HIDDEN_X),"Hidden test evaluated before teacher target")
                    return original_teacher(prompt,command)
                with patch.object(repair_env,"apply",logged),patch("recovery_data.assert_safe_teacher",checked):
                    tr=recovery_rollout(t,scenario)
                self.assertTrue(set(HIDDEN_X)<=set(calls)) # only successful terminal S
                self.assertEqual(tr[-1]["action"],"S")
                p=tr[0]["prompt"]
                if scenario=="invalid_read":
                    self.assertIn("E:path:",p);self.assertEqual(tr[0]["action"],"R")
                elif scenario=="invalid_write_failed_test":
                    self.assertIn("E:path:",p);self.assertIn("T:",p);self.assertNotIn("T:3/3:",p)
                    self.assertEqual(tr[0]["action"],"R")
                else:
                    self.assertIn("W:",p);self.assertIn("T:",p);self.assertNotIn("T:3/3:",p)
                    self.assertEqual(tr[0]["action"],"W")
                for r in tr:
                    self.assertEqual(r["completion"],public_rule(r["prompt"]))
                    self.assertTrue(fits(r));self.assertNotIn("observation",r)
    def test_hidden_distractor_invariance(self):
        # Different hidden irrelevant expression produces identical public prefixes and labels.
        for s in SCENARIOS:
            a=recovery_rollout(fixture(distractor=1),s)
            b=recovery_rollout(fixture(distractor=4),s)
            self.assertEqual(a,b)
        # Before initial read, hidden faulty op changes but first corrective read is invariant.
        a=recovery_rollout(fixture(initial_op="SUB"),"invalid_read")[0]
        b=recovery_rollout(fixture(initial_op="MUL"),"invalid_read")[0]
        self.assertEqual((a["prompt"],a["completion"]),(b["prompt"],b["completion"]))
    def test_every_selected_label_legal_and_submit_after_pass(self):
        seen=set()
        for r in self.rows:
            project,files,requirements,events,known=parse_public(r["prompt"])
            self.assertEqual(project,r["project"])
            c=parse_command(r["completion"]);self.assertIsNotNone(c)
            if c[0] in ("R","W"):self.assertIn(c[1],files)
            if c[0]=="S":
                count=sum(len(v) for v in requirements.values())
                self.assertTrue(events[-1].startswith(f"T:{count}/{count}:"))
                for f,spec in requirements.items():
                    self.assertIn(f,known)
                    self.assertTrue(all(apply(known[f],x)==y for x,y in spec))
            if r["record_type"]=="recovery":
                self.assertTrue(any(e.startswith("E:path:") or e.startswith("T:") and not e.startswith("T:3/3:") for e in events))
                self.assertGreater(r["novice_steps"],0)
                self.assertGreater(r["step"],r["novice_steps"])
            else:self.assertEqual(r["novice_steps"],0)
            key=(r["prompt"],r["completion"]);self.assertNotIn(key,seen);seen.add(key)
    def test_exact_balance_and_source(self):
        self.assertEqual(len(self.rows),12800)
        self.assertEqual(Counter((r["record_type"],r["action"],r["category"]) for r in self.rows),
                         Counter({(t,a,c):800 for t in ("clean","recovery") for a in "RWTS" for c in ("op","k")}))
        tasks,clean,hashes=load_existing_train(ENV)
        self.assertEqual({r["project"] for r in self.rows},{t.project for t in tasks})
        original={r["id"]:(r["prompt"],r["completion"]) for r in clean}
        selected={r["id"]:(r["prompt"],r["completion"]) for r in self.rows if r["record_type"]=="clean"}
        self.assertEqual(original,selected);self.assertEqual(hashes,self.stats["source_hashes"])
        self.assertLessEqual(self.stats["max_prompt_bytes"]+2+32,256)
        self.assertEqual(self.stats["context_filtered_records"],{})
        self.assertEqual(self.stats["candidate_recovery_pool"],17600)
    def test_deterministic_replay_without_dev_final_files(self):
        # Copy ONLY train raw files and aggregate source metadata. This directory
        # has no dev or final raw data; complete regeneration must still succeed.
        names=("private_train_tasks.jsonl","task_stats.json","train_oracle.jsonl","train_oracle.npy","baseline_stats.json")
        with tempfile.TemporaryDirectory() as td:
            base=Path(td);inp=base/"env";inp.mkdir();out=base/"out"
            for n in names:shutil.copyfile(ENV/n,inp/n)
            s=generate(inp,out)
            self.assertEqual(s,self.stats)
            self.assertFalse(any("dev" in p.name or "final" in p.name for p in inp.iterdir()))
            self.assertEqual(sha256(out/"train_recovery_mix.npy"),self.stats["array_sha256"])
            self.assertEqual(sha256(out/"train_recovery_mix.jsonl"),self.stats["jsonl_sha256"])
    def test_split_rejection_and_source(self):
        with self.assertRaises(ValueError):recovery_rollout(fixture(split="dev"),"invalid_read")
        with self.assertRaises(ValueError):recovery_rollout(fixture(split="final"),"invalid_read")
        with self.assertRaises(ValueError):load_recovery_train(ROOT,"repair_r4")
if __name__=="__main__":unittest.main()
