"""Unit/mocked-data one-step smoke. No actual R3 corpus or final read."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import train_workflow as w
from workflow_eval import BOS,EOS,CHOICES,sha256

def row(i,split,revision=1,action="R",motif=None):
    p=f"p{i:07x}"
    reply={"R":"R:a.py\n","W":"W:a.py:2:Y\n","T":"T:a.py:2\n","S":"S:a.py:2\n"}[action]
    return dict(id=p,project=p,split=split,prompt=f"P={p};G=ab/XY;H=r:a:{revision}:Q;N=",
                completion=reply,action=action,choices=list(CHOICES),motifs=[motif] if motif else [])

def fixture(path):
    stats={"contexts":{"128":{}}}
    for split,rows in (("train",[row(10,"train",11)]),("dev",[row(20,"dev",21),row(21,"dev",22,"W","testfail")])):
        stem=f"{split}_128"
        (path/(stem+".jsonl")).write_text("".join(json.dumps(r)+"\n" for r in rows))
        np.save(path/(stem+".npy"),np.asarray([t for r in rows for t in [BOS,*(r["prompt"]+r["completion"]).encode(),EOS]],np.uint16))
        info=dict(sha256=sha256(path/(stem+".npy")),records=len(rows),
                  actions={a:sum(r["action"]==a for r in rows) for a in CHOICES})
        info.update({k:0. for k in ("last_event_action","last_event_exact","last_relevant_action","last_relevant_exact","oracle_exact")})
        stats["contexts"]["128"][split]=info
    (path/"workflow_stats.json").write_text(json.dumps(stats))

class TestWorkflowTrainer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_schedule_and_require_exact_ratio(self):
        for name,n in (("workflow_only",8),("code1_workflow1",4),("code3_workflow1",2)):
            self.assertEqual(sum(w.select_stream(name,i)=="workflow" for i in range(8)),n)
        args=w.parser().parse_args(["--source","workflow_r3","--name","transformer","--seed","101",
                                    "--schedule","code1_workflow1","--objective","completion_action","--steps","3"])
        with self.assertRaisesRegex(ValueError,"divisible"):w.validate_args(args)
        args.steps=4;w.validate_args(args)
        args.source="final"
        with self.assertRaisesRegex(ValueError,"source"):w.validate_args(args)

    def test_actual_counts_masks_and_duplicated_action_term(self):
        rows=[row(1,"train")]
        x,y,v,c,a=w.agent_batch(rows,2,128,101,0)
        n=w.counts_zero()
        w.update_counts(n,"workflow",x,v,c,a,"completion_action",1.)
        w.update_counts(n,"code",x)
        self.assertEqual(n["total_positions"],512)
        self.assertEqual(n["workflow_valid"],int(v.sum()))
        self.assertEqual(n["workflow_padding"],256-int(v.sum()))
        self.assertEqual(n["supervised_positions"],256+int(c.sum()))
        self.assertEqual(n["aux_action_positions"],2)
        n=w.counts_zero();w.update_counts(n,"workflow",x,v,c,a,"record_lm",0.)
        self.assertEqual(n["supervised_positions"],int(v.sum()))
        self.assertEqual(n["aux_action_positions"],0)
        n=w.counts_zero();w.update_counts(n,"workflow",x,v,c,a,"completion_action",0.)
        self.assertEqual(n["aux_action_positions"],0)

    def test_pair_sampler_and_digest(self):
        rows=[row(i,"train",i) for i in range(1,31)]
        a=w.agent_batch(rows,3,128,101,7)
        b=w.agent_batch(rows,3,128,101,7)
        self.assertTrue(all(torch.equal(i,j) for i,j in zip(a,b)))
        digest=w.digest_batch("00"*32,7,"workflow",*a)
        self.assertEqual(digest,w.digest_batch("00"*32,7,"workflow",*b))
        self.assertNotEqual(digest,w.digest_batch("00"*32,8,"workflow",*b))

    def test_code_loader_only_named_train_dev(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            for stem in ("code_train","code_val"):np.save(p/(stem+".npy"),np.arange(300,dtype=np.uint16)%260)
            arrays,hashes=w.load_code_train_dev(p,128)
            self.assertEqual(set(arrays),{"code_train","code_val"})
            self.assertEqual(set(hashes),{"code_train.npy","code_val.npy"})

    def test_mocked_data_one_step_cli_and_safe_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            base=Path(d);data=base/"data";data.mkdir();fixture(data)
            # No actual R3 data paths, code data, or final files exist in this fixture.
            out=base/"out"
            command=[sys.executable,str(Path(w.__file__)),"--source","workflow_r3","--name","transformer",
                     "--seed","101","--schedule","workflow_only","--objective","completion_action",
                     "--target","250000","--context","128","--steps","1","--batch","1","--threads","1",
                     "--eval-every","1","--decode-count","0","--data",str(data),"--out",str(out)]
            done=subprocess.run(command,capture_output=True,text=True,timeout=90)
            self.assertEqual(done.returncode,0,done.stderr)
            run_dir=next(out.iterdir())
            report=json.loads((run_dir/"report.json").read_text())
            self.assertEqual(report["counts"]["total_positions"],128)
            self.assertEqual(report["counts"]["workflow_steps"],1)
            self.assertEqual(report["counts"]["aux_action_positions"],1)
            self.assertEqual(report["trace"][-1]["dev"]["n"],2)
            self.assertIn("motif",report["trace"][-1]["dev"]["groups"])
            self.assertEqual(report["config"]["code_hashes"],{})
            self.assertTrue(all("final" not in k for k in report["config"]["data_hashes"]))
            text=json.dumps(report)
            self.assertNotIn("p0000014",text)
            self.assertNotIn("R:a.py",text)
            checkpoint=w.read_checkpoint(run_dir/"checkpoint.pt",report["config"])
            self.assertEqual(checkpoint["step"],1)
            self.assertEqual(checkpoint["sample_digest"],report["sample_digest"])
            bad=dict(report["config"],seed=102)
            with self.assertRaisesRegex(ValueError,"provenance"):w.read_checkpoint(run_dir/"checkpoint.pt",bad)

if __name__=="__main__":unittest.main(verbosity=2)
