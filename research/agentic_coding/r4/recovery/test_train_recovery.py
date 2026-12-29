import tempfile,unittest,json
from pathlib import Path
import torch
import torch.nn.functional as F
from train_recovery import *

ROOT=Path(__file__).resolve().parents[1]
class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows,cls.hashes=load_recovery_train(ROOT/"recovery",SOURCE)
    def test_mask_objective_and_counts(self):
        ids,t=sample_batch(self.rows,4,256,601,0)
        ids2,u=sample_batch(self.rows,4,256,601,0)
        self.assertEqual(ids,ids2);self.assertTrue(all(torch.equal(a,b) for a,b in zip(t,u)))
        x,y,v,c,a=t
        z=torch.randn(4,256,V,generator=torch.Generator().manual_seed(1),requires_grad=True)
        l=masked_loss(z,y,v,c,a,"completion_action",1.)
        self.assertTrue(torch.equal(l,F.cross_entropy(z[c],y[c])+F.cross_entropy(z[a],y[a])))
        l.backward();self.assertTrue(torch.all(z.grad[~c]==0))
        counts=empty_counts();update_counts(counts,ids,self.rows,t,"completion_action",1.)
        self.assertEqual(counts["records"],4);self.assertEqual(sum(counts["record_types"].values()),4)
        self.assertEqual(sum(counts["scenarios"].values()),4)
        self.assertEqual(counts["supervised_positions"],int(c.sum()))
        self.assertEqual(counts["aux_action_positions"],4)
        self.assertEqual(record_digest("00"*32,0,ids,self.rows,t),record_digest("00"*32,0,ids2,self.rows,u))
    def test_checkpoint_mock_integrity(self):
        ids,t=sample_batch(self.rows,2,256,601,0);counts=empty_counts()
        update_counts(counts,ids,self.rows,t,"completion_action",1.)
        digest=record_digest("00"*32,0,ids,self.rows,t)
        conf={"steps":2,"batch":2,"context":256,"seed":601,"objective":"completion_action","action_weight":1.}
        # Mock tensors only, no optimizer step or model training.
        state={"config":conf,"step":1,"model":{"x":torch.tensor([1.])},"optimizer":{},
               "rng":torch.get_rng_state(),"times":[1.],"losses":[1.],"counts":counts,
               "sample_digest":digest,"sampled_indices":ids}
        with tempfile.TemporaryDirectory() as d:
            cp=Path(d)/"checkpoint.pt";atomic_checkpoint(cp,state)
            self.assertEqual(load_checkpoint(cp,conf,self.rows)["sample_digest"],digest)
            state["sampled_indices"]=[0,0];atomic_checkpoint(cp,state)
            with self.assertRaisesRegex(ValueError,"sampler/digest"):load_checkpoint(cp,conf,self.rows)
    def test_source_and_origin_hashes(self):
        self.assertEqual(len(self.rows),12800)
        self.assertTrue(all(r["split"]=="train" for r in self.rows))
        payload=approval_payload(ROOT/"recovery",ROOT/"env")
        self.assertEqual(payload["source"],SOURCE)
        self.assertEqual(payload["train_hashes"],self.hashes)
        self.assertIn("private_train_tasks.jsonl",payload["original_train_hashes"])
        self.assertIn("private_dev_tasks.jsonl",payload["expected_dev_hashes"])
        self.assertTrue(all("final" not in k for x in ("train_hashes","original_train_hashes","expected_dev_hashes") for k in payload[x]))
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"approval.json";p.write_text(json.dumps(dict(payload,approved=True)))
            self.assertEqual(verify_approval(p,payload),sha256(p))
            p.write_text(json.dumps(dict(payload,approved=False)))
            with self.assertRaises(ValueError):verify_approval(p,payload)
    def test_dev_declaration_only(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/"task_stats.json").write_text(json.dumps({"splits":{"dev":{"sha256":"a"*64}}}))
            h=expected_dev_hashes(p);self.assertEqual(h["private_dev_tasks.jsonl"],"a"*64)
            self.assertFalse((p/"private_dev_tasks.jsonl").exists())
    def test_same_schedule_as_clean(self):
        self.assertEqual(lr_schedule(0,600,.003),.0001)
        self.assertAlmostEqual(lr_schedule(30,600,.003),.003)
        self.assertLess(lr_schedule(599,600,.003),.00031)
if __name__=="__main__":torch.set_num_threads(1);unittest.main()
