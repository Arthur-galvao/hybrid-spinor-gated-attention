import tempfile,unittest,json
from pathlib import Path
import torch
import torch.nn.functional as F
from train_repair import *

ROOT=Path(__file__).resolve().parents[1]
class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows,cls.hashes=load_train_oracle(ROOT/"env",SOURCE)
    def test_masks_sampler_and_actual_counts(self):
        ids,t=sample_batch(self.rows,4,256,601,0)
        ids2,u=sample_batch(self.rows,4,256,601,0)
        self.assertEqual(ids,ids2);self.assertTrue(all(torch.equal(x,y) for x,y in zip(t,u)))
        x,y,v,c,a=t
        self.assertEqual(x.shape,(4,256))
        self.assertEqual(int(a.sum()),4)
        self.assertTrue(torch.all(c<=v) and torch.all(a<=c))
        for j,i in enumerate(ids):
            r=self.rows[i];prefix=[BOS,*r["prompt"].encode()];response=[*r["completion"].encode(),EOS]
            seq=prefix+response;n=len(seq)-1
            self.assertEqual(x[j,:n].tolist(),seq[:-1]);self.assertEqual(y[j,:n].tolist(),seq[1:])
            self.assertEqual(int(c[j].sum()),len(response));self.assertEqual(y[j,a[j]].item(),ord(r["action"]))
        counts=empty_counts();update_counts(counts,ids,self.rows,t,"completion_action",1.)
        self.assertEqual(counts["records"],4);self.assertEqual(counts["processed_positions"],1024)
        self.assertEqual(counts["supervised_positions"],int(c.sum()));self.assertEqual(counts["aux_action_positions"],4)
        self.assertEqual(sum(counts["categories"].values()),4)
        self.assertEqual(record_digest("00"*32,0,ids,self.rows,t),record_digest("00"*32,0,ids2,self.rows,u))
        self.assertNotEqual(record_digest("00"*32,0,ids,self.rows,t),record_digest("00"*32,1,ids,self.rows,t))
    def test_loss_matches_explicit_R2(self):
        ids,t=sample_batch(self.rows,2,256,601,0)
        x,y,v,c,a=t;g=torch.Generator().manual_seed(9)
        z=torch.randn(2,256,V,generator=g,requires_grad=True)
        actual=masked_loss(z,y,v,c,a,"completion_action",1.)
        expected=F.cross_entropy(z[c],y[c])+F.cross_entropy(z[a],y[a])
        self.assertTrue(torch.equal(actual,expected));actual.backward()
        self.assertTrue(torch.all(z.grad[~c]==0))
        self.assertTrue(torch.equal(masked_loss(z,y,v,c,a,"record_lm",0.),F.cross_entropy(z[v],y[v])))
    def test_one_step_and_checkpoint_integrity(self):
        torch.manual_seed(12)
        m=build_model("transformer",V,target_params=250000,max_seq_len=256)
        opt=torch.optim.AdamW(m.parameters(),lr=.001)
        ids,t=sample_batch(self.rows,1,256,601,0)
        x,y,v,c,a=t
        loss=masked_loss(m(x),y,v,c,a,"completion_action",1.)
        self.assertTrue(torch.isfinite(loss));loss.backward();opt.step()
        counts=empty_counts();update_counts(counts,ids,self.rows,t,"completion_action",1.)
        digest=record_digest("00"*32,0,ids,self.rows,t)
        conf={"steps":2,"batch":1,"context":256,"seed":601,"objective":"completion_action","action_weight":1.}
        state={"config":conf,"step":1,"model":m.state_dict(),"optimizer":opt.state_dict(),
               "rng":torch.get_rng_state(),"times":[1.0],"losses":[float(loss)],"counts":counts,
               "sample_digest":digest,"sampled_indices":ids}
        with tempfile.TemporaryDirectory() as d:
            cp=Path(d)/"checkpoint.pt";atomic_checkpoint(cp,state)
            restored=load_checkpoint(cp,conf,self.rows);self.assertEqual(restored["sample_digest"],digest)
            state["sample_digest"]="11"*32;atomic_checkpoint(cp,state)
            with self.assertRaisesRegex(ValueError,"digest"):load_checkpoint(cp,conf,self.rows)
    def test_review_marker(self):
        payload=approval_payload(ROOT/"env")
        self.assertEqual(payload["source"],SOURCE)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"approval.json";p.write_text(json.dumps(dict(payload,approved=True)))
            self.assertEqual(verify_approval(p,payload),sha256(p))
            p.write_text(json.dumps(dict(payload,approved=False)))
            with self.assertRaises(ValueError):verify_approval(p,payload)
    def test_dev_declaration_does_not_open_raw_tasks(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/"task_stats.json").write_text(json.dumps({"splits":{"dev":{"sha256":"a"*64}}}))
            h=expected_dev_hashes(p)
            self.assertEqual(h["private_dev_tasks.jsonl"],"a"*64)
            self.assertFalse((p/"private_dev_tasks.jsonl").exists())
    def test_explicit_train_only(self):
        self.assertEqual(len(self.rows),6400)
        self.assertTrue(all(r["split"]=="train" for r in self.rows))
        self.assertTrue(all("dev" not in k and "final" not in k for k in self.hashes))
        with self.assertRaises(ValueError):load_train_oracle(ROOT/"env","workflow_r3")
if __name__=="__main__":torch.set_num_threads(1);unittest.main()
