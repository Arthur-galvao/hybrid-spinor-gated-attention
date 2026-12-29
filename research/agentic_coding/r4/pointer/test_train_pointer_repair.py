import tempfile,unittest,json,glob
from pathlib import Path
import torch
import torch.nn.functional as F
from train_pointer_repair import *
ROOT=Path(__file__).resolve().parents[1]
BASELINE=next((ROOT/"bench"/"results-s601-baseline").glob("*/report.json"))
class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows,cls.hashes=load_train_oracle(ROOT/"env",SOURCE)
    def test_source_pins_and_baseline(self):
        payload=approval_payload(ROOT/"env",BASELINE)
        self.assertEqual(payload["source"],"repair_r4_pointer_clean")
        self.assertEqual(payload["source_hashes"]["r5/arch/pointer_copy.py"],PINNED_POINTER)
        self.assertEqual(payload["source_hashes"]["r4/bench/train_repair.py"],PINNED_CLEAN_TRAINER)
        self.assertEqual(payload["train_hashes"],self.hashes)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"approval.json";p.write_text(json.dumps(dict(payload,approved=True)))
            self.assertEqual(verify_approval(p,payload),sha256(p))
            p.write_text(json.dumps(dict(payload,approved=False)))
            with self.assertRaises(ValueError):verify_approval(p,payload)
    def test_pointer_model_budget_causal(self):
        torch.manual_seed(601);m=build_model("transformer_pointer_copy",V,250000,256)
        n=sum(p.numel() for p in m.parameters() if p.requires_grad)
        self.assertLess(abs(n/250000-1),.01)
        self.assertEqual(m.config["copy_mode"],"copy")
        m.eval()
        x=torch.tensor([[257,80,61,112,49,59,78,61,82,58,97,46,112,121,10]])
        y=x.clone();y[:,-3:]=torch.tensor([[120,121,122]])
        with torch.no_grad():
            a=m(x);b=m(y)
        self.assertEqual(a.shape,(1,15,V));self.assertTrue(torch.isfinite(a).all())
        self.assertTrue(torch.allclose(a[:,:-3],b[:,:-3],atol=1e-5,rtol=1e-4))
        self.assertTrue(torch.allclose(a.exp().sum(-1),torch.ones((1,15)),atol=1e-5))
        print("pointer actual params",n)
    def test_mask_digest_same_as_clean(self):
        counts=empty_counts();digest="00"*32;allids=[]
        for step in range(600):
            ids,t=sample_batch(self.rows,4,256,601,step);allids.extend(ids)
            update_counts(counts,ids,self.rows,t,"completion_action",1.)
            digest=record_digest(digest,step,ids,self.rows,t)
        prior=json.loads(BASELINE.read_text())
        self.assertEqual(digest,EXPECTED_INPUT_DIGEST)
        self.assertEqual(counts,prior["counts"])
        self.assertEqual(len(set(allids)),prior["unique_train_records_sampled"])
    def test_full_vocab_mask_loss(self):
        ids,t=sample_batch(self.rows,2,256,601,0);x,y,v,c,a=t
        z=torch.randn(2,256,V,generator=torch.Generator().manual_seed(1)).log_softmax(-1).requires_grad_()
        l=masked_loss(z,y,v,c,a,"completion_action",1.)
        self.assertTrue(torch.equal(l,F.cross_entropy(z[c],y[c])+F.cross_entropy(z[a],y[a])))
        l.backward();self.assertTrue(torch.all(z.grad[~c]==0))
    def test_fixed_protocol_reject(self):
        args=parser().parse_args(["--source",SOURCE,"--name","transformer_pointer_copy","--seed","601","--approval","unused","--baseline-report",str(BASELINE)])
        validate(args);args.seed=602
        with self.assertRaises(ValueError):validate(args)
if __name__=="__main__":torch.set_num_threads(1);unittest.main()
