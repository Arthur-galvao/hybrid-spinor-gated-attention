import tempfile,unittest,json
from pathlib import Path
import torch
import torch.nn.functional as F
from train_scrambled_pointer_repair import *
ROOT=Path(__file__).resolve().parents[1]
BASELINE=next((ROOT/"bench"/"results-s601-baseline").glob("*/report.json"))
COPY=next((ROOT/"pointer"/"results-s601-pointer").glob("*/report.json"))
class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows,cls.hashes=load_train_oracle(ROOT/"env",SOURCE)
    def test_pinned_sources_and_both_priors(self):
        payload=approval_payload(ROOT/"env",BASELINE,COPY)
        self.assertEqual(payload["source"],"repair_r4_pointer_scrambled_clean")
        self.assertEqual(payload["source_hashes"]["r5/arch/pointer_copy.py"],PINNED_POINTER)
        self.assertEqual(payload["source_hashes"]["r4/pointer/train_pointer_repair.py"],PINNED_COPY_TRAINER)
        self.assertEqual(payload["train_hashes"],self.hashes)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"approval.json";p.write_text(json.dumps(dict(payload,approved=True)))
            self.assertEqual(verify_approval(p,payload),sha256(p))
            p.write_text(json.dumps(dict(payload,approved=False)))
            with self.assertRaises(ValueError):verify_approval(p,payload)
    def test_bitwise_initialization_and_copy_mapping_only(self):
        torch.manual_seed(601);a=build_pointer("transformer",target=250000,context=256,rank=8,mode="copy")
        torch.manual_seed(601);b=build_model("transformer_pointer_scrambled",V,250000,256)
        sa,sb=a.state_dict(),b.state_dict()
        self.assertEqual(sa.keys(),sb.keys())
        self.assertTrue(all(torch.equal(sa[k],sb[k]) for k in sa))
        self.assertEqual(sum(p.numel() for p in a.parameters()),249122)
        self.assertEqual(sum(p.numel() for p in b.parameters()),249122)
        self.assertEqual(a.pointer.mode,"copy");self.assertEqual(b.pointer.mode,"scrambled")
        a.eval();b.eval();x=torch.tensor([[257,80,61,112,49,59,78,61,82,58,97,46,112,121,10]])
        y=x.clone();y[:,-3:]=torch.tensor([[120,121,122]])
        with torch.no_grad():z=b(x);zz=b(y);copy=a(x)
        self.assertTrue(torch.isfinite(z).all());self.assertTrue(torch.allclose(z.exp().sum(-1),torch.ones((1,15)),atol=1e-5))
        self.assertTrue(torch.allclose(z[:,:-3],zz[:,:-3],atol=1e-5,rtol=1e-4))
        self.assertFalse(torch.equal(z,copy))
    def test_full_dry_sampler_exact_pair(self):
        counts=empty_counts();digest="00"*32;allids=[]
        for step in range(600):
            ids,t=sample_batch(self.rows,4,256,601,step);allids.extend(ids)
            update_counts(counts,ids,self.rows,t,"completion_action",1.)
            digest=record_digest(digest,step,ids,self.rows,t)
        for p in (BASELINE,COPY):
            ref=json.loads(p.read_text())
            self.assertEqual(counts,ref["counts"]);self.assertEqual(digest,ref["sample_digest"])
            self.assertEqual(len(set(allids)),ref["unique_train_records_sampled"])
        self.assertEqual(digest,EXPECTED_INPUT_DIGEST)
    def test_full_vocab_loss(self):
        ids,t=sample_batch(self.rows,2,256,601,0);x,y,v,c,a=t
        z=torch.randn(2,256,V,generator=torch.Generator().manual_seed(1)).log_softmax(-1).requires_grad_()
        loss=masked_loss(z,y,v,c,a,"completion_action",1.)
        self.assertTrue(torch.equal(loss,F.cross_entropy(z[c],y[c])+F.cross_entropy(z[a],y[a])))
        loss.backward();self.assertTrue(torch.all(z.grad[~c]==0))
    def test_fixed_protocol(self):
        args=parser().parse_args(["--source",SOURCE,"--name","transformer_pointer_scrambled","--seed","601","--approval","unused","--baseline-report",str(BASELINE),"--copy-report",str(COPY)])
        validate(args);args.seed=602
        with self.assertRaises(ValueError):validate(args)
if __name__=="__main__":torch.set_num_threads(1);unittest.main()
