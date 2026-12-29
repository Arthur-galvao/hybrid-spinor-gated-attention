import tempfile,unittest,json
from pathlib import Path
import torch
from train_pointer_real_long import *

class Tests(unittest.TestCase):
    def test_gate(self):
        source=source_hashes()
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/"marker.json"
            p.write_text(json.dumps(dict(approved=True,scope="R5 real 1200 matched teacher-forced transfer only",source_hashes=source,data_hashes=PIN_DATA,original_review_sha256=PIN_MARKER,short_transfer_review_sha256=PIN_SHORT_REVIEW)))
            check_review(p,source,PIN_MARKER,PIN_SHORT_REVIEW)
            with self.assertRaises(ValueError):check_review(p,source,PIN_MARKER,"bad")
            p.write_text(json.dumps(dict(approved=False)))
            with self.assertRaises(ValueError):check_review(p,source,PIN_MARKER,PIN_SHORT_REVIEW)
    def test_models(self):
        torch.manual_seed(301);a=model_for("transformer_pointer_copy")
        torch.manual_seed(301);b=model_for("transformer_pointer_scrambled")
        self.assertTrue(all(torch.equal(x,b.state_dict()[k]) for k,x in a.state_dict().items()))
        self.assertEqual(sum(p.numel() for p in model_for("transformer").parameters() if p.requires_grad),249681)
    def test_exact_sampling(self):
        train,dev,h=load_records(R2/"data","real",256)
        self.assertEqual(len(train),3348);self.assertEqual(len(dev),837)
        self.assertTrue(all(PIN_DATA[k]==v for k,v in h.items()))
        code=np.load(R1/"data"/"code_train.npy",mmap_mode="r",allow_pickle=False)
        counts={k:0 for k in LONG_COUNTS};digest="00"*32;unique=set()
        for step in range(1200):
            if step%4==3:
                vals=agent_batch(train,4,256,301,step)
                _,_,v,c,a=vals
                counts["agent_valid"]+=int(v.sum());counts["agent_completion"]+=int(c.sum());counts["agent_actions"]+=int(a.sum())
                unique.update(np.random.default_rng(np.random.SeedSequence([301,step,7723])).integers(0,len(train),size=4).tolist())
                digest=digest_batch(digest,step,"real",*vals)
            else:
                vals=batch(code,4,256,301,step,0)
                counts["code_supervised"]+=1024
                digest=digest_batch(digest,step,"code",*vals)
            counts["total_positions"]+=1024
            if (step+1)%300==0:self.assertEqual(digest,PIN_DIGESTS[step+1])
        self.assertEqual(counts,LONG_COUNTS);self.assertEqual(len(unique),1014)
        expected=expected_stream(train,code,{0,17,300,600,900,1200})
        self.assertEqual(expected[1200],(LONG_COUNTS,PIN_DIGESTS[1200],1014))
        self.assertEqual(expected[17][0]["total_positions"],17*1024)
        verify_expected(expected[17][0],expected[17][1],expected[17])
        with self.assertRaises(ValueError):verify_expected(expected[17][0],"00"*32,expected[17])
if __name__=="__main__":
    torch.set_num_threads(1);unittest.main()
