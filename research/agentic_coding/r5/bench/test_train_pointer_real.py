import tempfile,unittest,json
from pathlib import Path
from types import SimpleNamespace
import torch
from train_pointer_real import *

class Fake(torch.nn.Module):
    def forward(self,x):
        z=torch.zeros((*x.shape,260));z[:,:,ord("R")]=5;return z

class Tests(unittest.TestCase):
    def test_masks_and_metrics(self):
        rows=[dict(prompt="p:hello",completion="R:bash:cat x\n",action="R",choices=list("RWTSO")),
              dict(prompt="test",completion="T:pytest\n",action="T",choices=list("RWTSO"))]
        _,y,_,completion,_=batch_rows(rows,32)
        mask,n=argument_mask(rows,y,completion)
        self.assertEqual(n,1);self.assertEqual(y[mask].tolist(),list(b"cat x"))
        a=eval_real(Fake(),rows,SimpleNamespace(batch=2,context=32))
        self.assertEqual(a["argument_records"],1);self.assertEqual(a["argument_tokens"],5)
        self.assertEqual(a["minority_n"],1);self.assertEqual(a["minority_choice_correct"],0)
        self.assertEqual(a["choice_accuracy"],.5);self.assertEqual(a["macro_choice_accuracy"],.5)
    def test_gate(self):
        source=source_hashes()
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/"marker.json"
            p.write_text(json.dumps(dict(approved=True,scope="R5 real copy/scrambled matched teacher-forced transfer only",source_hashes=source,data_hashes=PIN_DATA,original_review_sha256=PIN_MARKER)))
            check_review(p,source,PIN_MARKER)
            with self.assertRaises(ValueError):check_review(p,source,"bad")
            p.write_text(json.dumps(dict(approved=False)))
            with self.assertRaises(ValueError):check_review(p,source,PIN_MARKER)
    def test_models(self):
        torch.manual_seed(301);a=model_for(NAMES[0])
        torch.manual_seed(301);b=model_for(NAMES[1])
        self.assertEqual(a.state_dict().keys(),b.state_dict().keys())
        self.assertTrue(all(torch.equal(x,b.state_dict()[k]) for k,x in a.state_dict().items()))
        x=torch.tensor([[257,65,66,67,258]])
        for m in (a,b):
            z=m(x)
            self.assertTrue(torch.isfinite(z).all())
            z.sum().backward()
            self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters()))
    def test_pinned_sampling(self):
        # Original trainer marker, exact real data pins, and unchanged sampler.
        train,dev,h=load_records(R2/"data","real",256)
        self.assertEqual(len(train),3348);self.assertEqual(len(dev),837)
        self.assertTrue(all(PIN_DATA[k]==v for k,v in h.items()))
        counts=BASELINE_COUNTS.copy()
        for k in ("agent_valid","agent_completion","agent_actions"):counts[k]=0
        for step in range(3,300,4):
            _,_,v,c,a=agent_batch(train,4,256,301,step)
            counts["agent_valid"]+=int(v.sum());counts["agent_completion"]+=int(c.sum());counts["agent_actions"]+=int(a.sum())
        self.assertEqual(counts,BASELINE_COUNTS)
if __name__=="__main__":
    torch.set_num_threads(1);unittest.main()
