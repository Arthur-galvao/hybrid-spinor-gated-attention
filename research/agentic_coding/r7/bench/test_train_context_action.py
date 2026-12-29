import unittest,tempfile
import torch
from train_context_action import *

class Fake(torch.nn.Module):
    def forward(self,x):
        z=torch.zeros((*x.shape,260))
        # Distinct target label at last visible byte; padding would predict R.
        z[:,:,ord("R")]=1
        for j,c in enumerate(CLASSES):
            z[:,:,ord(c)]+=(x==65+j)*4
        return z

class Tests(unittest.TestCase):
    def test_prompt_only_padding_gather(self):
        a=Record(("t","a"),1,(257,66))
        b=Record(("t","b"),2,(257,70,67))
        x,l,y=make_batch([a,b],[0,1])
        self.assertEqual(x.tolist(),[[257,66,256],[257,70,67]])
        self.assertEqual(l.tolist(),[2,3]);self.assertEqual(y.tolist(),[1,2])
        self.assertEqual(action_logits(Fake(),x,l).argmax(-1).tolist(),[1,2])
        self.assertEqual(evaluate(Fake(),[Record(("t",str(i)),i,(257,65+i)) for i in range(5)])["macro_action_accuracy"],1)
    def test_initialization_and_padding_causality(self):
        torch.manual_seed(SEED);a=model_for(256)
        torch.manual_seed(SEED);b=model_for(512)
        self.assertEqual(initialization_digest(a),initialization_digest(b))
        self.assertEqual(initialization_digest(a),PIN_INITIALIZATION)
        a.eval();x=torch.tensor([[257,65,66,67]])
        pad=torch.tensor([[257,65,66,67,256,256,256]])
        with torch.inference_mode():
            self.assertTrue(torch.allclose(action_logits(a,x,torch.tensor([4])),action_logits(a,pad,torch.tensor([4])),atol=2e-6,rtol=2e-5))
    def test_no_completion_input(self):
        r=dict(trajectory_id="t",call_id="c",repository="repo",action="W",choices=list(CLASSES),prompt="visible")
        a=dict(r,completion="W:one")
        b=dict(r,completion="W:two")
        expected={k:int(k=="W") for k in CLASSES}
        self.assertEqual(align([a],[b],expected,256),align([a],[b],expected,512))
        q=align([a],[b],expected,256)[0]
        self.assertEqual(q.tokens,(257,*b"visible"))
        self.assertFalse(hasattr(q,"completion"))
    def test_only_last_restricted_logits_supervised(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__();self.z=torch.nn.Parameter(torch.randn(2,3,V))
            def forward(self,x):return self.z
        m=Model();x=torch.tensor([[257,66,256],[257,70,67]]);l=torch.tensor([2,3])
        F.cross_entropy(action_logits(m,x,l),torch.tensor([1,2])).backward()
        allowed=torch.zeros_like(m.z,dtype=torch.bool)
        for j,k in enumerate([1,2]):allowed[j,k,[ord(c) for c in CLASSES]]=True
        self.assertTrue(bool((m.z.grad[~allowed]==0).all()))
        self.assertTrue(bool((m.z.grad[allowed].abs().sum()>0)))
    def test_review_gate(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"approval.json";source=source_hashes()
            p.write_text(json.dumps(dict(approved=True,scope="R7 aligned 256/512 prompt-only restricted next-action diagnostic only",source_hashes=source,data_hashes=PIN_DATA,original_review_sha256=PIN_MARKER,sampler=PIN_SAMPLER)))
            check_review(p,source,PIN_MARKER)
            with self.assertRaises(ValueError):check_review(p,source,"bad")
            p.write_text(json.dumps(dict(approved=False)))
            with self.assertRaises(ValueError):check_review(p,source,PIN_MARKER)
    def test_alignment_sampler(self):
        tr256,d256=aligned_records(R2/"data",256);tr512,d512=aligned_records(R2/"data",512)
        self.assertEqual([(r.key,r.label) for r in tr256],[(r.key,r.label) for r in tr512])
        self.assertEqual([(r.key,r.label) for r in d256],[(r.key,r.label) for r in d512])
        i=select_indices(tr256);self.assertTrue(np.array_equal(i,select_indices(tr512)))
        e256=expected(tr256,i,{100,200,300});e512=expected(tr512,i,{100,200,300})
        self.assertEqual(e256[300]["counts"]["by_action"],{c:480 for c in CLASSES})
        for step in (100,200,300):
            self.assertEqual(e256[step]["selection_digest"],e512[step]["selection_digest"])
            self.assertEqual(e256[step]["unique_records"],e512[step]["unique_records"])
            self.assertNotEqual(e256[step]["input_digest"],e512[step]["input_digest"])
            self.assertGreater(e512[step]["counts"]["processed_positions"],e256[step]["counts"]["processed_positions"])
        if PIN_SAMPLER:
            self.assertEqual({str(k):v for k,v in e256.items()},PIN_SAMPLER["256"])
            self.assertEqual({str(k):v for k,v in e512.items()},PIN_SAMPLER["512"])
if __name__=="__main__":
    torch.set_num_threads(1);unittest.main()
