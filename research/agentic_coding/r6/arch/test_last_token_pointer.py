import unittest,torch
from last_token_pointer import last_pointer_logits
from pointer_copy import build_pointer
class LastTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):torch.set_num_threads(1)
 @torch.inference_mode()
 def test_last_matches_full(self):
    for name in ('transformer','spinor'):
      for mode in ('copy','scrambled'):
        torch.manual_seed(60);m=build_pointer(name,mode=mode).eval()
        for t in (1,7,37,128):
          x=torch.randint(256,(2,t));x[:,0]=257
          a=m(x)[:,-1];b=last_pointer_logits(m,x)
          torch.testing.assert_close(a,b,rtol=2e-6,atol=2e-6)
          self.assertTrue(torch.equal(a.argmax(-1),b.argmax(-1)))
          self.assertTrue(torch.allclose(b.exp().sum(-1),torch.ones(2),rtol=1e-6,atol=1e-6))
        self.assertFalse(m.base.lm_head._forward_pre_hooks)
 @torch.inference_mode()
 def test_extreme_no_source(self):
    m=build_pointer('transformer').eval();x=torch.full((2,3),257)
    a=m(x)[:,-1];b=last_pointer_logits(m,x)
    torch.testing.assert_close(a,b,rtol=0,atol=0)
 @torch.inference_mode()
 def test_rejects_rightpad(self):
    m=build_pointer('transformer').eval()
    with self.assertRaises(ValueError):last_pointer_logits(m,torch.tensor([[257,65,256],[257,66,67]]))
if __name__=='__main__':unittest.main()
