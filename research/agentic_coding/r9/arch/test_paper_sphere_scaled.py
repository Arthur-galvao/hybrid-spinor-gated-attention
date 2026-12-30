"""R21 shape/parity/causality validation; tests use synthetic tensors only."""
import unittest,torch
import paper_sphere_loop as old
from paper_sphere_scaled import *
class Tests(unittest.TestCase):
 def test_analytical_shapes(self):
  self.assertEqual(DEFAULT.params,997568);self.assertEqual(LEGACY.params,251008)
  with torch.device('meta'):
   for n in NAMES:
    m=PaperLoopLM(n);self.assertEqual(sum(p.numel() for p in m.parameters()),DEFAULT.params)
 def test_legacy_exact(self):
  x=torch.arange(8).view(1,8)
  for n in NAMES:
   a=old.build_model(n,913);b=build_model(n,913,LEGACY)
   self.assertEqual(a.config,b.config)
   for k,v in a.state_dict().items():torch.testing.assert_close(v,b.state_dict()[k],rtol=0,atol=0)
   for d in (1,3,4):torch.testing.assert_close(a(x,d),b(x,d),rtol=0,atol=0)
 def test_scaled_common_init_causality(self):
  before=torch.get_rng_state().clone();models=[build_model(n,913) for n in NAMES]
  self.assertTrue(torch.equal(before,torch.get_rng_state()))
  a,b,c,d=models
  for k,v in b.state_dict().items():
   torch.testing.assert_close(v,c.state_dict()[k],rtol=0,atol=0);torch.testing.assert_close(v,d.state_dict()[k],rtol=0,atol=0)
   if k in a.state_dict() and v.shape==a.state_dict()[k].shape:torch.testing.assert_close(v,a.state_dict()[k],rtol=0,atol=0)
  x=torch.arange(12).view(1,12)
  for m in models:
   for r in (1,3,4):
    z=m(x,r);self.assertEqual(z.shape,(1,12,256));self.assertTrue(torch.isfinite(z).all())
    for off in (1,4,5,9):
     x2=x.clone();x2[:,off:]=199;torch.testing.assert_close(z[:,:off],m(x2,r)[:,:off],rtol=4e-5,atol=3e-5)
  torch.testing.assert_close(b(x,3),c(x,3),rtol=0,atol=0)
if __name__=='__main__':torch.set_num_threads(1);unittest.main()
