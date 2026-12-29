import unittest,torch
from nnt_models import build_model,VARIANTS,ExtremaMemory

class Tests(unittest.TestCase):
 def test_model(self):
  torch.set_num_threads(1)
  for name in VARIANTS:
   torch.manual_seed(601);m=build_model(name)
   self.assertLess(abs(sum(p.numel() for p in m.parameters())-250000),2500)
   x=torch.randint(0,260,(2,24));z=m(x)
   self.assertEqual(z.shape,(2,24,260));self.assertTrue(z.isfinite().all())
   y=x.clone();y[:,12:]=(y[:,12:]+13)%260
   torch.testing.assert_close(z[:,:12],m(y)[:,:12],atol=1e-5,rtol=1e-5)
   torch.testing.assert_close(z[:,:12],m(x[:,:12]),atol=1e-5,rtol=1e-5)
   m(y);torch.testing.assert_close(z,m(x),atol=0,rtol=0)
   z.square().mean().backward()
   self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters()))
   self.assertTrue(all(p.grad.abs().sum()>0 for p in m.parameters()))
   print(name,m.config)
 def test_exact_initialization(self):
  torch.manual_seed(601);a=build_model('nnt_extrema')
  torch.manual_seed(601);c=build_model('nnt_mean_control')
  self.assertEqual(list(a.state_dict()),list(c.state_dict()))
  for k,v in a.state_dict().items():torch.testing.assert_close(v,c.state_dict()[k],rtol=0,atol=0)
 def test_no_weight_sharing(self):
  for model in ('nnt_stack','nnt_grid4'):
   m=build_model(model)
   ptrs=[p.data_ptr() for block in m.blocks for p in block.parameters()]
   self.assertEqual(len(ptrs),len(set(ptrs)))

if __name__=='__main__':unittest.main()
