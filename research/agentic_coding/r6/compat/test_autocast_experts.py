import unittest,copy,torch
from autocast_experts import *
from models import build_model
class AutocastTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):torch.set_num_threads(1)
 def test_fp32_bitwise_experts(self):
  torch.manual_seed(33);a=Experts(80,4,61);b=copy.deepcopy(a);ptrs={n:p.data_ptr() for n,p in b.named_parameters()};enable_safe_scatter(b)
  self.assertEqual(ptrs,{n:p.data_ptr() for n,p in b.named_parameters()})
  x=torch.randn(2,19,80,requires_grad=True);y=x.detach().clone().requires_grad_(True)
  u,v=a(x),b(y);self.assertTrue(torch.equal(u,v))
  z=torch.randn_like(u);(u*z).sum().backward();(v*z).sum().backward();self.assertTrue(torch.equal(x.grad,y.grad))
  for (_,p),(_,q) in zip(a.named_parameters(),b.named_parameters()):self.assertTrue(torch.equal(p.grad,q.grad))
 def test_reproduce_cpu_bf16_and_fix(self):
  a=Experts(80,4,61);b=copy.deepcopy(a);enable_safe_scatter(b);x=torch.randn(2,19,80,requires_grad=True)
  with torch.autocast('cpu',dtype=torch.bfloat16):
   with self.assertRaises(RuntimeError):a(x)
   out=b(x);self.assertTrue(torch.isfinite(out).all())
  out.float().square().mean().backward();self.assertTrue(torch.isfinite(x.grad).all())
  for p in b.parameters():self.assertTrue(torch.isfinite(p.grad).all())
 def test_full_model_autocast(self):
  for name in ('transformer','spinor','spinor_gated'):
   torch.manual_seed(8);m=build_model(name,260,250000,max_seq_len=64);self.assertGreater(enable_amp_reference(m)[0],0)
   x=torch.randint(260,(2,37));target=torch.randint(260,(2,37))
   with torch.autocast('cpu',dtype=torch.bfloat16):
    z=m(x);loss=F.cross_entropy(z.flatten(0,1),target.flatten())
   self.assertTrue(torch.isfinite(loss));loss.backward()
   self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters()))
 def test_fp32_gated_full_bitwise(self):
  torch.manual_seed(94);a=build_model('spinor_gated',260,250000,max_seq_len=64);b=copy.deepcopy(a);n,m=enable_amp_reference(b);self.assertGreater(n,0);self.assertGreater(m,0)
  x=torch.randint(260,(2,37));y=a(x);z=b(x);self.assertTrue(torch.equal(y,z))
  v=torch.randn_like(y);(v*y).mean().backward();(v*z).mean().backward()
  for (n,p),(k,q) in zip(a.named_parameters(),b.named_parameters()):
   self.assertEqual(n,k);self.assertEqual(p.grad is None,q.grad is None)
   if p.grad is not None:self.assertTrue(torch.equal(p.grad,q.grad))
if __name__=='__main__':unittest.main()
