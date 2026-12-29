import unittest,torch,copy
from pointer_copy import CausalCopy,build_pointer,count_parameters
class CopyTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):torch.set_num_threads(1)
 def test_known_repeat_scatter(self):
  m=CausalCopy(4,rank=2)
  with torch.no_grad():
   m.q.weight.zero_();m.k.weight.zero_();m.gate.weight.zero_();m.gate.bias.fill_(0)
  x=torch.tensor([[257,65,66,65,256]])
  h=torch.zeros((1,5,4));z=torch.zeros((1,5,260))
  p=m(h,x,z).exp()
  self.assertTrue(torch.allclose(p.sum(-1),torch.ones((1,5))))
  self.assertAlmostEqual(float(p[0,0,65]),1/260,places=6)
  self.assertAlmostEqual(float(p[0,3,65]),.5/260+.5*(2/3),places=6)
  self.assertAlmostEqual(float(p[0,3,66]),.5/260+.5*(1/3),places=6)
  self.assertAlmostEqual(float(p[0,4,256]),.5/260,places=6)
 def test_paired_exact_parameter_counts(self):
  for name in ('transformer','spinor'):
   for t in (250000,500000,1000000):
    torch.manual_seed(11);a=build_pointer(name,t,mode='copy')
    torch.manual_seed(11);b=build_pointer(name,t,mode='scrambled')
    self.assertEqual(count_parameters(a),count_parameters(b))
    self.assertLess(abs(count_parameters(a)-t)/t,.006)
    self.assertTrue(all(torch.equal(a.state_dict()[k],b.state_dict()[k]) for k in a.state_dict()))
 def test_causal_logits_and_gradients(self):
  for mode in ('copy','scrambled'):
   torch.manual_seed(12);m=build_pointer('transformer',mode=mode)
   x=torch.randint(0,260,(2,31)); x[:,0]=257;v=x.clone();v[:,15:]=torch.randint(0,260,(2,16))
   a=m(x);b=m(v);c=m(x[:,:15])
   torch.testing.assert_close(a[:,:15],b[:,:15],rtol=1e-5,atol=5e-6)
   torch.testing.assert_close(a[:,:15],c,rtol=1e-5,atol=5e-6)
   loss=torch.nn.functional.cross_entropy(a.flatten(0,1),torch.randint(260,(62,)))
   loss.backward()
   for p in m.pointer.parameters():self.assertTrue(bool(torch.isfinite(p.grad).all()) and bool(p.grad.abs().sum()>0))
 def test_no_copy_sources_finite(self):
  m=CausalCopy(8);h=torch.randn(2,3,8,requires_grad=True);x=torch.full((2,3),257);z=torch.randn(2,3,260,requires_grad=True)
  v=m(h,x,z);torch.testing.assert_close(v,z.log_softmax(-1),rtol=1e-5,atol=1e-6)
  v.mean().backward();self.assertTrue(torch.isfinite(h.grad).all());self.assertTrue(torch.isfinite(z.grad).all())
 def test_extreme_stable_lm_fallback(self):
  m=CausalCopy(8);h=torch.zeros((1,2,8),requires_grad=True);x=torch.tensor([[257,65]])
  with torch.no_grad():m.gate.weight.zero_();m.gate.bias.fill_(150.)
  z=torch.zeros((1,2,260),requires_grad=True)
  with torch.no_grad():z[...,10]=-150.
  v=m(h,x,z)
  torch.testing.assert_close(v[:,0],z[:,0].log_softmax(-1),rtol=0,atol=0)
  self.assertTrue(torch.isfinite(v).all());torch.testing.assert_close(v.exp().sum(-1),torch.ones((1,2)),rtol=1e-6,atol=1e-6)
  v[...,10].sum().backward();self.assertTrue(torch.isfinite(h.grad).all() and torch.isfinite(z.grad).all())
if __name__=='__main__':unittest.main()
