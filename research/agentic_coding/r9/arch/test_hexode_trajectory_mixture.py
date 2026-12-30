import unittest,math,torch
from hexode_trajectory_mixture import *
from hexode_local_global import build_model as native
class Tests(unittest.TestCase):
 def test_all_seeds_graph_initialization_and_phase0(self):
  for s in (913,914,915,916):
   torch.manual_seed(s);a=build_model(NAMES[0]);rng=torch.get_rng_state().clone()
   torch.manual_seed(s);b=build_model(NAMES[1])
   self.assertTrue(torch.equal(rng,torch.get_rng_state()))
   self.assertEqual(a.config,b.config);self.assertEqual(count(a),250096);self.assertEqual(a.state_dict().keys(),b.state_dict().keys())
   self.assertTrue(all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items()))
   x=torch.arange(16).reshape(1,16)
   with torch.no_grad():
    y=a(x);self.assertEqual(y.shape,(1,3,16,260));torch.testing.assert_close(y,b(x),atol=0,rtol=0)
    torch.testing.assert_close(y[:,0],a.core(x),atol=3e-5,rtol=3e-5);self.assertGreater(float((y[:,1]-y[:,0]).abs().max()),1e-4)
 def test_log_prob_mixture_jensen_permutation(self):
  torch.manual_seed(92);z=torch.randn(2,3,4,7);y=torch.randint(0,7,(2,4))
  a,b,lp,g=objective_terms(z,y);self.assertGreaterEqual(float(a-b),-1e-6)
  pm=mixture_log_probs(z);torch.testing.assert_close(pm.exp(),z.softmax(-1).mean(1),atol=1e-7,rtol=1e-6)
  torch.testing.assert_close(pm.exp().sum(-1),torch.ones(2,4))
  ap,bp,*_=objective_terms(z[:,[2,0,1]],y);torch.testing.assert_close(a,ap);torch.testing.assert_close(b,bp)
  for z1 in (z[:,:1],z[:,:1].expand(-1,3,-1,-1)):
   aa,bb,*_=objective_terms(z1,y);torch.testing.assert_close(aa,bb)
  zz=z*1000;aa,bb,lp,g=objective_terms(zz,y);self.assertTrue(torch.isfinite(aa)&torch.isfinite(bb));self.assertTrue(all(math.isfinite(v) for v in diagnostics(lp,g).values()))
 def test_gradient_identity(self):
  torch.manual_seed(14);z=torch.randn(2,3,4,7,requires_grad=True);y=torch.randint(0,7,(2,4))
  a,b,lp,g=objective_terms(z,y);dm=torch.autograd.grad(b,z,retain_graph=True)[0];dc=torch.autograd.grad(a,z)[0]
  p=lp.detach().exp();one=torch.nn.functional.one_hot(y,7)[:,None];r=g.detach().softmax(1)[...,None]
  torch.testing.assert_close(dm,r*(p-one)/8,atol=2e-8,rtol=2e-6)
  torch.testing.assert_close(dc,(p-one)/(8*3),atol=2e-8,rtol=2e-6)
 def test_causal_and_all_gradients(self):
  torch.manual_seed(913);m=build_model(NAMES[0]);x=torch.randint(0,128,(2,24));y=x.clone();y[:,11:]=(y[:,11:]+17)%128
  with torch.no_grad():
   z=m(x);torch.testing.assert_close(z[:,:,:11],m(y)[:,:,:11],atol=3e-5,rtol=3e-5);torch.testing.assert_close(z[:,:,:11],m(x[:,:11]),atol=3e-5,rtol=3e-5)
   torch.testing.assert_close(z[:1],m(x[:1]),atol=3e-5,rtol=3e-5)
  for i in range(2):
   m.zero_grad();loss=objective_terms(m(x),torch.roll(x,-1,1))[i];loss.backward()
   self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max()>0 for p in m.parameters()))
if __name__=='__main__':torch.set_num_threads(1);unittest.main()
