import unittest,torch,math
from paper_sphere_loop import *
class Tests(unittest.TestCase):
 def test_params_init_all_seeds(self):
  for seed in (913,914,915,916):
   torch.manual_seed(seed);rng=torch.get_rng_state().clone();models=[build_model(n,seed) for n in NAMES]
   self.assertTrue(torch.equal(rng,torch.get_rng_state()))
   self.assertTrue(all(sum(p.numel() for p in m.parameters())==251008 for m in models))
   a,b,c,d=[m.state_dict() for m in models]
   self.assertTrue(b.keys()==c.keys()==d.keys());self.assertTrue(all(torch.equal(v,c[k]) and torch.equal(v,d[k]) for k,v in b.items()))
   self.assertTrue(all(torch.equal(v,b[k]) for k,v in a.items() if k in b and v.shape==b[k].shape))
 def test_mobius_fp64_invariants(self):
  g=torch.Generator().manual_seed(173);s=unit(torch.randn(100,D,dtype=torch.float64,generator=g));f=torch.randn(100,D,dtype=torch.float64,generator=g)
  p=field_to_p(f);q=mobius_raw(s,p)
  self.assertLessEqual(float(p.norm(dim=-1).max()),.4+1e-12)
  torch.testing.assert_close(q.norm(dim=-1),torch.ones(100,dtype=q.dtype),atol=1e-12,rtol=1e-12)
  torch.testing.assert_close(mobius_raw(q,-p),s,atol=1e-12,rtol=1e-12)
  self.assertGreaterEqual(float((1+2*(s*p).sum(-1)+p.square().sum(-1)).min()),.36-1e-12)
  z=torch.zeros(1,D,dtype=torch.float64,requires_grad=True)
  torch.testing.assert_close(field_to_p(z),z);field_to_p(z).sum().backward();torch.testing.assert_close(z.grad,torch.full_like(z,.5))
  torch.testing.assert_close(sphere_update(s,torch.zeros_like(s)),s,atol=1e-12,rtol=1e-12)
 def test_adversarial_numeric_rows(self):
  x=torch.zeros(5,D);x[1,0]=float('nan');x[2,1]=float('inf');x[3,:]=torch.finfo(torch.float32).max/2;x[4,0]=1e-30
  q=unit(x);self.assertTrue(torch.isnan(q[1]).all() and torch.isnan(q[2]).all())
  torch.testing.assert_close(q[[0,4],0],torch.ones(2));self.assertTrue(torch.isfinite(q[3]).all())
  self.assertAlmostEqual(float(q[3].norm()),1.,places=6)
  p=field_to_p(x);self.assertTrue(torch.isnan(p[1]).all() and torch.isnan(p[2]).all())
  self.assertTrue(torch.isfinite(p[3]).all());self.assertAlmostEqual(float(p[3].norm()),.4,places=6)
  self.assertTrue(torch.equal(p[0],torch.zeros(D)))
  for mag in (1e20,1e38):
   h=torch.full((1,D),mag,requires_grad=True);z=field_to_p(h);self.assertAlmostEqual(float(z.detach().norm()),.4,places=6)
   z.sum().backward();self.assertTrue(torch.isfinite(h.grad).all())
   h=torch.full((1,D),mag,requires_grad=True);z=unit(h);z.sum().backward();self.assertTrue(torch.isfinite(h.grad).all())
  for mag in (0.,1e-45,1e-40,1e-30,1e-15):
   h=torch.full((1,D),mag,requires_grad=True);z=field_to_p(h);z.sum().backward();torch.testing.assert_close(h.grad,torch.full_like(h,.5),atol=1e-6,rtol=1e-6)
   h=torch.full((1,D),mag,requires_grad=True);z=unit(h);z.sum().backward();self.assertTrue(torch.isfinite(h.grad).all())
 def test_causality_all_offsets_boundary_and_prefix(self):
  x=torch.arange(16)[None] %128
  for name in NAMES:
   m=build_model(name,913)
   with torch.no_grad():
    z=m(x,3)
    for j in range(16):
     y=x.clone();y[:,j]=(y[:,j]+51)%128
     # input x_j may influence prediction y_{j-1}? y_{j-1}=x_j, forbidden. Only y_t for t>=j.
     torch.testing.assert_close(z[:,:j],m(y,3)[:,:j],atol=2e-5,rtol=3e-5)
    # x0 ignored by target alignment; no future influence.
    y=x.clone();y[:,0]=99;torch.testing.assert_close(z,m(y,3),atol=0,rtol=0)
    for cut in (1,2,3,4,5,8,13):
     torch.testing.assert_close(z[:,:cut],m(x[:,:cut],3),atol=3e-5,rtol=4e-5)
 def test_depths_and_gradients(self):
  x=torch.arange(64).reshape(2,32)%128;y=torch.roll(x,-1,1)
  for n in NAMES:
   m=build_model(n,913)
   with torch.no_grad():
    out,diag=m.forward_depths(x,[1,2,3,6,8,12],True)
    for r,z in out.items():
     torch.testing.assert_close(z,m(x,r),atol=2e-5,rtol=3e-5)
     self.assertTrue(torch.isfinite(z).all());self.assertTrue(all(math.isfinite(v) for v in diag[r].values() if v is not None))
     if m.sphere:self.assertLess(diag[r]['unit_norm_max_error'],2e-6)
   F.cross_entropy(m(x,3).flatten(0,1),y.flatten()).backward()
   self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max()>0 for p in m.parameters()))
if __name__=='__main__':torch.set_num_threads(1);unittest.main()
