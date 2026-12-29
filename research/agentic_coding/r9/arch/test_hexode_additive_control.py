import unittest,torch,hashlib
from hexode_additive_control import VARIANT,build_model,build_core,NormalizedAdditiveLayer,normalized_additive,base,F

class Tests(unittest.TestCase):
 def test_exact_pair_all_seeds(self):
  for seed in [913,914,915,916]:
   torch.manual_seed(seed);a=build_core('hexode_local_global_overwrite');rng=torch.random.get_rng_state().clone();torch.manual_seed(seed);b=build_model(VARIANT)
   self.assertTrue(torch.equal(rng,torch.random.get_rng_state()));self.assertEqual(sum(p.numel() for p in a.parameters()),250096);self.assertEqual(sum(p.numel() for p in b.parameters()),250096);self.assertEqual(a.state_dict().keys(),b.state_dict().keys());self.assertTrue(all(torch.equal(x,b.state_dict()[k]) for k,x in a.state_dict().items()));self.assertEqual(a.routing,b.routing);self.assertEqual(b.routing,'overwrite');self.assertTrue(all(type(t) is base.b.CausalSpinorS2Layer for t in a.representation.transforms));self.assertTrue(all(type(t) is NormalizedAdditiveLayer for t in b.representation.transforms))
 def test_field_oracle_and_edges(self):
  torch.manual_seed(913);a=build_core('hexode_local_global_overwrite');torch.manual_seed(913);b=build_model(VARIANT);x=torch.randn(2,32,64)
  for na,nb in zip(a.representation.transforms,b.representation.transforms):
   s,H,alpha=nb.fields(x);c1=torch.cross(s,H,dim=-1);c2=torch.cross(s,c1,dim=-1);omega=H+alpha*c1
   native=F.normalize(s-.5*torch.cross(s,omega,dim=-1)-.25*alpha*c2,dim=-1,eps=1e-6);torch.testing.assert_close(na(x),na.out_proj(native.reshape(2,32,-1)),atol=0,rtol=0)
   additive=normalized_additive(s,H,alpha);torch.testing.assert_close(nb(x),nb.out_proj(additive.reshape(2,32,-1)),atol=0,rtol=0);self.assertGreater(float((na(x)-nb(x)).abs().max()),1e-4)
  s=torch.tensor([[1.,0.,0.],[1.,0.,0.],[0.,0.,0.]]);h=torch.tensor([[1.,0.,0.],[-3.,0.,0.],[0.,0.,0.]]);alpha=torch.full((3,1),.15);z=normalized_additive(s,h,alpha);self.assertTrue(torch.isfinite(z).all());torch.testing.assert_close(z[0],s[0]);torch.testing.assert_close(z[1],-s[1]);torch.testing.assert_close(z[2],s[2]);self.assertLessEqual(float(z.norm(dim=-1).max()),1.000001)
 def test_downstream_exact_and_calls(self):
  torch.manual_seed(913);a=build_core('hexode_local_global_overwrite');torch.manual_seed(913);b=build_model(VARIANT);u=torch.randn(2,24,64);x,z=a.step(u,u,u);y,w=b.step(u,u,u);torch.testing.assert_close(x,y,atol=0,rtol=0);torch.testing.assert_close(z,w,atol=0,rtol=0)
  for m in (a,b):
   calls=[0]*7;hooks=[]
   for i,layer in enumerate([*m.representation.transforms,*m.layers]):
    def hook(_,args,out,i=i):calls[i]+=1
    hooks.append(layer.register_forward_hook(hook))
   m(torch.randint(0,126,(2,32)))
   for h in hooks:h.remove()
   self.assertEqual(calls,[1,1,1,2,2,2,2])
 def test_causal_live_gradient(self):
  torch.manual_seed(913);m=build_model(VARIANT,max_seq_len=160);g=torch.Generator().manual_seed(321);x=torch.randint(0,126,(1,160),generator=g).repeat(4,1)
  for i,lag in enumerate([32,64,128],1):x[i,-1-lag]=(x[i,-1-lag]+61)%126
  with torch.no_grad():
   z=m(x);self.assertTrue(torch.isfinite(z).all());self.assertTrue(((z[1:,-1]-z[:1,-1]).abs().amax(-1)>1e-4).all());y=x.clone();y[:,49:]=(y[:,49:]+7)%126;torch.testing.assert_close(z[:,:49],m(y)[:,:49],atol=5e-5,rtol=3e-5);torch.testing.assert_close(z[:,:49],m(x[:,:49]),atol=5e-5,rtol=3e-5);torch.testing.assert_close(z[0],m(x[:1])[0],atol=5e-5,rtol=3e-5)
  xx=x[:2,:32];m(xx).square().mean().backward();self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max()>0 for p in m.parameters()))
if __name__=='__main__':torch.set_num_threads(1);unittest.main()
