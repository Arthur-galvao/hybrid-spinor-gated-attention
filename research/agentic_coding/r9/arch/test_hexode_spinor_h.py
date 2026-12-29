import unittest,torch,math
from hexode_spinor_h import build_model,VARIANTS,core,count,latent_diagnostics

class Tests(unittest.TestCase):
 def test_init_and_state_map_identical(self):
  torch.manual_seed(912);a=build_model(VARIANTS[0]);rng=torch.random.get_rng_state().clone();torch.manual_seed(912);b=build_model(VARIANTS[1]);self.assertTrue(torch.equal(rng,torch.random.get_rng_state()));self.assertEqual(count(a),count(b));self.assertEqual(a.state_dict().keys(),b.state_dict().keys());self.assertTrue(all(torch.equal(x,b.state_dict()[k]) for k,x in a.state_dict().items()));torch.manual_seed(912);c=core('hexode_local_global_separate');self.assertTrue(all(torch.equal(x,c.state_dict()[k]) for k,x in a.state_dict().items()));self.assertEqual(a.routing,b.routing);self.assertEqual(a.routing,'separate')
  aa,ab,u=[torch.randn(2,16,64) for _ in range(3)];p,q=a.step(aa,ab,u);r,s=b.step(aa,ab,u);torch.testing.assert_close(p,r,atol=0,rtol=0);torch.testing.assert_close(q,s,atol=0,rtol=0)
 def test_calls_and_distinct_seed(self):
  values=[]
  for n in VARIANTS:
   torch.manual_seed(912);m=build_model(n);x=torch.randint(0,126,(2,32));counts=[0]*7;shapes=[];hooks=[]
   for i,layer in enumerate([*m.representation.transforms,*m.layers]):
    def hook(_,args,out,i=i):counts[i]+=1;shapes.append((i,args[0].shape[0]))
    hooks.append(layer.register_forward_hook(hook))
   with torch.no_grad():out=m(x)
   for h in hooks:h.remove()
   b=m.config['branches'];c=m.config['spinor_cycles_per_branch'];self.assertEqual(counts,[c]*3+[2]*4);self.assertTrue(all(batch==2*(b if i<3 else 1) for i,batch in shapes));self.assertEqual(sum(counts[:3])*b,9);values.append(out)
  self.assertGreater(float((values[0]-values[1]).abs().max()),1e-4)
 def test_parallel_diversity_and_mean(self):
  torch.manual_seed(912);m=build_model(VARIANTS[1]);x=torch.randint(0,126,(2,32));d=latent_diagnostics(m,x);self.assertTrue(all(math.isfinite(v) for v in d.values()));self.assertGreater(d['mean_normalized_spread'],1e-4);self.assertGreater(d['mean_fusion_deviation'],1e-5);self.assertTrue(1<=d['mean_effective_lanes']<=3.000001);self.assertEqual(d['positions'],64)
  with torch.no_grad():z=m(x);m.representation.fusion='mean';u=m(x);self.assertGreater(float((z-u).abs().max()),1e-5)
 def test_causal_live_long_lag(self):
  for n in VARIANTS:
   torch.manual_seed(912);m=build_model(n,max_seq_len=160);g=torch.Generator().manual_seed(321);x=torch.randint(0,126,(1,160),generator=g).repeat(4,1)
   for i,lag in enumerate([32,64,128],1):x[i,-1-lag]=(x[i,-1-lag]+61)%126
   with torch.no_grad():
    z=m(x);self.assertTrue(torch.isfinite(z).all());self.assertTrue(((z[1:,-1]-z[:1,-1]).abs().amax(-1)>1e-4).all());y=x.clone();y[:,49:]=(y[:,49:]+7)%126;torch.testing.assert_close(z[:,:49],m(y)[:,:49],atol=5e-5,rtol=3e-5);torch.testing.assert_close(z[:,:49],m(x[:,:49]),atol=5e-5,rtol=3e-5);torch.testing.assert_close(z[0],m(x[:1])[0],atol=5e-5,rtol=3e-5)
   m(x[:2,:32]).square().mean().backward();self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max()>0 for p in m.parameters()),n)
if __name__=='__main__':
 torch.set_num_threads(1);unittest.main()
