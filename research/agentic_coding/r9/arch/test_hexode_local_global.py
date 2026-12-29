import unittest,torch
from hexode_local_global import VARIANTS,build_model,build_ratio,count,bounded,PASSES

class Tests(unittest.TestCase):
 def test_equal_initialization(self):
  torch.manual_seed(912);a=build_model(VARIANTS[0]);rng=torch.random.get_rng_state().clone();torch.manual_seed(912);b=build_model(VARIANTS[1]);self.assertTrue(torch.equal(rng,torch.random.get_rng_state()));self.assertEqual(count(a),count(b));self.assertLessEqual(abs(count(a)-250000),2500);self.assertTrue(all(torch.equal(x,b.state_dict()[k]) for k,x in a.state_dict().items()));self.assertEqual(a.config['local_stage'],b.config['local_stage']);self.assertEqual(a.config['global_stage'],b.config['global_stage'])
  torch.manual_seed(912);c=build_ratio('lfm3_mini_spinor_3to1');self.assertEqual(a.state_dict().keys(),c.state_dict().keys());self.assertTrue(all(torch.equal(x,c.state_dict()[k]) for k,x in a.state_dict().items()))
 def test_state_routing_oracle(self):
  torch.manual_seed(912);a=build_model(VARIANTS[0]);torch.manual_seed(912);b=build_model(VARIANTS[1]);x=torch.randint(0,126,(2,32));aa,ab,u=a.initial_states(x);ba,bb,v=b.initial_states(x);torch.testing.assert_close(u,v);aa,ab=a.step(aa,ab,u);ba,bb=b.step(ba,bb,v);torch.testing.assert_close(aa,ba);torch.testing.assert_close(ab,bb);self.assertGreater(float((aa-ab).abs().max()),1e-4)
  a2,b2=a.step(aa,ab,u);c2,d2=b.step(ba,bb,v);self.assertGreater(float((a2-c2).abs().max()),1e-4);self.assertGreater(float((b2-d2).abs().max()),1e-4)
  a3,b3=a.step(aa,ab+.1,u);torch.testing.assert_close(a2,a3,atol=0,rtol=0);self.assertGreater(float((b2-b3).abs().max()),1e-5)
  c3,d3=b.step(ba,bb+.1,v);self.assertGreater(float((c2-c3).abs().max()),1e-5)
  for t in (u,aa,ab,ba,bb,a2,b2,c2,d2):self.assertLessEqual(float(t.square().mean(-1).sqrt().max()),1.000001)
 def test_bounded_math(self):
  for z in (torch.zeros(2,3,64),torch.randn(2,3,64)*100):
   self.assertLessEqual(float(bounded(z).square().mean(-1).sqrt().max()),1.000001);self.assertTrue(torch.isfinite(bounded(z)).all())
 def test_compute_causal_live(self):
  for n in VARIANTS:
   torch.manual_seed(912);m=build_model(n,max_seq_len=160);counts=[0]*7;hooks=[]
   for i,layer in enumerate([*m.representation.transforms,*m.layers]):
    def hook(_,args,out,i=i):counts[i]+=1
    hooks.append(layer.register_forward_hook(hook))
   g=torch.Generator().manual_seed(321);x=torch.randint(0,126,(1,160),generator=g).repeat(4,1)
   for i,lag in enumerate([32,64,128],1):x[i,-1-lag]=(x[i,-1-lag]+61)%126
   with torch.no_grad():z=m(x)
   for h in hooks:h.remove()
   self.assertEqual(counts,[1,1,1]+[PASSES]*4);self.assertTrue(torch.isfinite(z).all());self.assertTrue(((z[1:,-1]-z[:1,-1]).abs().amax(-1)>1e-4).all())
   with torch.no_grad():
    y=x.clone();y[:,49:]=(y[:,49:]+7)%126;torch.testing.assert_close(z[:,:49],m(y)[:,:49],atol=5e-5,rtol=3e-5);torch.testing.assert_close(z[:,:49],m(x[:,:49]),atol=5e-5,rtol=3e-5);torch.testing.assert_close(z[0],m(x[:1])[0],atol=5e-5,rtol=3e-5)
   m(x[:2,:32]).square().mean().backward();self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max()>0 for p in m.parameters()),n)
if __name__=='__main__':
 torch.set_num_threads(1);unittest.main()
