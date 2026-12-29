import unittest,torch
from nnt_shared_state import build_model,VARIANTS,ROUNDS,D,C
class Tests(unittest.TestCase):
 def test_equal_init_and_first_pass(self):
  torch.manual_seed(912);a=build_model(VARIANTS[0]);rng=torch.random.get_rng_state();torch.manual_seed(912);b=build_model(VARIANTS[1]);self.assertTrue(torch.equal(rng,torch.random.get_rng_state()));self.assertEqual(sum(p.numel() for p in a.parameters()),250123);self.assertTrue(all(torch.equal(t,b.state_dict()[k]) for k,t in a.state_dict().items()));x=torch.randint(0,126,(2,32));s=a.initial_states(x);t=b.initial_states(x);torch.testing.assert_close(s,t);s=a.step(s,0);t=b.step(t,0);torch.testing.assert_close(s,t);self.assertGreater(float((a.step(s,1)-b.step(t,1)).abs().max()),1e-4)
 def test_routing_contrast(self):
  torch.manual_seed(912);a=build_model(VARIANTS[0]);torch.manual_seed(912);b=build_model(VARIANTS[1]);s=torch.randn(2,16,C,D);delta=torch.randn_like(s)*.1;delta=delta-delta.mean(2,keepdim=True);torch.testing.assert_close(b.route(s,1),b.route(s+delta,1),atol=1e-6,rtol=1e-5);self.assertGreater(float((a.route(s,1)-a.route(s+delta,1)).abs().max()),1e-4)
 def test_bounded_causal_calls_live(self):
  for n in VARIANTS:
   torch.manual_seed(912);m=build_model(n,max_seq_len=160);g=torch.Generator().manual_seed(321);x=torch.randint(0,126,(1,160),generator=g).repeat(4,1)
   for i,lag in enumerate([32,64,128],1):x[i,-1-lag]=(x[i,-1-lag]+61)%126
   with torch.no_grad():
    s=m.initial_states(x)
    for i in range(ROUNDS):s=m.step(s,i);self.assertLessEqual(float(s.square().mean(-1).sqrt().max()),1.000001)
    calls=[];hook=m.cell.register_forward_hook(lambda _,a,b:calls.append(tuple(a[0].shape)));z=m(x);hook.remove();self.assertEqual(calls,[(16,160,96)]*2);self.assertTrue(((z[1:,-1]-z[:1,-1]).abs().amax(-1)>1e-4).all());y=x.clone();y[:,49:]=(y[:,49:]+7)%126;torch.testing.assert_close(z[:,:49],m(y)[:,:49],atol=5e-5,rtol=3e-5);torch.testing.assert_close(z[:,:49],m(x[:,:49]),atol=5e-5,rtol=3e-5);torch.testing.assert_close(z[0],m(x[:1])[0],atol=5e-5,rtol=3e-5)
   m(x[:2,:32]).square().mean().backward();self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max()>0 for p in m.parameters()),n)
if __name__=='__main__':torch.set_num_threads(1);unittest.main()
