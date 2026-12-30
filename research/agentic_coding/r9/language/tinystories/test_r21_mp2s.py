import unittest,torch,io
from train_r21_mp2s import *
from mp2s_variable import inverse_root,normalized_cov
class Tests(unittest.TestCase):
 def test_counts_and_schedule(self):
  for seed in SEEDS:
   for i,n in enumerate(ARMS):
    q=old.depth_dry(old.depth_schedule(n,seed))['1200'];self.assertEqual(q['cycles'],3600)
    self.assertEqual(q['histogram'],{'2':0,'3':1200,'4':0} if i<2 else {'2':400,'3':400,'4':400})
  for i,n in enumerate(ARMS):
   m=build_model(n,913);o=MP2S(m);self.assertEqual(len(o.weights),37 if i==0 else 42);self.assertEqual(len(o.excluded),20)
   self.assertEqual(sum(p.numel() for p in o.weights.values()),sum(p.numel() for p in m.parameters())-sum(p.numel() for p in o.excluded.values()))
   self.assertEqual(sum(p.numel() for p in m.parameters()),PARAMS)
   self.assertEqual(sum(p.numel() for p in o.weights.values()),922560);self.assertEqual(sum(p.numel() for p in o.excluded.values()),75008)
   self.assertEqual(o.analytic_bytes(),dict(cov_and_root=19726336 if i==0 else 18075136,momentum=3690240,adam_excluded_m_v=600064,capture_grams=9863168 if i==0 else 9037568))
   q=expected_counts(o,1200,3600);self.assertEqual(q['core.0.q']['forward_sites'],460800)
   self.assertEqual(q['patch']['forward_sites'],153600);self.assertEqual(q['patch']['forward_visits'],1200)
 def test_root_actual_dimensions_rank_one(self):
  g=torch.Generator().manual_seed(1919)
  for d in (120,272,304,312):
   for x in (torch.eye(1,d).flatten(),torch.ones(d),torch.randn(d,generator=g),torch.randn(d,generator=g)):
    a=normalized_cov(x[:,None]@x[None,:],1);p=inverse_root(a)
    vals,u=torch.linalg.eigh(a.double());ref=(u*vals.rsqrt())@u.T
    self.assertGreaterEqual(float(vals.min()),.0998)
    self.assertLessEqual(float(torch.linalg.matrix_norm(p.double()@a.double()@p.double()-torch.eye(d,dtype=torch.float64))/math.sqrt(d)),1e-4)
    self.assertLess(float(torch.linalg.matrix_norm(p.double()-ref)/torch.linalg.matrix_norm(ref)),1e-4)
 def test_scaled_resume_variable_5plus5(self):
  for name in ARMS:
   g=torch.Generator().manual_seed(1209);xs=[torch.randint(0,256,(1,8),generator=g) for _ in range(10)]
   a=build_model(name,913);b=build_model(name,913);oa=MP2S(a);ob=MP2S(b)
   def run(m,o,start,stop):
    for i in range(start,stop):
     d=3 if name in ARMS[:2] else (2,3,4)[i%3];x=xs[i];y=x.roll(-1,1)
     m.train();o.zero_grad();o.begin();loss=F.cross_entropy(m(x,d).flatten(0,1),y.flatten());loss.backward()
     norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);o.step(2,8,float((1/(norm+1e-6)).clamp(max=1)),.003,depth=d)
   run(a,oa,0,10);run(b,ob,0,5);buf=io.BytesIO();torch.save(dict(model=b.state_dict(),opt=ob.state_dict()),buf);buf.seek(0);saved=torch.load(buf,weights_only=True)
   c=build_model(name,913);oc=MP2S(c);c.load_state_dict(saved['model']);oc.load_state_dict(saved['opt']);run(c,oc,5,10)
   def eq(x,y):
    if isinstance(x,torch.Tensor):torch.testing.assert_close(x,y,rtol=0,atol=0)
    elif isinstance(x,dict):self.assertEqual(set(x),set(y));[eq(x[k],y[k]) for k in x]
    elif isinstance(x,list):self.assertEqual(len(x),len(y));[eq(p,q) for p,q in zip(x,y)]
    else:self.assertEqual(x,y)
   eq(a.state_dict(),c.state_dict());eq(oa.state_dict(),oc.state_dict())
if __name__=='__main__':torch.set_num_threads(1);unittest.main()
