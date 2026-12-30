import unittest,torch,numpy as np
from train_r19_paper_depth import *
class Tests(unittest.TestCase):
 def test_schedule(self):
  for seed in SEEDS:
   a,b,c,d=[depth_schedule(n,seed) for n in NAMES]
   self.assertTrue(np.array_equal(a,b));self.assertTrue(np.array_equal(c,d));self.assertTrue((a==3).all())
   self.assertEqual(Counter(c.tolist()),{2:400,3:400,4:400})
   for z in (a,b,c,d):self.assertEqual(depth_dry(z)['1200']['cycles'],3600)
   self.assertNotEqual(depth_dry(a)['1200']['digest'],depth_dry(c)['1200']['digest'])
 def test_evaluate_depth_parity(self):
  a=np.arange(65,dtype=np.uint16);o=np.array([0,65],dtype=np.int64);sel=np.array([[0,0]],dtype=np.int64)
  m=build_model(NAMES[1],913);r=evaluate(m,a,o,sel,(1,3,6,12));self.assertEqual(set(r),{'1','3','6','12'})
  x,y=data_core.batch(a,o,sel)
  for k,v in r.items():
   with torch.no_grad():loss=float(F.cross_entropy(m(x,int(k)).reshape(-1,V),y.reshape(-1))/math.log(2))
   self.assertAlmostEqual(v['bpc'],loss,places=5);self.assertTrue(v['finite']);self.assertEqual(v['ascii_labels'],64)
 def test_invalid_state_not_hidden_by_finite_logits(self):
  class Invalid(torch.nn.Module):
   def forward_depths(self,x,depths,diag):
    z=torch.zeros((len(x),x.shape[1],V))
    return {k:z for k in depths},{k:dict(finite_state=False,participation_rank=None,top_eigen_fraction=None,mean_angular_step_rad=None,unit_norm_max_error=None) for k in depths}
  a=np.arange(65,dtype=np.uint16);o=np.array([0,65],dtype=np.int64);sel=np.array([[0,0]],dtype=np.int64)
  d=evaluate(Invalid(),a,o,sel,(4,))['4'];self.assertFalse(d['finite']);self.assertIsNone(d['bpc']);self.assertEqual(d['nonfinite_batches'],1)
if __name__=='__main__':torch.set_num_threads(1);unittest.main()
