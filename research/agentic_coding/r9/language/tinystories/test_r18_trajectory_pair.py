import inspect,unittest,torch,math,numpy as np
import train_r17_fresh_pair as old
import train_r18_trajectory_pair as new
class Fake(torch.nn.Module):
 def forward(self,x):
  z=torch.zeros((len(x),3,x.shape[1],260))
  z[:,0,:,97]=4.;z[:,1,:,98]=4.;z[:,2,:,98]=4.
  return z
class Tests(unittest.TestCase):
 def test_core_unchanged(self):
  for k in ('load','story_bytes','norm','windows','batch','advance','dry','isalpha','word_tasks','digest_val','baselines','build'):
   self.assertEqual(inspect.getsource(getattr(old,k)),inspect.getsource(getattr(new,k)),k)
  for k in ('V','T','B','STEPS','SEED','LR','POINTS','VAL_WINDOWS','WORD_TASKS'):self.assertEqual(getattr(old,k),getattr(new,k),k)
 def test_evaluate_uses_probability_mean_not_logits_or_lane0(self):
  # 64 targets all 'b'; two confident lanes support b, one supports a.
  a=np.full(65,98,dtype=np.uint16);o=np.array([0,65],dtype=np.int64);sel=np.array([[0,0]],dtype=np.int64)
  d=new.evaluate(Fake(),a,o,sel,[],98,b'b',free=False)
  z=Fake()(torch.full((1,64),98))
  expected=float(-z.softmax(-1).mean(1)[0,0,98].log()/math.log(2))
  self.assertAlmostEqual(d['bpc'],expected,places=5);self.assertEqual(d['next_byte_correct'],64)
if __name__=='__main__':torch.set_num_threads(1);unittest.main()
