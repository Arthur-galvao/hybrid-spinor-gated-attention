import inspect,unittest
import train_tinystories_spinor_control as old
import train_r17_fresh_pair as new
class Tests(unittest.TestCase):
 def test_core(self):
  for k in ('story_bytes','norm','windows','batch','advance','dry','isalpha','word_tasks','digest_val','baselines','build'):
   self.assertEqual(inspect.getsource(getattr(old,k)),inspect.getsource(getattr(new,k)),k)
  for k in ('V','T','B','STEPS','SEED','LR','POINTS','VAL_WINDOWS','WORD_TASKS'):
   self.assertEqual(getattr(old,k),getattr(new,k),k)
if __name__=='__main__':unittest.main()
