import hashlib,inspect,unittest
from pathlib import Path
import numpy as np
import train_tinystories as old
import train_tinystories_replication as new
class Tests(unittest.TestCase):
 def test_original_unchanged(self):
    self.assertEqual(hashlib.sha256(Path(old.__file__).read_bytes()).hexdigest(),'8000d3d5fd87413ab5ec6603e7f40a56f5f74a8607c23bac52e5218f55885320')
 def test_core_exact(self):
    for n in ('load','story_bytes','norm','windows','batch','advance','dry','isalpha','word_tasks','digest_val','baselines','evaluate','build'):
        self.assertEqual(inspect.getsource(getattr(old,n)),inspect.getsource(getattr(new,n)),n)
    for n in ('V','T','B','STEPS','SEED','LR','POINTS','VAL_WINDOWS','WORD_TASKS'):self.assertEqual(getattr(old,n),getattr(new,n))
 def test_train_seed_variation(self):
    o=np.array([0,65,200,400]);a=new.windows(o,100,912,11)
    np.testing.assert_array_equal(a,old.windows(o,100,912,11))
    for seed in (913,914,915,916):
        b=new.windows(o,100,seed,11);self.assertFalse(np.array_equal(a,b));np.testing.assert_array_equal(b,new.windows(o,100,seed,11))
if __name__=='__main__':unittest.main()
