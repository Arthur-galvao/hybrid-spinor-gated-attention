import hashlib,inspect,unittest
from pathlib import Path
import train_tinystories_replication as old
import train_tinystories_spinor_control as new
class Tests(unittest.TestCase):
 def test_r16_unchanged(self):
    self.assertEqual(hashlib.sha256(Path(old.__file__).read_bytes()).hexdigest(),'15ec9a41b23348a7a87c0569397e6505a10c68fc0f2b1d1f2d66d8d1a2b3ea82')
 def test_core_exact(self):
    for n in ('load','story_bytes','norm','windows','batch','advance','dry','isalpha','word_tasks','digest_val','baselines','evaluate','build'):
        self.assertEqual(inspect.getsource(getattr(old,n)),inspect.getsource(getattr(new,n)),n)
    for n in ('V','T','B','STEPS','SEED','LR','POINTS','VAL_WINDOWS','WORD_TASKS'):self.assertEqual(getattr(old,n),getattr(new,n))
if __name__=='__main__':unittest.main()
