import unittest,torch
from train_r19_mp2s_cd import *
class Tests(unittest.TestCase):
 def test_counts_and_selection(self):
  for n in ARMS:
   m=build_model(n,913);o=MP2S(m);self.assertEqual(len(o.weights),42);self.assertEqual(len(o.excluded),20)
   q=expected_counts(o,1200,3600)
   self.assertEqual(q['patch']['forward_sites'],1200*128);self.assertEqual(q['unpatch']['backward_visits'],1200)
   self.assertEqual(q['core.0.q']['forward_sites'],1200*384);self.assertEqual(q['core.0.q']['backward_sites'],q['core.0.q']['forward_sites'])
   self.assertTrue(all(not n.startswith(('head','scribe','byte_emb')) for n in o.weights))
 def test_schedule_fixed_and_reference_pin(self):
  self.assertEqual(len(REF_SHA),4)
  for seed in SEEDS:
   self.assertEqual(len(REF_SHA[seed]),2)
   for n in ARMS:
    q=old.depth_dry(old.depth_schedule(n,seed))['1200'];self.assertEqual(q['cycles'],3600);self.assertEqual(q['histogram'],{'2':400,'3':400,'4':400})
if __name__=='__main__':torch.set_num_threads(1);unittest.main()
