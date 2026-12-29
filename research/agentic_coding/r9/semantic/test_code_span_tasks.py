import os,unittest,collections
from code_span_tasks import *
class Tests(unittest.TestCase):
 def test_near_audit(self):
  train=[('p','py','a = 1 + 2 * 3\nreturn a + 7')]
  n=NearAudit(train);self.assertEqual(n.closest(train[0][2])[0],1.)
  self.assertGreater(n.closest('weird a = 1 + 2 * 3\nreturn a + 7')[0],.5)
 def test_original_corpus(self):
  root=os.environ.get('CODE_DATA');self.assertIsNotNone(root,'CODE_DATA required for actual pinned corpus test')
  rows,ag=generate_dev_code(root);self.assertEqual(ag['rows_digest'],'0414a7623b23344cc8232617c2a0b171d2e97cf0eccbbfda7e69cbdfe55717b2');self.assertEqual(len(rows),36);self.assertEqual(ag['repo_overlap'],0);self.assertEqual(ag['exact_normalized_selected_full_spans'],0);self.assertLess(ag['max_bounded_near_jaccard'],.8)
  val=load(root,'val');val_text='\0'.join(v[2].replace('\r\n','\n') for v in val)
  for r in rows:
   c=r['candidates'];self.assertEqual(len(c),5);self.assertEqual(len(set(c)),5);lens={len(x.encode()) for x in c};self.assertEqual(len(lens),1)
   self.assertLessEqual(len(r['prompt'].encode())+next(iter(lens))+2,128)
   self.assertIn(r['prompt']+c[r['correct_index']],val_text)
  self.assertEqual(collections.Counter(r['tier'] for r in rows),{'py':12,'go':12,'java':12})
 def test_expression_overlap(self):
  root=os.environ.get('CODE_DATA');self.assertIsNotNone(root)
  a=expression_overlap(root);self.assertEqual(a['expression_stats']['rows_digest'],'35b186782fcac60d5cacbb24738f336645f24b9a345d6919dfb1d8120f95f615')
  self.assertEqual(sum(z['exact_full_task_substring']+z['normalized_full_task_substring']+z['bounded_near_full_span_ge_.8'] for z in a['overlap_by_tier'].values()),0)
if __name__=='__main__':unittest.main()
