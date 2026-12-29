import unittest,os,json
from pathlib import Path
from collections import Counter
import numpy as np
from prepare_language import *

class Tests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.train=generate('train');cls.dev=generate('dev')
 def test_determinism_and_group_split(self):
  self.assertEqual(self.train,generate('train'));self.assertEqual(self.dev,generate('dev'));self.assertEqual((len(self.train),len(self.dev)),(2016,368))
  self.assertEqual(len({tuple(r['prompt_tokens']) for r in self.train+self.dev}),2384)
  self.assertFalse({r['group_id'] for r in self.train}&{r['group_id'] for r in self.dev})
  for task,labels in [('agreement',PERIODS),('attribute',COLORS),('short',OBJECTS),('delay',OBJECTS)]:
   for label in labels:
    a,b,c=[set(groups(task,label,s)) for s in ('train','dev','reserved')];self.assertFalse(a&b or b&c or a&c)
  with self.assertRaises(ValueError):generate('final')
 def test_contract_and_oracle(self):
  self.assertEqual(len(VOCAB),260);self.assertEqual(VOCAB[PAD],'<pad>');self.assertEqual(VOCAB[BOS],'<bos>');self.assertEqual(VOCAB[EOS],'<eos>')
  for r in self.train+self.dev:
   self.assertEqual(r['prompt_tokens'][0],BOS);self.assertTrue(all(0<=v<len(WORDS) for v in r['prompt_tokens'][1:]+r['target_tokens']))
   self.assertEqual(r['target_tokens'],[r['target_id'],IDS['.']]);self.assertEqual(r['choices'][r['correct_index']],r['target_id']);self.assertEqual(len(set(r['choices'])),len(r['choices']))
   self.assertEqual(r['all_tokens'],r['prompt_tokens']+r['target_tokens']+[EOS]);self.assertLessEqual(len(r['all_tokens']),CONTEXT+1)
   self.assertEqual(oracle({'prompt_tokens':r['prompt_tokens'],'task':r['task']}),r['target_id'])
 def test_balance_and_surface_holdout(self):
  self.assertEqual(Counter(r['task'] for r in self.train),{'agreement':480,'attribute':480,'short':480,'delay':576});self.assertEqual(Counter(r['task'] for r in self.dev),{'agreement':80,'attribute':80,'short':80,'delay':128})
  self.assertFalse(any(r['template_id']==3 or r['tier']=='delay_4' for r in self.train));self.assertEqual(sum(r['template_id']==3 for r in self.dev),184)
  self.assertTrue({z for r in self.dev for z in r['all_tokens']}<={z for r in self.train for z in r['all_tokens']})
  for split,rows in [('train',self.train),('dev',self.dev)]:
   tiers=defaultdict(Counter)
   for r in rows:tiers[r['task'],r['tier']][r['target_id']]+=1
   self.assertTrue(all(len(set(z.values()))==1 for z in tiers.values()))
 def test_delay_distractors_no_cross_split_composition(self):
  split_pairs={}
  for split,rows in [('train',self.train),('dev',self.dev)]:
   pairs=set()
   for r in rows:
    if r['task']!='delay':continue
    w=decode(r['prompt_tokens'][1:]);q=w.index('?');end=max(i for i in range(q) if w[i]=='.');start=0
    for j in range(end+1):
     if w[j]=='.':
      sent=w[start:j];start=j+1;owner,obj=sent[0],sent[3];self.assertIn((owner,),groups('delay',obj,split));pairs.add((owner,obj))
   split_pairs[split]=pairs
  self.assertFalse(split_pairs['train']&split_pairs['dev'])
 def test_pinned_actual_arrays(self):
  d=Path(os.environ['LANG_DATA']);ag=json.loads((d/'stats.json').read_text());self.assertEqual(ag['digest'],{'train':digest_rows(self.train),'dev':digest_rows(self.dev)})
  for f,h in ag['file_sha256'].items():self.assertEqual(sha((d/f).read_bytes()),h)
  for split,rows in [('train',self.train),('dev',self.dev)]:
   self.assertEqual([json.loads(line) for line in (d/f'{split}.jsonl').read_text().splitlines()],rows)
   a=np.load(d/f'{split}.npy',allow_pickle=False);self.assertEqual(a.shape,(len(rows),65));self.assertEqual(a.dtype,np.uint16)
   for i,r in enumerate(rows):self.assertEqual(a[i,:len(r['all_tokens'])].tolist(),r['all_tokens']);self.assertTrue(np.all(a[i,len(r['all_tokens']):]==PAD))
  self.assertEqual(ag['ngram_calibration'],ngram_calibration(self.train,self.dev))
if __name__=='__main__':unittest.main()
