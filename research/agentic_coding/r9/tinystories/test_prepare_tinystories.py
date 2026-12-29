import os,json,unittest,math
from pathlib import Path
import numpy as np
from prepare_tinystories import *

class Tests(unittest.TestCase):
 def test_budget_fail_closed(self):
  b=Budget();b.reserve(LIMIT-1,'range');self.assertEqual(b.used,LIMIT-1)
  with self.assertRaises(RuntimeError):b.reserve(2,'range')
  self.assertEqual(b.used,LIMIT-1)
 def test_exact_and_normalized_dedup(self):
  a='Once upon a time. A little cat played in a big garden with a friend.'
  b=a.upper().replace('.','!');c='A little bird flew over a green hill and sang a lovely song to her friend.'
  raw=set();norm=set();x,reasons,_=select([a,a,b,'tiny','é'*100,c],raw,norm)
  self.assertEqual(len(x),2);self.assertEqual(reasons,{'duplicate_exact':1,'duplicate_normalized':1,'length':1,'non_ascii':1})
  y,reasons,_=select([c],raw,norm);self.assertEqual(y,[]);self.assertEqual(reasons,{'duplicate_exact':1})
 def test_bounds_and_printable(self):
  for t in ['a'*63,'é'*100,'x'*4097,'a'*100+'\x00']:
   self.assertIsNone(eligible(t)[0])
  self.assertEqual(eligible('  '+'a'*65+'\n')[0],'a'*65)
 def test_actual_arrays(self):
  root=Path(os.environ['TINYSTORIES_DATA']);s=json.loads((root/'stats.json').read_text());self.assertEqual(s['revision'],REV);self.assertEqual(s['license'],LICENSE);self.assertFalse(s['final_generated_or_read']);self.assertLessEqual(s['network_budget_reserved_bytes'],LIMIT)
  seen_raw=set();seen_norm=set()
  for split in ('train','dev'):
   a=np.load(root/f'{split}.npy',allow_pickle=False);o=np.load(root/f'{split}_offsets.npy',allow_pickle=False);q=s['splits'][split];self.assertEqual(a.ndim,1);self.assertEqual(a.dtype,np.uint16);self.assertTrue(np.all(a<128));self.assertEqual(o.ndim,1);self.assertEqual(o.dtype,np.int64);self.assertEqual(o[0],0);self.assertEqual(o[-1],len(a));self.assertTrue(np.all(np.diff(o)>=65));self.assertEqual(len(o)-1,q['retained_stories']);self.assertEqual(len(a),q['ascii_characters']);self.assertEqual(digest((root/f'{split}.npy').read_bytes()),q['data_sha256']);self.assertEqual(digest((root/f'{split}_offsets.npy').read_bytes()),q['offsets_sha256'])
   raw=[];norm=[]
   for start,end in zip(o[:-1],o[1:]):
    b=bytes(a[start:end].tolist());h=digest(b);n=digest(normalized(b.decode('ascii')).encode());self.assertNotIn(h,seen_raw);self.assertNotIn(n,seen_norm);seen_raw.add(h);seen_norm.add(n);raw.append(h);norm.append(n)
   self.assertEqual(digest('\n'.join(raw).encode()),q['ordered_raw_story_digest']);self.assertEqual(digest('\n'.join(norm).encode()),q['ordered_normalized_story_digest'])
  import random
  offsets=np.load(root/'dev_offsets.npy',allow_pickle=False);starts=np.load(root/'dev_windows.npy',allow_pickle=False);r=random.Random(s['fixed_dev_windows']['seed']);expected=[r.randrange(int(a),int(b)-64) for a,b in zip(offsets[:-1],offsets[1:])];self.assertEqual(starts.tolist(),expected);self.assertTrue(np.all(starts>=offsets[:-1]) and np.all(starts+65<=offsets[1:]));self.assertEqual(digest((root/'dev_windows.npy').read_bytes()),s['fixed_dev_windows']['sha256'])
if __name__=='__main__':unittest.main()
