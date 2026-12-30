import hashlib, tempfile, unittest, json, random
from pathlib import Path
import numpy as np
from prepare_gutenberg_ascii import prepare, norm, alloc, SOURCES
HERE=Path(__file__).resolve().parent
class Tests(unittest.TestCase):
    def test_allocation(self):
        self.assertEqual(alloc(7,[1,1,1]),[3,2,2])
        self.assertEqual(sum(alloc(100,[3,5,7])),100)
    def test_exact_offline_reproduction(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/'ascii';prepare(HERE/'gutenberg.zip',out)
            for p in sorted((HERE/'ascii').iterdir()):self.assertEqual(p.read_bytes(),(out/p.name).read_bytes(),p.name)
    def test_independent_local_invariants(self):
        stats=json.loads((HERE/'ascii/stats.json').read_text());groups=[]
        for s,n,c in [('train',2211,1991367),('dev',240,216152)]:
            a=np.load(HERE/'ascii'/f'{s}.npy',allow_pickle=False);o=np.load(HERE/'ascii'/f'{s}_offsets.npy',allow_pickle=False)
            self.assertEqual((a.dtype,o.dtype),(np.dtype('uint16'),np.dtype('int64')));self.assertEqual((len(a),len(o)-1),(c,n));self.assertEqual((o[0],o[-1]),(0,len(a)));self.assertTrue(np.all(np.diff(o)>=65));self.assertLessEqual(a.max(),127)
            chunks=[bytes(a[x:y].astype(np.uint8)) for x,y in zip(o[:-1],o[1:])]
            self.assertEqual(len(set(chunks)),n);self.assertEqual(len(set(map(norm,chunks))),n);groups.append((set(chunks),set(map(norm,chunks))))
            self.assertEqual(hashlib.sha256((HERE/'ascii'/f'{s}.npy').read_bytes()).hexdigest(),stats['splits'][s]['data_sha256'])
        self.assertFalse(groups[0][0]&groups[1][0]);self.assertFalse(groups[0][1]&groups[1][1])
        starts=np.load(HERE/'ascii/dev_windows.npy',allow_pickle=False);rng=random.Random(925401)
        self.assertEqual(list(starts),[rng.randrange(int(x),int(y)-64) for x,y in zip(o[:-1],o[1:])]);self.assertEqual(stats['dev_fixed_65byte_exact_occurrences_train'],0)
        self.assertTrue(set(x.split('-')[0] for x in SOURCES['train']).isdisjoint(x.split('-')[0] for x in SOURCES['dev']))
if __name__=='__main__':unittest.main()
