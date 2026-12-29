"""Synthetic-only tests; do not access corpus or final data."""
import math
import random
import unittest
from unittest.mock import patch
import numpy as np
try:
    from . import train_codec as c, measure
except ImportError:
    import train_codec as c
    import measure

def toy():
    rng=random.Random(123)
    # Repeat each synthetic line so at least 252 candidate merges meet min frequency.
    samples=[bytes(rng.randrange(256) for _ in range(128)) for _ in range(100)]
    samples.extend([b"R:tool:argument"*16,b"W:tool:argument"*16,b"same prompt"+b"X"*100])
    data={"code":[(x,) for x in samples]*2,"trace":[(b"prompt",b"R",b":argument")]*10}
    return c.BPECodec(measure.fit_tokenizer(data,512))

class TestCodec(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.codecs=(c.ByteCodec(),toy())

    def test_all_bytes_and_utf8(self):
        for codec in self.codecs:
            for x in (bytes(range(256)),bytes(range(255,-1,-1)),b"\x00\xff\x80\xc3\x28","ç🔒\n".encode()):
                self.assertEqual(codec.decode(codec.encode(x)),x)
                record=c.encode_code(codec,x)
                self.assertEqual(c.decode_record(codec,record),(x,))
                self.assertEqual(sum(record.byte_lengths),len(x))
            for b in range(256):self.assertEqual(codec.encode(bytes([b])),(b,))
            for s in (c.PAD,c.BOS,c.EOS,c.SEP,-1,10000):
                with self.assertRaises(ValueError):codec.decode([s])

    def test_action_singleton_and_prefix(self):
        for codec in self.codecs:
            prompt=b"same prompt"
            expected=c.encode_prefix(codec,prompt)
            for a in b"RWTSO":
                for tail in (b":tool:argument",b"",b"\xff\x00",b"R"*50):
                    target=bytes([a])+tail;record=c.encode_agent(codec,prompt,target)
                    j=record.ids.index(c.SEP)+1
                    self.assertEqual(record.ids[:j],expected)
                    self.assertEqual(record.ids[j],a)
                    self.assertEqual(record.byte_lengths[j],1)
                    self.assertEqual(c.decode_record(codec,record),(prompt,target))
                    self.assertEqual(record.completion_bytes,len(target))
            with self.assertRaises(ValueError):c.encode_agent(codec,prompt,b"X:no")
            with self.assertRaises(ValueError):c.encode_agent(codec,prompt,b"")

    def test_split_and_frame_safety(self):
        for codec in self.codecs:
            prompt=b"same prompt"
            target=b"R:tool:argument"
            rec=c.encode_agent(codec,prompt,target)
            j=rec.ids.index(c.SEP)
            self.assertEqual(rec.ids[1:j],codec.encode(prompt))
            self.assertEqual(rec.ids[j+2:-1],codec.encode(target[1:]))
            self.assertEqual(rec.ids[j+1],ord("R"))
            self.assertEqual(rec.ids[0],c.BOS);self.assertEqual(rec.ids[-1],c.EOS)
            self.assertNotIn(c.PAD,rec.ids)
            other=c.encode_agent(codec,b"",target)
            self.assertEqual(other.ids[:2],(c.BOS,c.SEP))
            self.assertEqual(c.decode_record(codec,other),(b"",target))
            self.assertEqual(rec.byte_lengths[0],0)
            self.assertEqual(rec.byte_lengths[j],0)
            self.assertEqual(rec.byte_lengths[-1],0)
        data={"code":[(b"code",)],"trace":[(b"prompt",b"S:tail")]}
        self.assertEqual(c._train_action_split(data),{"code":[(b"code",)],"trace":[(b"prompt",b"S",b":tail")]})
        self.assertEqual(data["trace"],[(b"prompt",b"S:tail")])

    def test_shifted_masks(self):
        for codec in self.codecs:
            r=c.encode_agent(codec,b"same prompt",b"R:tool:argument")
            code=c.encode_code(codec,b"abc")
            b=c.batch_records([r,code],256)
            j=r.ids.index(c.SEP);n=len(r.ids)-1
            self.assertEqual(b.y[0,j],ord("R"));self.assertTrue(b.action[0,j])
            self.assertEqual(int(b.action.sum()),1)
            self.assertEqual(b.completion_payload.sum(),n-j-1)
            self.assertTrue(b.completion[0,n-1]);self.assertEqual(b.y[0,n-1],c.EOS)
            self.assertFalse(b.completion_payload[0,n-1])
            self.assertFalse(b.completion[1].any())
            self.assertFalse(b.valid[0,n:].any());self.assertTrue(np.all(b.y[0,n:]==c.PAD))
            self.assertEqual(b.target_bytes[b.payload].sum(),r.payload_bytes+code.payload_bytes)
            self.assertEqual(b.target_bytes[b.completion_payload].sum(),r.completion_bytes)
            self.assertEqual(int(b.valid[0].sum()),n)
            self.assertEqual(b.y[0,n-1],c.EOS)
            self.assertNotIn(c.BOS,b.y)
            with self.assertRaises(ValueError):c.batch_records([r],n-1)

    def test_normalized_bpb(self):
        for codec in self.codecs:
            rows=[c.encode_agent(codec,b"same prompt",b"R:tool:argument"),c.encode_code(codec,b"abc")]
            batch=c.batch_records(rows,128)
            # Construct artificial per-token nats equal original byte lengths × ln2;
            # every payload byte costs exactly one bit.
            nll=batch.target_bytes*math.log(2)
            nll[batch.y==c.EOS]=math.log(2)
            nll[batch.y==c.SEP]=math.log(2)
            nll[batch.y==c.PAD]=float("nan")  # explicitly excluded
            self.assertAlmostEqual(c.normalized_bpb(nll,batch,scope="all")["bits_per_original_payload_byte"],1)
            self.assertAlmostEqual(c.normalized_bpb(nll,batch,scope="completion")["bits_per_original_payload_byte"],1)
            comp_bytes=rows[0].completion_bytes
            self.assertAlmostEqual(c.normalized_bpb(nll,batch,scope="completion",include_frames=True)["bits_per_original_payload_byte"],1+1/comp_bytes)
            payload_bytes=sum(r.payload_bytes for r in rows)
            self.assertAlmostEqual(c.normalized_bpb(nll,batch,scope="all",include_frames=True)["bits_per_original_payload_byte"],1+3/payload_bytes)
            with self.assertRaises(ValueError):c.normalized_bpb(nll[:,:1],batch)
            bad=nll.copy();bad[batch.action]=-1
            with self.assertRaises(ValueError):c.normalized_bpb(bad,batch)

    def test_matched_records_no_dropping(self):
        rows=[(b"code"*i,) if i%2 else (b"prompt"*i,b"W:tail") for i in range(1,10)]
        # All row identities and decoded data identical regardless of vocab.
        idx=c.same_record_indices(len(rows),5)
        self.assertEqual(idx,c.same_record_indices(len(rows),5))
        result=c.matched_records(rows,self.codecs,context=128,indices=idx)
        for recs,codec in zip(result,self.codecs):
            self.assertEqual(tuple(c.decode_record(codec,r) for r in recs),tuple(rows[i] for i in idx))
        with self.assertRaises(ValueError):c.matched_records(rows,self.codecs,context=2)
        with self.assertRaises(ValueError):c.matched_records(rows,self.codecs,context=128,indices=(0,0))

    def test_hash_mapping_reproducibility(self):
        self.assertEqual(self.codecs[1].mapping_digest(),toy().mapping_digest())
        self.assertNotEqual(self.codecs[0].mapping_digest(),self.codecs[1].mapping_digest())
        self.assertEqual(len(self.codecs[1].mapping_digest()),64)

    def test_complete_native_resume_identity(self):
        from tokenizers import normalizers
        a=toy(); b=toy()
        ident=a.resume_identity()
        self.assertEqual(ident,b.resume_identity())
        self.assertEqual(ident["layout_id"],c.LAYOUT_ID)
        self.assertEqual(len(ident["native_tokenizer_sha256"]),64)
        # Changing a native normalizer leaves ID->payload table unchanged.
        b._tk.t.normalizer=normalizers.NFKC()
        changed=b.resume_identity()
        self.assertEqual(ident["mapping_digest"],changed["mapping_digest"])
        self.assertNotEqual(ident["native_tokenizer_sha256"],changed["native_tokenizer_sha256"])
        self.assertNotEqual(ident,changed)
        self.assertEqual(c.ByteCodec().resume_identity(), c.ByteCodec().resume_identity())
        self.assertIsNone(c.ByteCodec().resume_identity()["native_tokenizer_sha256"])

    def test_raw_vs_decoded_action_metric(self):
        for codec in self.codecs:
            good=c.action_token_metrics(codec,ord("R"),b"R")
            self.assertTrue(all(good.values()))
            wrong=c.action_token_metrics(codec,ord("W"),b"R")
            self.assertTrue(wrong["raw_action_token_valid"])
            self.assertFalse(wrong["raw_action_token_correct"])
            self.assertTrue(wrong["decoded_leading_byte_valid"])
            self.assertFalse(wrong["decoded_leading_byte_correct"])
            self.assertFalse(any(c.action_token_metrics(codec,c.EOS,b"R").values()))
            with self.assertRaises(ValueError):c.action_token_metrics(codec,codec.vocab_size,b"R")
            with self.assertRaises(ValueError):c.action_token_metrics(codec,ord("R"),b"R:argument")
        bpe=self.codecs[1]
        merged=next(i for i in range(260,bpe.vocab_size)
                    if len(bpe.decode([i]))>1 and bpe.decode([i]).startswith(b"R"))
        m=c.action_token_metrics(bpe,merged,b"R")
        self.assertFalse(m["raw_action_token_valid"])
        self.assertFalse(m["raw_action_token_correct"])
        self.assertTrue(m["decoded_leading_byte_valid"])
        self.assertTrue(m["decoded_leading_byte_correct"])

    def test_byte_path_does_not_read_data(self):
        with patch.object(measure,"verify",side_effect=AssertionError("unexpected data read")):
            self.assertIsInstance(c.fit_approved(260),c.ByteCodec)
            with self.assertRaises(ValueError):c.fit_approved(1024)

if __name__=="__main__":unittest.main()
