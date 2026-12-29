"""In-memory byte/BPE training codec for controlled agent-action experiments.

No serialization of learned tokenizer, vocabulary, input text or token IDs.
Inputs are verified public-data-derived local train sets; no official/final data.
The first action is always one raw byte; prompt/action/tail encode separately.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import math
import random
from typing import Iterable, Sequence

import numpy as np
try:
    from . import measure
except ImportError:
    import measure

PAD, BOS, EOS, SEP = 256, 257, 258, 259
ACTIONS = frozenset(b"RWTSO")
SUPPORTED = (260, 512)
CODEC_SOURCE_VERSION = "spinor-train-codec-v2"
LAYOUT_ID = "byte-ids-0-255;pad-bos-eos-sep-256-259;prompt-sep-action-singleton-tail-eos-v1"


def _bytes(x: bytes | str) -> bytes:
    if isinstance(x, bytes):
        return x
    if isinstance(x, str):
        return x.encode("utf-8")
    raise TypeError("payload must be bytes or str")

def _split_action(completion: bytes | str) -> tuple[bytes, bytes]:
    raw = _bytes(completion)
    if not raw or raw[0] not in ACTIONS:
        raise ValueError("completion must start with a raw R/W/T/S/O action byte")
    return raw[:1], raw[1:]

class ByteCodec:
    vocab_size = 260
    def encode(self, payload: bytes | str) -> tuple[int,...]:
        return tuple(_bytes(payload))

    def decode(self, ids: Iterable[int]) -> bytes:
        ids = tuple(ids)
        if any(isinstance(i,(bool,np.bool_)) or not isinstance(i, (int,np.integer)) or i<0 or i>255 for i in ids):
            raise ValueError("byte decode accepts only payload IDs 0..255")
        return bytes(ids)

    def byte_lengths(self, ids: Iterable[int]) -> tuple[int,...]:
        ids=tuple(ids)
        self.decode(ids)
        return (1,) * len(ids)

    def mapping_digest(self) -> str:
        # Digest only, no learned pieces or merges serialized.
        return _mapping_digest(self)

    def resume_identity(self) -> dict:
        return _resume_identity(self, architecture="raw-byte")

class BPECodec:
    def __init__(self, tk):
        self._tk=tk
        self.vocab_size=len(tk.remap)
        if self.vocab_size!=512:
            raise ValueError("BPE fit must produce exactly 512 IDs")
        for i in range(256):
            if self.encode(bytes([i]))!=(i,) or self.decode([i])!=bytes([i]):
                raise ValueError("BPE byte IDs must preserve 0..255")

    def encode(self, payload: bytes | str) -> tuple[int,...]:
        return tuple(self._tk.encode(_bytes(payload)))

    def decode(self, ids: Iterable[int]) -> bytes:
        ids=tuple(ids)
        if any(isinstance(i,(bool,np.bool_)) or not isinstance(i,(int,np.integer)) for i in ids):
            raise ValueError("BPE payload IDs must be integers")
        try:
            return self._tk.decode(ids)
        except (KeyError,TypeError) as exc:
            raise ValueError("invalid BPE payload ID, or a reserved frame ID") from exc

    def byte_lengths(self, ids: Iterable[int]) -> tuple[int,...]:
        ids=tuple(ids)
        if any(isinstance(i,(bool,np.bool_)) or not isinstance(i,(int,np.integer)) for i in ids):
            raise ValueError("BPE payload IDs must be integers")
        try: return tuple(len(self._tk.inverse[i]) for i in ids)
        except (KeyError,TypeError) as exc:
            raise ValueError("invalid BPE payload ID, or a reserved frame ID") from exc

    def mapping_digest(self) -> str:
        return _mapping_digest(self)

    def resume_identity(self) -> dict:
        """Pin every native tokenizer option, including BPE merge ranks."""
        # Native serialization lives only as a temporary in-memory string.
        # Return/store the one-way digest, never the serialization or merges.
        native_sha = hashlib.sha256(self._tk.t.to_str().encode("utf-8")).hexdigest()
        identity = _resume_identity(self, architecture="byte-bpe", native_sha=native_sha)
        identity["fit_source_sha256"]=hashlib.sha256(Path(measure.__file__).read_bytes()).hexdigest()
        identity["native_tokenizers_version"]=__import__("tokenizers").__version__
        return identity

def _resume_identity(codec, *, architecture: str, native_sha: str|None=None) -> dict:
    """Exact comparable checkpoint identity; no token table or model state."""
    return {
        "codec_architecture":architecture,
        "codec_source_version":CODEC_SOURCE_VERSION,
        "codec_source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "layout_id":LAYOUT_ID,
        "vocab_size":codec.vocab_size,
        "mapping_digest":codec.mapping_digest(),
        "native_tokenizer_sha256":native_sha,
    }

def action_token_metrics(codec, token_id: int, expected: bytes|str) -> dict[str,bool]:
    """Separate raw singleton action-token correctness from decoded leading byte.

    Evaluate the *first* predicted ID after the independent prompt prefix. A
    merged BPE ID that begins 'R...' can be leading-byte correct while being
    incorrect under this codec's mandated singleton-action layout.
    """
    a,tail=_split_action(expected)
    if tail:
        raise ValueError("expected action must be one raw byte")
    if isinstance(token_id,(bool,np.bool_)) or not isinstance(token_id,(int,np.integer)):
        raise ValueError("predicted ID must be an integer")
    i=int(token_id)
    if not 0<=i<codec.vocab_size:
        raise ValueError("predicted ID outside vocabulary")
    raw_valid=i in ACTIONS
    raw_correct=raw_valid and i==a[0]
    try:
        decoded=codec.decode([i])
    except ValueError:
        decoded=b""
    first=decoded[:1]
    leading_valid=bool(first) and first[0] in ACTIONS
    return {"raw_action_token_valid":raw_valid,
            "raw_action_token_correct":raw_correct,
            "decoded_leading_byte_valid":leading_valid,
            "decoded_leading_byte_correct":leading_valid and first==a}

def _mapping_digest(codec) -> str:
    """One-way fingerprint to refuse mismatched token-ID maps on replay."""
    h=hashlib.sha256(b"spinor-codec-v1\0")
    for i in range(codec.vocab_size):
        payload=bytes([i-256]) if PAD<=i<=SEP else codec.decode([i])
        h.update(i.to_bytes(4,"little"));h.update(len(payload).to_bytes(4,"little"));h.update(payload)
    return h.hexdigest()

@dataclass(frozen=True)
class EncodedRecord:
    """One standalone unpadded record; each byte_length counts original bytes.

    Roles encode target provenance: prompt or code payload, action, argument,
    and non-payload frame. EOS is intentionally framed, never a payload byte.
    """
    ids: tuple[int,...]
    byte_lengths: tuple[int,...]
    roles: tuple[str,...]
    agent: bool

    def __post_init__(self):
        if not (len(self.ids)==len(self.byte_lengths)==len(self.roles)) or len(self.ids)<2:
            raise ValueError("misaligned record fields")
        if self.ids[0]!=BOS or self.ids[-1]!=EOS or PAD in self.ids:
            raise ValueError("record must be BOS...EOS, unpadded")
        if self.ids.count(BOS)!=1 or self.ids.count(EOS)!=1:
            raise ValueError("invalid record framing")
        if self.ids.count(SEP)!=int(self.agent):
            raise ValueError("invalid segment separator count")
        for i,n,r in zip(self.ids,self.byte_lengths,self.roles):
            if i<0 or n<0 or ((PAD<=i<=SEP)!=(n==0)):
                raise ValueError("nonpayload frame/payload length mismatch")
            if (n==0)!=(r=="frame"):
                raise ValueError("invalid role for frame")
        if self.agent:
            j=self.ids.index(SEP)+1
            if (j>=len(self.ids)-1 or self.ids[j] not in ACTIONS or
                self.byte_lengths[j]!=1 or self.roles[j]!="action" or
                self.roles[1:j-1]!=("prompt",)*(j-2) or
                self.roles[j+1:-1]!=("argument",)*(len(self.ids)-j-2)):
                raise ValueError("agent record has invalid chronology or action")
        elif self.roles[1:-1]!=("code",)*(len(self.ids)-2):
            raise ValueError("non-agent record has invalid payload role")

    @property
    def payload_bytes(self) -> int:
        return sum(self.byte_lengths)

    @property
    def completion_bytes(self) -> int:
        return sum(n for n,r in zip(self.byte_lengths,self.roles) if r in ("action","argument"))

def encode_prefix(codec,prompt: bytes | str) -> tuple[int,...]:
    """Generation prefix is independent of any future completion."""
    return (BOS,*codec.encode(prompt),SEP)

def encode_code(codec, payload: bytes | str) -> EncodedRecord:
    ids=codec.encode(payload)
    n=codec.byte_lengths(ids)
    if sum(n)!=len(_bytes(payload)):
        raise ValueError("invalid byte length")
    return EncodedRecord((BOS,*ids,EOS),(0,*n,0),
                         ("frame",*("code",)*len(ids),"frame"),False)

def encode_agent(codec, prompt: bytes | str, completion: bytes | str) -> EncodedRecord:
    prompt=_bytes(prompt)
    a,tail=_split_action(completion)
    p=codec.encode(prompt)
    t=codec.encode(tail)
    lp,lt=codec.byte_lengths(p),codec.byte_lengths(t)
    if sum(lp)!=len(prompt) or sum(lt)!=len(tail):
        raise ValueError("invalid segment byte length")
    return EncodedRecord((BOS,*p,SEP,a[0],*t,EOS),
                         (0,*lp,0,1,*lt,0),
                         ("frame",*("prompt",)*len(p),"frame","action",*("argument",)*len(t),"frame"),
                         True)

def decode_record(codec, record: EncodedRecord) -> tuple[bytes,...]:
    """Return exactly (code,) or (prompt, completion) with zero frame bytes."""
    raw=record.ids
    if record.agent:
        j=raw.index(SEP)
        parts=(codec.decode(raw[1:j]),codec.decode(raw[j+1:-1]))
    else: parts=(codec.decode(raw[1:-1]),)
    if sum(map(len,parts))!=record.payload_bytes:
        raise ValueError("byte-length metadata is inconsistent with decoding")
    return parts

@dataclass(frozen=True)
class TrainingBatch:
    x: np.ndarray
    y: np.ndarray
    valid: np.ndarray
    payload: np.ndarray
    completion: np.ndarray
    completion_payload: np.ndarray
    action: np.ndarray
    target_bytes: np.ndarray

def batch_records(records: Sequence[EncodedRecord],context: int) -> TrainingBatch:
    """Fixed context is next-token position count. No truncating or dropping rows.

    Shift BOS...EOS into x/y; valid includes SEP/EOS, not PAD/BOS.
    completion includes action/argument/EOS (but not prompt or SEP).
    payload masks exclude all frame tokens; target_bytes gives per-y original
    byte count (0 on frame and PAD). Right-pad only within a record.
    """
    if not records or not isinstance(context,int) or context<1:
        raise ValueError("context must be a positive integer and records nonempty")
    x=np.full((len(records),context), PAD,dtype=np.int64);y=x.copy()
    valid=np.zeros_like(x,dtype=bool);payload=valid.copy()
    completion=valid.copy();completion_payload=valid.copy();action=valid.copy()
    target_bytes=np.zeros_like(x)
    for i,r in enumerate(records):
        n=len(r.ids)-1
        if n>context: raise ValueError("record does not fit fixed context")
        x[i,:n]=r.ids[:-1];y[i,:n]=r.ids[1:]
        target_bytes[i,:n]=r.byte_lengths[1:]
        valid[i,:n]=True; payload[i,:n]=target_bytes[i,:n]>0
        if r.agent:
            j=r.ids.index(SEP)   # y[j] is action
            completion[i,j:n]=True
            completion_payload[i,j:n-1]=True
            action[i,j]=True
    return TrainingBatch(x,y,valid,payload,completion,completion_payload,action,target_bytes)

def normalized_bpb(nll: np.ndarray,batch: TrainingBatch,*,scope: str="completion",
                   include_frames: bool=False) -> dict[str,float|int]:
    """Unweighted CE in natural logs -> total bits / original payload bytes.

    'completion': action/argument only or +EOS; 'all': all payload or +SEP/EOS.
    No BOS or PAD loss. Aggregate sums before division (never average records).
    Caller must pass raw per-position negative log-likelihood, not auxiliary or
    class-weighted objective. Frames are overhead in numerator, zero bytes.
    """
    a=np.asarray(nll,dtype=np.float64)
    if a.shape!=batch.y.shape:
        raise ValueError("NLL shape mismatches shifted target shape")
    if scope=="completion": base=batch.completion_payload; framed=batch.completion
    elif scope=="all": base=batch.payload;framed=batch.valid
    else: raise ValueError("scope must be completion or all")
    selected=framed if include_frames else base
    nbytes=int(batch.target_bytes[base].sum()); nll_values=a[selected]
    if nbytes<=0 or not np.all(np.isfinite(nll_values)) or np.any(nll_values<0):
        raise ValueError("empty denominator or invalid raw NLL")
    nats=float(nll_values.sum(dtype=np.float64))
    return dict(bits_per_original_payload_byte=nats/(math.log(2)*nbytes),
                original_payload_bytes=nbytes, supervised_positions=int(selected.sum()),sum_nats=nats)

def same_record_indices(n: int, limit: int | None=None,seed: int=20261229) -> tuple[int,...]:
    """Fixed source-row index selection, independent of codec or token length."""
    if n<1 or (limit is not None and limit<1):
        raise ValueError("empty dataset or limit")
    if limit is None or limit>=n:return tuple(range(n))
    return tuple(sorted(random.Random(seed).sample(range(n),limit)))

def matched_records(rows: Sequence[tuple[bytes|str,...]],codecs: Sequence,*,context: int,
                    indices: Sequence[int]|None=None) -> tuple[tuple[EncodedRecord,...],...]:
    """Encode explicitly selected identical records for every arm, fail on any overflow.

    Rows are (code,) or (prompt, completion); selection is frozen upstream.
    Reducing context by separately dropping/truncating BPE/byte rows is forbidden.
    """
    if not codecs or not rows:
        raise ValueError("empty codecs or rows")
    if not isinstance(context,int) or context<1:
        raise ValueError("context must be positive")
    selected=tuple(range(len(rows))) if indices is None else tuple(indices)
    if not selected or len(set(selected))!=len(selected) or any(i<0 or i>=len(rows) for i in selected):
        raise ValueError("invalid matched source indices")
    result=[]
    for codec in codecs:
        encoded=[]
        for i in selected:
            row=rows[i]
            if len(row)==1:r=encode_code(codec,row[0])
            elif len(row)==2:r=encode_agent(codec,*row)
            else:raise ValueError("invalid source row shape")
            if len(r.ids)-1>context:
                raise ValueError("matched source record exceeds context in at least one arm")
            if decode_record(codec,r)!=tuple(map(_bytes,row)):
                raise ValueError("roundtrip failure")
            encoded.append(r)
        result.append(tuple(encoded))
    return tuple(result)

def _train_action_split(train):
    """Split each R2 target around raw action before BPE learns pair counts."""
    return {
        "code":train["code"],
        "trace":[(prompt,*_split_action(completion)) for prompt,completion in train["trace"]]
    }

def fit_approved(vocab_size: int=512, *, r1_data: Path|None=None,
                 r2_data: Path|None=None):
    """Fit on verified original sampled train records only, in memory.

    Before fitting verify original array and metadata hashes, and reproduction of
    train sample counts. Dev repo metadata only for exclusion; hashes/frame
    checks read local dev inputs but do not supply byte payload to BPE.
    """
    if vocab_size not in SUPPORTED: raise ValueError("supported vocabulary: 260 or 512")
    if vocab_size==260: return ByteCodec()
    # The helper's approved root configuration is process-local. Do not invoke
    # parser or output writer; restore globals even on failure.
    prev={k:getattr(measure,k,None) for k in ("R1","R2","SR")}
    absent={k for k in prev if not hasattr(measure,k)}
    try:
        measure.R1=Path(r1_data or measure.sibling_data("r1")).resolve()
        measure.R2=Path(r2_data or measure.sibling_data("r2")).resolve()
        measure.SR=measure.R2/"trajectory_review_approval.json"
        if json.loads(measure.SR.read_text()).get("approved") is not True:
            raise ValueError("R2 data has no affirmative reviewer approval")
        observed=measure.verify()
        historic=json.loads((Path(__file__).resolve().parent/"aggregate.json").read_text())
        if any(observed.get(k)!=v for k,v in historic["data_hashes"].items()):
            raise ValueError("approved source hash differs from historical aggregate")
        train,details=measure.load()
        if details!=historic["fit_sample"]:
            raise ValueError("deterministic sample aggregate differs from historical fit")
        return BPECodec(measure.fit_tokenizer(_train_action_split(train),512))
    finally:
        for k,v in prev.items():
            if k in absent:
                if hasattr(measure,k):delattr(measure,k)
            else:setattr(measure,k,v)
