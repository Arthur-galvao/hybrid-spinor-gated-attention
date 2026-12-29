"""Bounded pinned parquet HTTP Range reader (only public unauthenticated data)."""
import io,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parent
URL="https://huggingface.co/datasets/SWE-at-Scale/SWE-at-Scale-Trajectories/resolve/5b07a4343abee4680f5ff28cf10ef2d38eb11059/data/train-00000-of-00001.parquet"
N=44729640
BLOCK=1024*1024
LIMIT=18000000
class Remote(io.RawIOBase):
    def __init__(self):
        self.pos=0; self.cache={}; self.downloaded=0
    def readable(self):return True
    def seekable(self):return True
    def tell(self):return self.pos
    def seek(self,n,whence=0):
        self.pos={0:n,1:self.pos+n,2:N+n}[whence]
        return self.pos
    def read(self,size=-1):
        end=min(N,self.pos+size if size>=0 else N)
        p=self.pos; out=[]
        while p<end:
            k=p//BLOCK; first=k*BLOCK; last=min(N,first+BLOCK)-1
            if k not in self.cache:
                if self.downloaded+last-first+1>LIMIT:raise ValueError("Network byte budget exceeded")
                cache_path=ROOT/"range_cache"/f"{k:03d}.bin"
                cache_path.parent.mkdir(exist_ok=True)
                if cache_path.exists(): b=cache_path.read_bytes()
                else:
                    req=urllib.request.Request(URL,headers={"Range":f"bytes={first}-{last}"})
                    with urllib.request.urlopen(req,timeout=60) as r:
                        expected=f"bytes {first}-{last}/{N}"
                        if r.status!=206 or r.headers.get("Content-Range")!=expected:
                            raise ValueError(f"Range not honored ({r.status}, {r.headers.get('Content-Range')})")
                        b=r.read(last-first+2)
                    if len(b)!=last-first+1:raise ValueError("Wrong range length")
                    cache_path.write_bytes(b)
                self.cache[k]=b;self.downloaded+=len(b)
            q=min(end,last+1);out.append(self.cache[k][p-first:q-first]);p=q
        self.pos=end
        return b"".join(out)
    def readinto(self,b):
        data=self.read(len(b)); b[:len(data)]=data; return len(data)

