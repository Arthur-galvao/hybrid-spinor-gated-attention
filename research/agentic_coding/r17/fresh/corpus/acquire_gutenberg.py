"""One bounded download of an independent official NLTK public-domain data package."""
import argparse
from pathlib import Path
import urllib.request
import hashlib
URL="https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/gutenberg.zip"
SIZE=4251829
SHA256="2d3c3ab548c653944310f37f536443ec85d0a0ad855fcae217a0c9efdce2d611"
def acquire(out):
    with urllib.request.urlopen(URL,timeout=60) as r:
        b=r.read(SIZE+1)
    if len(b)!=SIZE or hashlib.sha256(b).hexdigest()!=SHA256:raise ValueError("publisher archive size/digest mismatch")
    with out.open("xb") as f:f.write(b)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);acquire(p.parse_args().out)
