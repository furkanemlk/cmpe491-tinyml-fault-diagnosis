"""Resume the NASA-linked IMS archive with checked HTTP byte ranges."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import zipfile

URL = 'https://phm-datasets.s3.amazonaws.com/NASA/4.+Bearings.zip'
SIZE = 1075597174  # Content-Length observed on the NASA-linked archive.
root = Path('data/raw/ims')
root.mkdir(parents=True, exist_ok=True)
final, prefix = root/'IMS.zip', root/'IMS.zip.partial'
if final.exists() and final.stat().st_size == SIZE:
    with zipfile.ZipFile(final) as z:
        assert z.testzip() is None
    print('Archive already complete and ZIP CRC checked.')
    raise SystemExit(0)
if final.exists() and not prefix.exists():
    final.replace(prefix)
start = prefix.stat().st_size if prefix.exists() else 0
parts_dir = root/'parts'
parts_dir.mkdir(exist_ok=True)
chunk = 16*1024*1024
segments = [(n, min(n+chunk, SIZE)-1) for n in range(start, SIZE, chunk)]

def fetch(bounds):
    lo, hi = bounds
    p = parts_dir/f'{lo}-{hi}.part'
    for attempt in range(12):
        offset = p.stat().st_size if p.exists() else 0
        if offset == hi-lo+1: return p
        if offset > hi-lo+1: raise ValueError('Oversized part')
        tail, header = p.with_suffix('.tail'), p.with_suffix('.header')
        subprocess.run(['/usr/bin/curl','-L','--http1.1','--fail','--silent','--show-error',
                        '--connect-timeout','20','--max-time','120','--speed-time','30','--speed-limit','1024',
                        '--range',f'{lo+offset}-{hi}','-D',str(header),URL,'-o',str(tail)])
        valid = header.exists() and f'bytes {lo+offset}-' in header.read_text().lower()
        if valid and tail.exists() and 0 < tail.stat().st_size <= hi-lo-offset+1:
            with p.open('ab') as out, tail.open('rb') as src: shutil.copyfileobj(src,out)
        if p.exists() and p.stat().st_size == hi-lo+1:
            print(f'Complete IMS bytes {lo}-{hi}',flush=True)
            return p
    raise RuntimeError(f'Incomplete range {lo}-{hi}; partial data preserved')

with ThreadPoolExecutor(max_workers=8) as pool:
    parts=list(pool.map(fetch,segments))
with final.open('wb') as out:
    if prefix.exists():
        with prefix.open('rb') as src: shutil.copyfileobj(src,out)
    for p in parts:
        with p.open('rb') as src: shutil.copyfileobj(src,out)
assert final.stat().st_size == SIZE
with zipfile.ZipFile(final) as z:
    assert z.testzip() is None
    names=z.namelist()
h=hashlib.sha256()
with final.open('rb') as f:
    for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
(root/'manifest.json').write_text(json.dumps({'url':URL,'size':SIZE,'sha256':h.hexdigest(),
                                              'zip_crc_verified':True,'members':names},indent=2))
print('IMS complete; ZIP CRC verified.',flush=True)
