"""Recover a stalled official PyPI wheel download using verified byte ranges."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import shutil

ROOT = Path('.downloads')
NAME = 'torch-2.14.1-cp312-cp312-macosx_14_0_arm64.whl'
ROOT.mkdir(exist_ok=True)
metadata = ROOT / 'torch-pypi.json'
subprocess.run(['/usr/bin/curl', '-L', '--fail', '--silent', '--show-error', '--retry', '3',
                'https://pypi.org/pypi/torch/2.14.1/json', '-o', str(metadata)], check=True)
entry = next(e for e in json.loads(metadata.read_text())['urls'] if e['filename'] == NAME)
partial = ROOT / (NAME + '.partial')
prefix = partial.stat().st_size if partial.exists() else 0
size = entry['size']
if prefix > size:
    raise ValueError('Partial wheel is larger than expected')
chunk = 8 * 1024 * 1024
parts = [(start, min(start+chunk, size)-1) for start in range(prefix, size, chunk)]

def download(bounds):
    start, end = bounds
    path = ROOT / f'torch-{start}-{end}.part'
    for attempt in range(6):
        existing = path.stat().st_size if path.exists() else 0
        if existing == end-start+1:
            break
        if existing > end-start+1:
            raise ValueError(f'Oversized range file: {path}')
        tail, headers = path.with_suffix('.tail'), path.with_suffix('.headers')
        request_start = start + existing
        response = subprocess.run(['/usr/bin/curl', '-L', '--http1.1', '--fail', '--silent', '--show-error',
                        '--connect-timeout', '30', '--max-time', '180', '--speed-time', '30', '--speed-limit', '1024',
                        '--range', f'{request_start}-{end}', '-D', str(headers), entry['url'], '-o', str(tail)])
        # A timed-out response may still contain a valid prefix of this exact range.
        valid_range = headers.exists() and f'bytes {request_start}-' in headers.read_text().lower()
        if valid_range and tail.exists() and 0 < tail.stat().st_size <= end-request_start+1:
            with path.open('ab') as dest, tail.open('rb') as src:
                shutil.copyfileobj(src, dest)
    if path.stat().st_size != end-start+1:
        raise ValueError(f'Wrong range size {path}')
    print(f'Complete bytes {start}-{end}', flush=True)
    return path

with ThreadPoolExecutor(max_workers=8) as pool:
    paths = list(pool.map(download, parts))
final = ROOT / NAME
with final.open('wb') as dest:
    if prefix:
        with partial.open('rb') as src: shutil.copyfileobj(src, dest)
    for p in paths:
        with p.open('rb') as src: shutil.copyfileobj(src, dest)
assert final.stat().st_size == size
assert hashlib.sha256(final.read_bytes()).hexdigest() == entry['digests']['sha256'], 'SHA256 mismatch'
print('Official PyPI SHA256 verified:', final, flush=True)
