"""Extract only IMS test 3 from NASA's nested ZIP / 7z / RAR archive."""
import argparse
from pathlib import Path, PurePosixPath
import subprocess
import zipfile
import py7zr


def safe(names):
    for name in names:
        p = PurePosixPath(name.replace('\\', '/'))
        if p.is_absolute() or '..' in p.parts:
            raise ValueError(f'Unsafe archive path: {name}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, default=Path('data/raw/ims'))
    args = ap.parse_args()
    root = args.root
    unpack = root / 'unpacked'
    unpack.mkdir(exist_ok=True)
    with zipfile.ZipFile(root / 'IMS.zip') as z:
        names = [n for n in z.namelist() if n.lower().endswith('.7z')]
        safe(names)
        if len(names) != 1: raise ValueError(f'Expected one 7z archive: {names}')
        nested = unpack / names[0]
        if not nested.exists() or nested.stat().st_size != z.getinfo(names[0]).file_size:
            z.extract(names[0], unpack)
    with py7zr.SevenZipFile(nested) as z:
        all_names = z.getnames()
        targets = [n for n in all_names if '3rd' in n.lower() and n.lower().endswith('.rar')]
        safe(targets)
        print('7z members:', all_names, flush=True)
        if len(targets) != 1: raise ValueError(f'Expected third-test RAR: {targets}')
        rar = unpack / targets[0]
        # py7zr streams over solid archives without loading the whole dataset.
        if not rar.exists():
            z.extract(path=unpack, targets=targets)
    listing = subprocess.run(['/usr/bin/tar', '-tf', str(rar)], capture_output=True, text=True, check=True).stdout.splitlines()
    safe(listing)
    destination = root / 'test3'
    destination.mkdir(exist_ok=True)
    subprocess.run(['/usr/bin/tar', '-xf', str(rar), '-C', str(destination)], check=True)
    count = sum(p.is_file() and p.name.startswith('2004.') for p in destination.rglob('*'))
    print(f'Extracted {count} timestamp files to {destination}', flush=True)


if __name__ == '__main__': main()
