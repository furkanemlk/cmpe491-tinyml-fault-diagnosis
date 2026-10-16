"""Create auditable feature arrays. Never fabricates or duplicates observations.

Targets:
  ims: paper task CWRU -> IMS test 3 channel 3 (MAD > .06 pseudo-labels).
  cwru-load: provisional CWRU 0/1 HP -> 2/3 HP task, NOT the paper's IMS task.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from scipy.io import loadmat
from bearing_tl.features import extract_features, nonoverlap_windows, FEATURE_NAMES


def drive_end_key(mat, file_number):
    keys = [key for key in mat if key.endswith('_DE_time')]
    expected = f'X{file_number:03d}_DE_time'
    # Official 99.mat contains both X098 and X099. Select its own record,
    # otherwise the source's load-1 record could enter the target load-2 data.
    if expected in keys:
        return expected
    if len(keys) == 1:
        return keys[0]
    raise ValueError(f'Ambiguous drive-end channel for {file_number}: {keys}')


def cwru_rows(directory, window):
    rows = []
    manifest = json.loads((directory / "manifest.json").read_text())
    for entry in manifest:
        path = directory / entry["file"]
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != entry["sha256"]:
            raise ValueError(f"Checksum mismatch: {path}")
        mat = loadmat(path)
        key = drive_end_key(mat, int(path.stem))
        signals = nonoverlap_windows(mat[key], window)
        features = extract_features(signals)
        load = int(entry["original_label"].rsplit("_", 1)[1])
        for i, feature in enumerate(features):
            rows.append({"x": feature, "y": entry["label"],
                         "id": f"CWRU/{entry['file']}/{key}/{i*window}:{(i+1)*window}",
                         "record": entry["file"], "load": load})
    return rows


def ims_rows(directory):
    # Accept only original date-named files; one file is one 20480-sample window.
    files = sorted(p for p in directory.rglob("*") if p.is_file()
                   and len(p.name.split(".")) == 6 and p.name.startswith("2004."))
    if not files:
        raise ValueError("No IMS test-3 timestamp files found. Supply the extracted third test folder.")
    rows = []
    for i, path in enumerate(files):
        raw = np.loadtxt(path)
        if raw.shape != (20480, 4):
            raise ValueError(f"Unexpected test-3 recording shape {raw.shape}: {path}")
        feature = extract_features(raw[:, 2])[0]
        rows.append({"x": feature, "y": int(feature[2] > .06),
                     "id": f"IMS/test3/{path.name}/channel3", "record": path.name})
        if i % 500 == 0:
            print(f"IMS features: {i}/{len(files)}", flush=True)
    return rows


def save(rows, prefix, payload):
    if len({r['id'] for r in rows}) != len(rows):
        raise ValueError("Duplicate window ids")
    payload[prefix + "_x"] = np.stack([r['x'] for r in rows])
    payload[prefix + "_y"] = np.array([r['y'] for r in rows], dtype=np.int64)
    payload[prefix + "_ids"] = np.array([r['id'] for r in rows])
    payload[prefix + "_records"] = np.array([r['record'] for r in rows])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", choices=["ims", "cwru-load"], required=True)
    parser.add_argument("--cwru-dir", type=Path, default=Path("data/raw/cwru"))
    parser.add_argument("--ims-dir", type=Path)
    parser.add_argument("--window", type=int, default=20000)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.window < 100:
        raise ValueError("Unreasonably short window")
    cwru = cwru_rows(args.cwru_dir, args.window)
    if args.target == "ims":
        if not args.ims_dir:
            parser.error("--ims-dir is required for IMS")
        source, target = cwru, ims_rows(args.ims_dir)
    else:
        source = [r for r in cwru if r['load'] in (0, 1)]
        target = [r for r in cwru if r['load'] in (2, 3)]
    payload = {}
    save(source, "source", payload)
    save(target, "target", payload)
    payload["feature_names"] = np.array(FEATURE_NAMES)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **payload)
    args.out.with_suffix('.manifest.json').write_bytes((args.cwru_dir / 'manifest.json').read_bytes())
    meta = {"target": args.target, "cwru_window": args.window,
            "source_counts": np.bincount(payload['source_y'], minlength=2).tolist(),
            "target_counts": np.bincount(payload['target_y'], minlength=2).tolist(),
            "cwru_manifest_sha256": hashlib.sha256((args.cwru_dir / 'manifest.json').read_bytes()).hexdigest(),
            "feature_names": FEATURE_NAMES,
            "ims_labels": "MAD > 0.06 pseudo-labels (also an input feature)" if args.target == 'ims' else None,
            "deviations": ["Explicit 48k drive-end OR + all four healthy recordings; paper does not give file manifest.",
                           "Public file/window counts retained; no duplication to manufacture 1600/class.",
                           "CWRU load-transfer pilot is not CWRU-to-IMS." if args.target == 'cwru-load' else
                           "All available IMS windows preserved; experiment subsamples at most 300/class.",
                           "Window matches Table 2.3." if args.window == 20000 else
                           f"CWRU window {args.window} differs from the paper's 20000."]}
    if args.target == 'ims':
        archive_manifest = args.ims_dir.parent / 'manifest.json'
        if archive_manifest.exists():
            meta['ims_archive_manifest'] = json.loads(archive_manifest.read_text())
    args.out.with_suffix('.json').write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == '__main__':
    main()
