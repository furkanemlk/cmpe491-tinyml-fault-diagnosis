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


def paper_source_rows(rows, healthy_policy="1797rpm"):
    """Section 2.3: H is healthy at 1797 rpm (0 HP); other loads are class L.

    Keep all available OR records. The exact fault-file manifest is not supplied
    by the paper, so this does not assert that the source dataset is identical.
    """
    if healthy_policy not in ("1797rpm", "all-loads"):
        raise ValueError(f"Unknown healthy policy: {healthy_policy}")
    return [r for r in rows if r["y"] == 1 or healthy_policy == "all-loads" or r["load"] == 0]


def cached_ims_rows(path):
    """Reuse already extracted IMS features without rereading all raw recordings."""
    meta = json.loads(path.with_suffix('.json').read_text())
    if meta.get('target') != 'ims':
        raise ValueError('Cached target must be the IMS experiment')
    with np.load(path, allow_pickle=False) as data:
        if data['feature_names'].tolist() != FEATURE_NAMES:
            raise ValueError('Cached feature order differs from Table 1')
        x, y, ids, records = (data['target_' + key] for key in ('x', 'y', 'ids', 'records'))
        if not np.isfinite(x).all() or not np.array_equal(y, (x[:, 2] > .06).astype(int)):
            raise ValueError('Invalid IMS features or MAD labels')
        if not all(s.startswith('IMS/test3/') and s.endswith('/channel3') for s in ids):
            raise ValueError('Expected IMS test 3 channel 3')
        return [dict(x=f, y=int(label), id=str(i), record=str(r))
                for f, label, i, r in zip(x, y, ids, records)]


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
    parser.add_argument("--reuse-ims-features", type=Path,
                        help="Reuse audited IMS features from an existing NPZ (never source features)")
    parser.add_argument("--cwru-healthy-policy", choices=["1797rpm", "all-loads"], default="1797rpm",
                        help="IMS source H definition: paper Section 2.3, or explicit legacy sensitivity")
    parser.add_argument("--window", type=int, default=20000)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if any(p.exists() for p in (args.out, args.out.with_suffix('.json'), args.out.with_suffix('.manifest.json'))):
        parser.error('Output exists; use a fresh name to preserve existing experiments.')
    if args.window < 100:
        raise ValueError("Unreasonably short window")
    cwru = cwru_rows(args.cwru_dir, args.window)
    if args.target == "ims":
        if bool(args.ims_dir) == bool(args.reuse_ims_features):
            parser.error('Supply exactly one of --ims-dir or --reuse-ims-features')
        source = paper_source_rows(cwru, args.cwru_healthy_policy)
        target = cached_ims_rows(args.reuse_ims_features) if args.reuse_ims_features else ims_rows(args.ims_dir)
    else:
        if args.reuse_ims_features:
            parser.error('--reuse-ims-features is only valid with --target ims')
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
            "cwru_healthy_policy": args.cwru_healthy_policy if args.target == 'ims' else 'load-transfer',
            "paper_source_windows_per_class": 1600,
            "source_counts": np.bincount(payload['source_y'], minlength=2).tolist(),
            "target_counts": np.bincount(payload['target_y'], minlength=2).tolist(),
            "cwru_manifest_sha256": hashlib.sha256((args.cwru_dir / 'manifest.json').read_bytes()).hexdigest(),
            "feature_names": FEATURE_NAMES,
            "ims_labels": "MAD > 0.06 pseudo-labels (also an input feature)" if args.target == 'ims' else None,
            "deviations": ["Explicit 48k drive-end OR manifest; paper does not give file manifest or source sensor channel.",
                           f"Healthy source policy: {args.cwru_healthy_policy} (paper Section 2.3 specifies 1797 rpm).",
                           "Public file/window counts retained; no duplication to manufacture 1600/class.",
                           "CWRU load-transfer pilot is not CWRU-to-IMS." if args.target == 'cwru-load' else
                           "All available IMS windows preserved; experiment subsamples at most 300/class.",
                           "Window matches Table 2.3." if args.window == 20000 else
                           f"CWRU window {args.window} differs from the paper's 20000."]}
    if args.target == 'ims' and args.ims_dir:
        archive_manifest = args.ims_dir.parent / 'manifest.json'
        if archive_manifest.exists():
            meta['ims_archive_manifest'] = json.loads(archive_manifest.read_text())
    if args.reuse_ims_features:
        meta['target_feature_cache'] = str(args.reuse_ims_features.resolve())
        meta['target_feature_cache_sha256'] = hashlib.sha256(args.reuse_ims_features.read_bytes()).hexdigest()
    args.out.with_suffix('.json').write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == '__main__':
    main()
