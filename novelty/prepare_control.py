"""Independent-label CWRU load control, explicitly separate from paper20k IMS.

Nonoverlap2000-point windows. Source loads0/1, target2/3. No new downloads.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from prepare_data import cwru_rows
from study_components import block_partition


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=ROOT / 'data/processed/novelty_cwru_blocks_v2.npz')
    args = p.parse_args()
    if args.out.exists() or args.out.with_suffix('.json').exists():
        p.error('Choose a fresh output path')
    rows = block_partition(cwru_rows(ROOT / 'data/raw/cwru', 2000))
    payload = {}
    for domain in ('source', 'target'):
        group = [row for row in rows if row['domain'] == domain]
        payload[domain + '_x'] = np.stack([row['x'] for row in group])
        payload[domain + '_y'] = np.array([row['y'] for row in group])
        for name in ('id', 'record', 'phase'):
            payload[domain + '_' + ('ids' if name == 'id' else name)] = np.array([row[name] for row in group])
    np.savez_compressed(args.out, **payload)
    meta = dict(task='CWRU true-label held-out-load raw-block control, not paper replication', window=2000,
                source_loads=[0, 1], target_loads=[2, 3], boundary_gap_windows=2,
                target_calibration='First10% of each healthy target record; fault prefixes unused',
                labels='Official healthy versus outer-race record labels; not MAD threshold',
                source_manifest_sha256=hashlib.sha256((ROOT / 'data/raw/cwru/manifest.json').read_bytes()).hexdigest(),
                data_sha256=hashlib.sha256(args.out.read_bytes()).hexdigest(),
                counts={d: {phase: np.bincount(payload[d + '_y'][payload[d + '_phase'] == phase], minlength=2).tolist()
                            for phase in ('calibration', 'train', 'val', 'test')}
                        for d in ('source', 'target')})
    args.out.with_suffix('.json').write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == '__main__':
    main()
