"""Independent checkpoint and split verification for framework_audit.py."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from bearing_tl.model import PaperCNN, configure_updates
from reproduce import sha256, adaptation_epochs
from framework_audit import VARIANTS, STRATEGIES


def verify(run):
    config = json.loads((run / 'config.json').read_text())
    data_path = Path(config['data_path'])
    assert sha256(data_path) == config['data_sha256']
    for path, expected in config['code_sha256'].items():
        assert sha256(ROOT / path) == expected
    data = dict(np.load(data_path, allow_pickle=False))
    maps = {d: {v:i for i,v in enumerate(data[d + '_ids'])} for d in ('source', 'target')}
    checked = 0
    canonical = {}
    for seed in config['seeds']:
        for loss, optimizer in VARIANTS:
            trial = run / f'{loss}__{optimizer}' / f'seed_{seed}'
            split = json.loads((trial / 'splits.json').read_text())
            for domain in ('source', 'target'):
                groups = [split[domain + '_' + name + '_ids'] for name in ('train', 'val', 'test')]
                flat = sum(groups, [])
                assert len(flat) == len(set(flat))
                ids = tuple(tuple(g) for g in groups)
                key = seed, domain
                if key in canonical:
                    assert ids == canonical[key]
                else:
                    canonical[key] = ids
                idx = [maps[domain][v] for v in groups[0]]
                scaler = StandardScaler().fit(data[domain + '_x'][idx])
                record = split[domain + '_scaler']
                assert record['n_fit'] == len(idx)
                np.testing.assert_allclose(scaler.mean_, record['mean'], rtol=0, atol=0)
                np.testing.assert_allclose(scaler.scale_, record['scale'], rtol=0, atol=0)
            source = torch.load(trial / 'source.pt', weights_only=True)
            test_indices = [maps['target'][v] for v in split['target_test_ids']]
            y = data['target_y'][test_indices]
            for strategy in STRATEGIES:
                row = json.loads((trial / f'{strategy}.json').read_text())
                model = configure_updates(PaperCNN(), strategy)
                model.load_state_dict(torch.load(trial / f'{strategy}.pt', weights_only=True))
                model.eval()
                scaler = split['source_scaler' if strategy == 'none' else 'target_scaler']
                x = (data['target_x'][test_indices] - np.array(scaler['mean'])) / np.array(scaler['scale'])
                with torch.no_grad():
                    probabilities = model(torch.tensor(x, dtype=torch.float32)).softmax(1).numpy()
                np.testing.assert_allclose(probabilities, row['test_probabilities'], rtol=0, atol=1e-6)
                assert row['test_labels'] == y.tolist()
                assert np.isclose(np.mean(probabilities.argmax(1) == y), row['test']['accuracy'])
                assert row['epochs'] == len(row['history']) == adaptation_epochs(strategy)
                for name, parameter in model.named_parameters():
                    if not parameter.requires_grad:
                        assert torch.equal(parameter, source[name])
                checked += 1
    result = dict(verified_models=checked, seeds=len(config['seeds']), variants=len(VARIANTS),
                  checks=['Data/code hashes match', 'Disjoint within-run splits',
                          'Same data split across four training variants', 'Scalers fit train only',
                          'Checkpoint probabilities and accuracy reproduced',
                          'Frozen parameters equal source weights', 'Fixed 100/300 epoch schedule'],
                  exact_paper_replication=False)
    (run / 'verification.json').write_text(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,default=ROOT/'runs/framework_audit_v1')
    args=p.parse_args()
    print(json.dumps(verify(args.run),indent=2))
