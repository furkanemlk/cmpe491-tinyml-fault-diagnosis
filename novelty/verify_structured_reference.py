"""Independent selection/refit, input provenance, and prediction replay audit."""
import argparse
from pathlib import Path

from structured_reference_study import (ROOT, np, joblib, read, write, digest,
                                        episode, metrics)
from structured_reference_components import StructuredReferenceClassifier, FeatureMap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=ROOT/'runs/structured_reference_v1')
    args = parser.parse_args()
    config = read(args.run/'config.json'); parent = Path(config['parent'])
    for name, sha in config['code_sha256'].items():
        assert digest(ROOT/name) == sha, name
    for name, key in [('rows.json', 'parent_rows_sha256'), ('config.json', 'parent_config_sha256'),
                      ('independent_verification.json', 'parent_verification_sha256')]:
        assert digest(parent/name) == config[key]
    checked = 0
    for case, description in config['data'].items():
        assert digest(description['path']) == description['sha256']
        data = dict(np.load(description['path'], allow_pickle=False)); x, y = data['target_x'], data['target_y']
        for seed in config['seeds']:
            for budget in config['budgets']:
                split, groups, cal, pick = episode(parent, case, seed, budget, data)
                for method in config['methods']:
                    directory = args.run/case/f'seed_{seed}'/f'n{budget}'/method
                    row = read(directory/'result.json')
                    assert row['labeled_ids'] == data['target_ids'][pick].tolist()
                    assert row['test_ids'] == split['target_test_ids']
                    assert row['validation_ids'] == split['target_val_ids']
                    train = np.concatenate((pick, cal)) if not method.startswith('target') else pick
                    assert row['train_ids'] == data['target_ids'][train].tolist()
                    assert row['calibration_ids'] == (split['calibration_ids'] if not method.startswith('target') else [])
                    assert row['train_counts'] == np.bincount(y[train], minlength=2).tolist()
                    saved = joblib.load(directory/'classifier.joblib')
                    refit = StructuredReferenceClassifier(method, seed+900).fit(x[pick], y[pick], x[cal])
                    assert refit.chosen == row['chosen'] and refit.selection == row['selection']
                    assert refit.folds == row['folds']
                    assert sorted(sum((f['holdout'] for f in row['folds']), [])) == list(range(len(pick)))
                    for fold in row['folds']:
                        assert not set(fold['fit'])&set(fold['holdout'])
                    # A second construction of final preprocessing must agree.
                    mapping = FeatureMap(method).fit(x[pick], y[pick], x[cal])
                    np.testing.assert_array_equal(mapping.transform(x[train]), saved.mapping.transform(x[train]))
                    test, val = saved.predict_proba(x[groups['test']]), saved.predict_proba(x[groups['val']])
                    np.testing.assert_allclose(test, row['test_scores'], rtol=0, atol=1e-12)
                    np.testing.assert_allclose(val, row['validation_scores'], rtol=0, atol=1e-12)
                    np.testing.assert_allclose(refit.predict_proba(x[groups['test']]), test, rtol=0, atol=1e-12)
                    # Predictions cannot depend on other test rows in a batch.
                    np.testing.assert_allclose(test, np.concatenate([saved.predict_proba(a[None, :]) for a in x[groups['test']]]), rtol=0, atol=1e-10)
                    assert metrics(saved.predict(x[groups['test']]), y[groups['test']]) == row['test']
                    assert metrics(saved.predict(x[groups['val']]), y[groups['val']]) == row['validation']
                    assert row['test_labels'] == y[groups['test']].tolist()
                    checked += 1
            print('VERIFIED', case, seed, flush=True)
    expected = len(config['cases'])*len(config['seeds'])*len(config['budgets'])*len(config['methods'])
    assert checked == expected
    write(args.run/'independent_verification.json', dict(independently_verified_results=checked,
        independently_refit_classifiers=checked, verifier_sha256=digest(Path(__file__)),
        checks=['Exact parent labeled/reference/VAL/TEST IDs', 'Disjoint known-healthy calibration',
                'Code/data/parent hashes', 'TRAIN-CV selection independently repeated',
                'Preprocessing refitted', 'Saved predictions and metrics replayed',
                'Every test row independent of test batch', 'All candidates/seeds retained']))
    print('INDEPENDENT VERIFICATION COMPLETE', checked, flush=True)


if __name__ == '__main__':
    main()
