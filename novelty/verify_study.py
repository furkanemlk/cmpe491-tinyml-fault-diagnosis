"""Recompute every paired result from held-out arrays and saved checkpoints."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'baseline'))
from paired_study import digest, write, scores, METHODS
from tensorflow_audit import model, variables_for
from study_components import (RidgeHead, target_transform, apply_transform,
                              ims_calibration, pick_budget, scaler_record)
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import StandardScaler


def check_raw_gaps(data):
    for domain in ('source', 'target'):
        identities, phases = data[domain + '_ids'], data[domain + '_phase']
        records = set(data[domain + '_record'])
        for record in records:
            order = []
            for phase in ('calibration', 'train', 'val', 'test'):
                indices = [i for i, (identity, p) in enumerate(zip(identities, phases))
                           if identity.split('/')[1] == record and p == phase]
                if indices:
                    intervals = [tuple(map(int, identities[i].split('/')[-1].split(':'))) for i in indices]
                    order.append((min(s for s, e in intervals), max(e for s, e in intervals)))
            for before, after in zip(order, order[1:]):
                assert before[1] + 4000 <= after[0], (domain, record, before, after)
    assert not set(data['source_record']) & set(data['target_record'])


def verify(run):
    config = json.loads((run / 'config.json').read_text())
    for file, expected in config['code_sha256'].items():
        assert digest(ROOT / file) == expected
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.keras.utils.set_random_seed(123)
    verified, heads, baseline_matches = 0, 0, 0
    calibration_counts = {}
    for dataset, description in config['data'].items():
        assert digest(description['path']) == description['sha256']
        data = dict(np.load(description['path'], allow_pickle=False))
        if dataset == 'cwru':
            check_raw_gaps(data)
        else:
            np.testing.assert_array_equal(data['target_y'], (data['target_x'][:, 2] > .06).astype(int))
        lookup = {d: {identity: i for i, identity in enumerate(data[d + '_ids'])} for d in ('source', 'target')}
        calibration_counts[dataset] = []
        for seed in config['seeds']:
            trial = run / dataset / f'seed_{seed}'
            split = json.loads((trial / 'splits.json').read_text())
            assert digest(trial / 'source.weights.h5') == split['source_sha256']
            indices = {}
            for domain in ('source', 'target'):
                groups = []
                for phase in ('train', 'val', 'test'):
                    ids = split[domain + '_' + phase + '_ids']
                    indices[domain + '_' + phase] = np.array([lookup[domain][i] for i in ids])
                    groups += ids
                    if dataset == 'cwru':
                        assert np.all(data[domain + '_phase'][indices[domain + '_' + phase]] == phase)
                assert len(groups) == len(set(groups))
            source_scaler = scaler_record(StandardScaler().fit(data['source_x'][indices['source_train']]))
            for key in ('mean', 'scale', 'n_fit'):
                np.testing.assert_allclose(source_scaler[key], split['source_scaler'][key], atol=0, rtol=0)
            calibration = np.array([lookup['target'][i] for i in split['calibration_ids']])
            assert set(calibration).isdisjoint(set(np.concatenate([indices['target_' + phase] for phase in ('train', 'val', 'test')])))
            assert np.all(data['target_y'][calibration] == 0)
            expected_cal = ims_calibration(data, split) if dataset == 'ims' else np.flatnonzero(data['target_phase'] == 'calibration')
            np.testing.assert_array_equal(calibration, expected_cal)
            calibration_counts[dataset].append(len(calibration))
            source = model()
            source.load_weights(trial / 'source.weights.h5')
            original = source.get_weights()
            if dataset == 'ims':
                assert digest(trial / 'source.weights.h5') == digest(Path(config['baseline_reference']) / f'seed_{seed}' / 'source.weights.h5')
            for budget in config['budgets']:
                expected_pick = pick_budget(indices['target_train'], data['target_y'], budget, seed)
                for name, scale_kind, classifier, strategy in METHODS:
                    directory = trial / f'n{budget}' / name
                    row = json.loads((directory / 'result.json').read_text())
                    pick = np.array([lookup['target'][i] for i in row['train_ids']])
                    np.testing.assert_array_equal(pick, expected_pick)
                    assert np.bincount(data['target_y'][pick]).tolist() == [budget, budget]
                    record = target_transform(scale_kind, data['target_x'], pick, calibration, source_scaler)
                    for key in ('mean', 'scale', 'n_fit'):
                        np.testing.assert_allclose(record[key], row['scaler'][key], rtol=0, atol=0)
                    transform = lambda x: apply_transform(x, record, scale_kind == 'srk-log').astype('float32')
                    test, validation = indices['target_test'], indices['target_val']
                    net = None
                    if classifier != 'raw-ridge':
                        net = model()
                        net.load_weights(directory / 'model.weights.h5')
                    if classifier == 'cnn':
                        test_scores = net(transform(data['target_x'][test]), training=False).numpy()
                        val_scores = net(transform(data['target_x'][validation]), training=False).numpy()
                        expected_epochs = 0 if strategy == 'none' else (300 if strategy.endswith('bias') else 100)
                        assert row['epochs'] == len(row['history']) == expected_epochs
                        if strategy != 'scratch':
                            trainable = {id(p) for p in variables_for(net, strategy)}
                            for parameter, before in zip(net.weights, original):
                                if id(parameter) not in trainable:
                                    np.testing.assert_array_equal(parameter.numpy(), before)
                    else:
                        if classifier == 'raw-ridge':
                            embedding = lambda x: x.astype(np.float64)
                        else:
                            encoder = tf.keras.Model(net.inputs[0], net.get_layer('fc1').output)
                            embedding = lambda x: encoder(x, training=False).numpy().astype(np.float64)
                            if strategy == 'frozen':
                                for after, before in zip(net.get_weights(), original):
                                    np.testing.assert_array_equal(after, before)
                            else:
                                tf.keras.utils.set_random_seed(seed + 100)
                                random_model = model()
                                for after, before in zip(net.get_weights(), random_model.get_weights()):
                                    np.testing.assert_array_equal(after, before)
                        fitted = RidgeHead().fit(embedding(transform(data['target_x'][pick])), data['target_y'][pick])
                        saved = dict(np.load(directory / 'head.npz', allow_pickle=False))
                        np.testing.assert_allclose(saved['weights'], fitted.weights, atol=1e-8, rtol=1e-8)
                        assert float(saved['lam']) == fitted.lam == row['ridge_lambda']
                        np.testing.assert_allclose([[r['loo_error'], r['loo_mse']] for r in fitted.selection],
                                                   [[r['loo_error'], r['loo_mse']] for r in row['ridge_selection']], atol=1e-8, rtol=1e-8)
                        assert row['persistent_head_bytes'] == fitted.weights.nbytes
                        test_scores = fitted.scores(embedding(transform(data['target_x'][test])))
                        val_scores = fitted.scores(embedding(transform(data['target_x'][validation])))
                        assert row['epochs'] == len(row['history']) == 0
                        heads += 1
                    np.testing.assert_allclose(test_scores, row['test_scores'], atol=1e-6, rtol=1e-7)
                    np.testing.assert_allclose(val_scores, row['validation_scores'], atol=1e-6, rtol=1e-7)
                    np.testing.assert_array_equal(row['test_labels'], data['target_y'][test])
                    recomputed = scores(test_scores.argmax(1), data['target_y'][test])
                    for metric in ('accuracy', 'f1_fault', 'recall_fault', 'false_alarm'):
                        assert np.isclose(recomputed[metric], row['test'][metric])
                    if dataset == 'ims' and budget == 150 and name in ('none_source', 'conv_wb_target', 'conv_bias_target', 'dense_wb_target', 'dense_bias_target'):
                        old = json.loads((Path(config['baseline_reference']) / f'seed_{seed}' / f'{strategy}.json').read_text())
                        np.testing.assert_allclose(test_scores, old['test_probabilities'], atol=1e-6, rtol=0)
                        baseline_matches += 1
                    assert row['adaptation_setup_seconds'] > 0
                    verified += 1
    result = dict(verified_results=verified, refitted_ridge_heads=heads, matched_native_baselines=baseline_matches,
                  calibration_counts=calibration_counts, checks=['Code/data hashes', 'Disjoint calibration/train/validation/test',
                  'Scalers fit actual training or healthy reference only', 'Native baseline source checkpoints reused',
                  'CWRU true-label raw-block gaps and separated load records', 'Ridge lambda reselected using training rows only',
                  'Saved weights and heads reproduce predictions and metrics', 'Frozen weights unchanged',
                  'Correct100/300 epoch schedule'], exact_author_replication=False, independent_machine_test=False)
    write(run / 'verification.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=ROOT / 'runs/novelty_paired_v2')
    args = parser.parse_args()
    print(json.dumps(verify(args.run), indent=2))
