"""Paired novelty v2: native TensorFlow baselines and train-only ridge heads.

IMS reuses the verified native source checkpoints AND exact target test splits.
CWRU is a separate true-label, held-out-load raw-block control. All predefined
variants are reported; no best-test variant, seed or checkpoint selection.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
os.environ.setdefault('KERAS_HOME', str(ROOT / '.cache/keras'))
sys.path.insert(0, str(ROOT / 'baseline'))
import numpy as np
import tensorflow as tf
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler
from tensorflow_audit import model, fit, variables_for
from study_components import (RidgeHead, LAMBDAS, scaler_record, apply_transform,
                              target_transform, ims_calibration, pick_budget, phase_splits)

SEEDS = (511, 522, 533, 544, 555, 566, 577, 588, 599, 610)
BUDGETS = (10, 150)
# name, scaler fit scope, classifier, parameter update strategy.
METHODS = (
    ('none_source', 'source', 'cnn', 'none'),
    ('conv_wb_target', 'target', 'cnn', 'conv_wb'),
    ('conv_bias_target', 'target', 'cnn', 'conv_bias'),
    ('dense_wb_target', 'target', 'cnn', 'dense_wb'),
    ('dense_bias_target', 'target', 'cnn', 'dense_bias'),
    ('srk_conv_wb', 'srk', 'cnn', 'conv_wb'),
    ('srk_log_conv_wb', 'srk-log', 'cnn', 'conv_wb'),
    ('source_ridge', 'source', 'ridge', 'frozen'),
    ('target_ridge', 'target', 'ridge', 'frozen'),
    ('srk_ridge', 'srk', 'ridge', 'frozen'),
    ('srk_log_ridge', 'srk-log', 'ridge', 'frozen'),
    ('target_ridge_raw', 'target', 'raw-ridge', 'none'),
    ('srk_log_ridge_raw', 'srk-log', 'raw-ridge', 'none'),
    ('srk_log_ridge_random', 'srk-log', 'ridge', 'random-frozen'),
    ('target_scratch', 'target', 'cnn', 'scratch'),
)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))


def scores(prediction, labels):
    tn, fp, fn, tp = confusion_matrix(labels, prediction, labels=[0, 1]).ravel()
    return dict(accuracy=float(np.mean(prediction == labels)),
                f1_fault=float(f1_score(labels, prediction, zero_division=0)),
                recall_fault=float(tp / max(1, tp + fn)), false_alarm=float(fp / max(1, tn + fp)),
                confusion_matrix=[[int(tn), int(fp)], [int(fn), int(tp)]])


def source_and_split(data, dataset, seed, out, reference):
    sx, sy = data['source_x'], data['source_y']
    trial = out / dataset / f'seed_{seed}'
    trial.mkdir(parents=True)
    if dataset == 'ims':
        old = reference / f'seed_{seed}'
        previous = json.loads((old / 'splits.json').read_text())
        groups = {}
        for domain in ('source', 'target'):
            lookup = {identity: i for i, identity in enumerate(data[domain + '_ids'])}
            for group in ('train', 'val', 'test'):
                key = domain + '_' + group + '_ids'
                groups[key] = np.array([lookup[i] for i in previous[key]])
        source_scaler = previous['source_scaler']
        calibration = ims_calibration(data, previous)
        shutil.copyfile(old / 'source.weights.h5', trial / 'source.weights.h5')
        source_history = previous['source_history']
    else:
        st, sv, se = phase_splits(data, 'source', seed, (300, 60, 90))
        tt, tv, te = phase_splits(data, 'target', seed + 1000, (150, 60, 90))
        groups = dict(zip(('source_train_ids', 'source_val_ids', 'source_test_ids',
                           'target_train_ids', 'target_val_ids', 'target_test_ids'), (st, sv, se, tt, tv, te)))
        source_scaler = scaler_record(StandardScaler().fit(sx[st]))
        calibration = np.flatnonzero(data['target_phase'] == 'calibration')
        tf.keras.utils.set_random_seed(seed)
        net = model()
        source_history = fit(net, net.trainable_variables,
                             apply_transform(sx[st], source_scaler).astype('float32'), sy[st], 100, seed)
        net.save_weights(trial / 'source.weights.h5')
    split = {key: data[key.split('_')[0] + '_ids'][indices].tolist() for key, indices in groups.items()}
    split.update(source_scaler=source_scaler, calibration_ids=data['target_ids'][calibration].tolist(),
                 calibration_count=len(calibration), source_history=source_history,
                 source_train_counts=np.bincount(sy[groups['source_train_ids']], minlength=2).tolist(),
                 source_sha256=digest(trial / 'source.weights.h5'))
    target_sets = [set(split['target_' + p + '_ids']) for p in ('train', 'val', 'test')]
    assert not (target_sets[0] & target_sets[1] or target_sets[0] & target_sets[2] or target_sets[1] & target_sets[2])
    assert not set(split['calibration_ids']) & set.union(*target_sets)
    assert np.all(data['target_y'][calibration] == 0)
    write(trial / 'splits.json', split)
    net = model()
    net.load_weights(trial / 'source.weights.h5')
    return trial, split, groups, calibration, net.get_weights()


def run_method(data, trial, split, groups, calibration, source_weights, seed, budget, specification):
    name, scale_kind, classifier, strategy = specification
    tx, ty = data['target_x'], data['target_y']
    pick = pick_budget(groups['target_train_ids'], ty, budget, seed)
    validation, test = groups['target_val_ids'], groups['target_test_ids']
    directory = trial / f'n{budget}' / name
    directory.mkdir(parents=True)
    tf.keras.utils.set_random_seed(seed + 100)
    started = time.perf_counter()
    record = target_transform(scale_kind, tx, pick, calibration, split['source_scaler'])
    transform = lambda x: apply_transform(x, record, signed_log=scale_kind == 'srk-log').astype('float32')
    x_train = transform(tx[pick])
    net = None if classifier == 'raw-ridge' else model()
    if net is not None and strategy not in ('scratch', 'random-frozen'):
        net.set_weights(source_weights)
    encoder_initial = [] if net is None else [w.copy() for w in net.get_weights()]
    epochs, head = 0, None
    selection = []
    if classifier == 'cnn':
        parameters = net.trainable_variables if strategy == 'scratch' else variables_for(net, strategy)
        epochs = 0 if strategy == 'none' else (300 if strategy.endswith('bias') else 100)
        history = fit(net, parameters, x_train, ty[pick], epochs, seed + 200) if epochs else []
        seconds = time.perf_counter() - started
        frozen = {id(v) for v in parameters}
        for variable, original in zip(net.weights, encoder_initial):
            if id(variable) not in frozen and not np.array_equal(variable.numpy(), original):
                raise AssertionError('A frozen parameter changed')
        test_scores = net(transform(tx[test]), training=False).numpy()
        val_scores = net(transform(tx[validation]), training=False).numpy()
        learned_parameters = sum(int(np.prod(v.shape)) for v in parameters)
    else:
        if classifier == 'raw-ridge':
            embedding = lambda x: x.astype(np.float64)
        else:
            encoder = tf.keras.Model(net.inputs[0], net.get_layer('fc1').output)
            encoder.trainable = False
            embedding = lambda x: encoder(x, training=False).numpy().astype(np.float64)
        head = RidgeHead().fit(embedding(x_train), ty[pick])
        seconds = time.perf_counter() - started
        test_scores = head.scores(embedding(transform(tx[test])))
        val_scores = head.scores(embedding(transform(tx[validation])))
        for variable, original in zip([] if net is None else net.weights, encoder_initial):
            assert np.array_equal(variable.numpy(), original)
        learned_parameters = int(head.weights.size)
        history, selection = [], head.selection
        np.savez(directory / 'head.npz', weights=head.weights, lam=head.lam)
    row = dict(dataset=trial.parent.name, seed=seed, per_class=budget, method=name, scale_kind=scale_kind, classifier=classifier,
               strategy=strategy, epochs=epochs, scaler=record,
               train_ids=data['target_ids'][pick].tolist(), trainable_parameters=learned_parameters,
               calibration_count=len(calibration) if scale_kind.startswith('srk') else 0,
               adaptation_setup_seconds=seconds,
               time_scope='Model construction, input scaler fit/transform, graph tracing, feature extraction, and training/LOO selection; source training and held-out prediction excluded',
               persistent_head_bytes=0 if head is None else int(head.weights.nbytes),
               scaler_bytes=20 * 8, memory_scope='Persisted float64 head/scaler arrays only; not peak training RAM or device measurement',
               ridge_lambda=None if head is None else head.lam, ridge_selection=selection,
               test=scores(test_scores.argmax(1), ty[test]), validation=scores(val_scores.argmax(1), ty[validation]),
               test_labels=ty[test].tolist(), test_scores=test_scores.tolist(), validation_scores=val_scores.tolist(), history=history,
               encoder_origin='none' if net is None else ('random' if strategy in ('scratch', 'random-frozen') else 'shared-pretrained-source'))
    if net is not None:
        net.save_weights(directory / 'model.weights.h5')
    write(directory / 'result.json', row)
    return row


def summarise(rows):
    output = []
    for dataset, budget, name in dict.fromkeys((r['dataset'], r['per_class'], r['method']) for r in rows):
        group = [r for r in rows if (r['dataset'], r['per_class'], r['method']) == (dataset, budget, name)]
        record = dict(dataset=dataset, per_class=budget, method=name, runs=len(group))
        for metric in ('accuracy', 'f1_fault', 'recall_fault', 'false_alarm'):
            values = np.array([r['test'][metric] * 100 for r in group])
            record[metric + '_mean'] = float(values.mean())
            record[metric + '_sd'] = float(values.std(ddof=1)) if len(values) > 1 else 0.
        record.update(adaptation_setup_ms_median=float(np.median([r['adaptation_setup_seconds'] * 1000 for r in group])),
                      trainable_parameters=group[0]['trainable_parameters'],
                      persistent_head_bytes=group[0]['persistent_head_bytes'],
                      calibration_count_range=[min(r['calibration_count'] for r in group), max(r['calibration_count'] for r in group)])
        output.append(record)
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=ROOT / 'runs/novelty_paired_v2')
    p.add_argument('--seeds', default=','.join(map(str, SEEDS)))
    args = p.parse_args()
    if args.out.exists():
        p.error('Choose a fresh output path; historical results are never overwritten')
    seeds = [int(v) for v in args.seeds.split(',')]
    if len(set(seeds)) != len(seeds):
        p.error('Duplicate seeds')
    ims_path = ROOT / 'data/processed/cwru_ims_paper_v2.npz'
    control_path = ROOT / 'data/processed/novelty_cwru_blocks_v2.npz'
    reference = ROOT / 'runs/tensorflow_audit_v1'
    previous = json.loads((reference / 'config.json').read_text())
    if digest(ims_path) != previous['data_sha256']:
        p.error('IMS dataset differs from the verified native baseline')
    args.out.mkdir(parents=True)
    code = [Path(__file__), ROOT / 'novelty/study_components.py', ROOT / 'novelty/prepare_control.py', ROOT / 'baseline/tensorflow_audit.py']
    config = dict(created_date='2026-10-21', seeds=seeds, budgets=BUDGETS, methods=METHODS, lambdas=LAMBDAS,
                  data={name: dict(path=str(path), sha256=digest(path)) for name, path in [('ims', ims_path), ('cwru', control_path)]},
                  code_sha256={str(path.relative_to(ROOT)): digest(path) for path in code},
                  baseline_reference=str(reference), tensorflow=tf.__version__, keras=tf.keras.__version__,
                  selection='All methods reported; Ridge lambda by training-only analytic LOO, no test-based selection',
                  primary_candidate='srk_log_ridge; predeclared from historical prototype, not selected in this new test',
                  primary_controls=['conv_wb_target', 'conv_bias_target', 'target_ridge', 'srk_log_conv_wb', 'target_scratch'],
                  prior_test_exposure='IMS benchmark and prototypes already inspected; this is exploratory evaluation, not an untouched independent test',
                  ims_limitations=['Source6+6 train not authors800+800', 'MAD feature also defines label',
                                   'Random split is not prospective; 24h calibration is extra known-healthy data'],
                  cwru_limitations=['Same CWRU rig; load transfer is not a new machine',
                                    '2000-point windows deviate from paper20000', 'Separated within-record raw blocks do not create independent machines'],
                  temporal_ims='Not called strict future test: after10 labeled faulty windows only1 healthy observation remains; balanced prospective comparison is not feasible',
                  no_device_or_peak_ram_claim=True)
    write(args.out / 'config.json', config)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.experimental.enable_op_determinism()
    rows = []
    baseline_matches = 0
    for dataset, path in [('ims', ims_path), ('cwru', control_path)]:
        data = dict(np.load(path, allow_pickle=False))
        for seed in seeds:
            tf.keras.backend.clear_session()
            tf.keras.utils.set_random_seed(seed)
            trial, split, groups, calibration, source_weights = source_and_split(data, dataset, seed, args.out, reference)
            for budget in BUDGETS:
                for specification in METHODS:
                    row = run_method(data, trial, split, groups, calibration, source_weights, seed, budget, specification)
                    row['dataset'] = dataset
                    if dataset == 'ims' and budget == 150 and row['method'] in ('none_source', 'conv_wb_target', 'conv_bias_target', 'dense_wb_target', 'dense_bias_target'):
                        strategy = row['strategy']
                        expected = json.loads((reference / f'seed_{seed}' / f'{strategy}.json').read_text())
                        np.testing.assert_allclose(row['test_scores'], expected['test_probabilities'], atol=1e-6, rtol=0)
                        baseline_matches += 1
                    rows.append(row)
                print(f'{dataset} seed={seed} n/class={budget}: ' + ', '.join(
                    f"{r['method']}={100*r['test']['accuracy']:.2f}" for r in rows
                    if (r['dataset'], r['seed'], r['per_class']) == (dataset, seed, budget)), flush=True)
                write(args.out / 'rows.json', rows)
    write(args.out / 'summary.json', summarise(rows))
    write(args.out / 'baseline_match.json', dict(matched_native_baseline_models=baseline_matches, tolerance=1e-6))
    print(f'Completed: {len(rows)} paired results; native baseline matched {baseline_matches}', flush=True)


if __name__ == '__main__':
    main()
