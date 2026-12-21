"""Healthy-reference scaler under the published CWRU to IMS protocol.

Reuses the de20k_all/random replication (runs/sampling_audit_v1): its source
checkpoints, target splits and training loop. Only the target scaler and the
learning rate change. Protocol: novelty/PUBLISHED_PROTOCOL_SCALER.md.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
os.environ.setdefault('KERAS_HOME', str(ROOT / '.cache/keras'))
sys.path.insert(0, str(ROOT / 'baseline'))
sys.path.insert(0, str(ROOT / 'novelty'))
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from tensorflow_audit import model, variables_for
from reference_robustness_components import robust_calibration
from paired_study import scores

PARENT = ROOT / 'runs/sampling_audit_v1'
SOURCE, POLICY = 'de20k_all', 'random'
SEEDS = (511, 522, 533, 544, 555, 566, 577, 588, 599, 610)
REFERENCES = ('random141', 'earliest141')
N_REF = 141
RATES = (.001, .1)
BIAS_EPOCHS, WB_EPOCHS = 300, 100
OUT = ROOT / 'runs/published_protocol_scaler_v1'
PROTOCOL = ROOT / 'novelty/PUBLISHED_PROTOCOL_SCALER.md'
DATA = ROOT / 'data/processed/cwru_ims_paper_v2.npz'
BASELINE = 'conv_bias_target_labeled_lr0.001'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False))


def setup():
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.experimental.enable_op_determinism()
    tf.get_logger().setLevel('ERROR')


def fit(net, variables, x, labels, epochs, seed, lr):
    """Same loop as baseline/tensorflow_audit.fit with a learning-rate argument."""
    loss_fn = tf.keras.losses.BinaryCrossentropy()
    optimizer = tf.keras.optimizers.Adam(lr, epsilon=1e-7)
    optimizer.build(variables)

    @tf.function(input_signature=[tf.TensorSpec([None, 10], tf.float32), tf.TensorSpec([None, 2], tf.float32)])
    def step(bx, by):
        with tf.GradientTape() as tape:
            loss = loss_fn(by, net(bx, training=True))
        gradients = tape.gradient(loss, variables)
        optimizer.apply_gradients(zip(gradients, variables))
        return loss

    rng = np.random.default_rng(seed)
    y = np.eye(2, dtype='float32')[labels]
    history = []
    for _ in range(epochs):
        order = rng.permutation(len(x))
        total = 0.
        for start in range(0, len(order), 128):
            batch = order[start:start + 128]
            loss = float(step(x[batch], y[batch]))
            if not np.isfinite(loss):
                raise FloatingPointError('Non-finite TF loss')
            total += loss * len(batch)
        history.append(total / len(x))
    return history


def stump(train_x, train_y, test_x):
    """Best single-feature threshold on labeled TRAIN; ceiling control, not a method."""
    best = None
    for j in range(train_x.shape[1]):
        order = np.sort(train_x[:, j])
        for t in (order[:-1] + order[1:]) / 2:
            for sign in (1, -1):
                acc = np.mean((sign * (train_x[:, j] - t) > 0) == (train_y == 1))
                if best is None or acc > best[0]:
                    best = (acc, j, float(t), sign)
    acc, j, t, sign = best
    return (sign * (test_x[:, j] - t) > 0).astype(int), dict(feature=int(j), threshold=t, sign=sign, train_accuracy=float(acc))


def scaler_for(kind, labeled, reference):
    if kind == 'target':
        s = StandardScaler().fit(labeled)
        return dict(kind='target', center=s.mean_.tolist(), scale=s.scale_.tolist(), n_fit=len(labeled))
    if kind == 'healthy':
        return dict(kind='healthy', center=reference.mean(0).tolist(), scale=reference.std(0).tolist(), n_fit=len(reference))
    r = robust_calibration(labeled, reference)
    return dict(kind='robust', center=r['center'], scale=r['scale'], fallback_level=r['fallback_level'], n_fit=len(reference))


def transform(x, record):
    return ((np.asarray(x) - np.asarray(record['center'])) / np.asarray(record['scale'])).astype('float32')


def load_episode(seed, data):
    folder = PARENT / SOURCE / f'seed_{seed}' / POLICY
    split = json.loads((folder / 'splits.json').read_text())
    lookup = {v: i for i, v in enumerate(data['target_ids'])}
    groups = {k: np.asarray([lookup[v] for v in split['target_ids'][k]]) for k in ('train', 'val', 'test')}
    used = set(np.concatenate(list(groups.values())).tolist())
    pool = np.asarray([i for i in range(len(data['target_y'])) if data['target_y'][i] == 0 and i not in used])
    references = dict(random141=np.sort(np.random.default_rng(seed + 3000).choice(pool, N_REF, replace=False)),
                      earliest141=pool[:N_REF])
    return folder, split, groups, references


def arms():
    out = []
    for lr in RATES:
        out.append(('conv_bias', 'target', 'labeled', lr, BIAS_EPOCHS))
        for kind in ('healthy', 'robust'):
            for ref in REFERENCES:
                out.append(('conv_bias', kind, ref, lr, BIAS_EPOCHS))
    out.append(('conv_wb', 'target', 'labeled', .001, WB_EPOCHS))
    out.append(('conv_wb', 'healthy', 'random141', .001, WB_EPOCHS))
    return out


def name_of(strategy, kind, ref, lr):
    return f'{strategy}_{kind}_{ref}_lr{lr:g}'


def run(out):
    if out.exists():
        raise SystemExit('Choose a fresh output path')
    out.mkdir(parents=True)
    setup()
    data = dict(np.load(DATA, allow_pickle=False))
    parent_config = json.loads((PARENT / 'config.json').read_text())
    assert parent_config['target_data_sha256'] == digest(DATA)
    config = dict(date='2026-11-11', protocol_sha256=digest(PROTOCOL), parent=str(PARENT.relative_to(ROOT)),
                  parent_config_sha256=digest(PARENT / 'config.json'), parent_rows_sha256=digest(PARENT / 'rows.json'),
                  source=SOURCE, target_policy=POLICY, seeds=SEEDS, references=REFERENCES, reference_n=N_REF,
                  rates=RATES, bias_epochs=BIAS_EPOCHS, wb_epochs=WB_EPOCHS, arms=[name_of(*a[:4]) for a in arms()],
                  baseline_arm=BASELINE, data_sha256=digest(DATA),
                  code_sha256={str(p.relative_to(ROOT)): digest(p) for p in
                               (Path(__file__), ROOT / 'baseline/tensorflow_audit.py', ROOT / 'novelty/reference_robustness_components.py')},
                  tensorflow=tf.__version__, keras=tf.keras.__version__, selection='None; every arm reported',
                  exact_author_replication=False, prior_benchmark_exposure=True)
    write(out / 'config.json', config)
    rows = []
    x, y = data['target_x'], data['target_y']
    for seed in SEEDS:
        tf.keras.backend.clear_session()
        folder, split, groups, references = load_episode(seed, data)
        tt, tv, te = (groups[k] for k in ('train', 'val', 'test'))
        stored_target = split['target_scaler']
        own = scaler_for('target', x[tt], None)
        np.testing.assert_allclose(own['center'], stored_target['mean'], rtol=0, atol=0)
        np.testing.assert_allclose(own['scale'], stored_target['scale'], rtol=0, atol=0)
        trial = out / f'seed_{seed}'
        trial.mkdir()
        pred, info = stump(x[tt], y[tt], x[te])
        episode = dict(seed=seed, parent_folder=str(folder.relative_to(ROOT)), source_weights_sha256=digest(folder.parent / 'source.weights.h5'),
                       target_ids={k: data['target_ids'][v].tolist() for k, v in groups.items()},
                       reference_ids={k: data['target_ids'][v].tolist() for k, v in references.items()},
                       stump=dict(info, test=scores(pred, y[te])))
        write(trial / 'episode.json', episode)
        source = model()
        source.load_weights(folder.parent / 'source.weights.h5')
        source_weights = [w.copy() for w in source.get_weights()]
        for strategy, kind, ref, lr, epochs in arms():
            name = name_of(strategy, kind, ref, lr)
            reference = x[references[ref]] if ref != 'labeled' else None
            record = scaler_for(kind, x[tt], reference)
            tf.keras.utils.set_random_seed(seed + 100)
            net = model()
            net.set_weights(source_weights)
            parameters = variables_for(net, strategy)
            start = time.perf_counter()
            history = fit(net, parameters, transform(x[tt], record), y[tt], epochs, seed + 200, lr)
            elapsed = time.perf_counter() - start
            probabilities = net(transform(x[te], record), training=False).numpy()
            val = net(transform(x[tv], record), training=False).numpy()
            net.save_weights(trial / f'{name}.weights.h5')
            row = dict(seed=seed, arm=name, strategy=strategy, scaler=kind, reference=ref, learning_rate=lr, epochs=epochs,
                       scaler_record=record, trainable=int(sum(int(np.prod(v.shape)) for v in parameters)), seconds=elapsed,
                       test=scores(probabilities.argmax(1), y[te]), validation=scores(val.argmax(1), y[tv]),
                       test_labels=y[te].tolist(), test_probabilities=probabilities.tolist(), history=history)
            write(trial / f'{name}.json', row)
            rows.append(row)
            print(f'seed {seed} {name}: {100 * row["test"]["accuracy"]:.2f}', flush=True)
        write(out / 'rows.json', rows)
    write(out / 'summary.json', summarize(rows, out))


def summarize(rows, out):
    base = {r['seed']: r['test']['accuracy'] for r in rows if r['arm'] == BASELINE}
    summary = []
    for arm in dict.fromkeys(r['arm'] for r in rows):
        group = sorted((r for r in rows if r['arm'] == arm), key=lambda r: r['seed'])
        acc = np.array([100 * r['test']['accuracy'] for r in group])
        delta = np.array([100 * (r['test']['accuracy'] - base[r['seed']]) for r in group])
        summary.append(dict(arm=arm, strategy=group[0]['strategy'], scaler=group[0]['scaler'], reference=group[0]['reference'],
                            learning_rate=group[0]['learning_rate'], epochs=group[0]['epochs'], trainable=group[0]['trainable'], runs=len(group),
                            accuracy_mean=float(acc.mean()), accuracy_sd=float(acc.std(ddof=1)),
                            recall_fault_mean=float(np.mean([100 * r['test']['recall_fault'] for r in group])),
                            false_alarm_mean=float(np.mean([100 * r['test']['false_alarm'] for r in group])),
                            validation_mean=float(np.mean([100 * r['validation']['accuracy'] for r in group])),
                            paired_delta_pp_mean=float(delta.mean()), paired_delta_pp_sd=float(delta.std(ddof=1)),
                            better_seeds=int((delta > 0).sum()), equal_seeds=int((delta == 0).sum()), worse_seeds=int((delta < 0).sum()),
                            seconds_mean=float(np.mean([r['seconds'] for r in group]))))
    stumps = [json.loads((out / f'seed_{s}' / 'episode.json').read_text())['stump'] for s in SEEDS]
    acc = np.array([100 * s['test']['accuracy'] for s in stumps])
    summary.append(dict(arm='decision_stump', strategy='stump', scaler='none', reference='labeled', learning_rate=None, epochs=0, trainable=0,
                        runs=len(acc), accuracy_mean=float(acc.mean()), accuracy_sd=float(acc.std(ddof=1)),
                        features=[s['feature'] for s in stumps]))
    return summary


def verify(out):
    setup()
    data = dict(np.load(DATA, allow_pickle=False))
    config = json.loads((out / 'config.json').read_text())
    assert config['protocol_sha256'] == digest(PROTOCOL), 'Protocol changed after the run'
    rows = json.loads((out / 'rows.json').read_text())
    x, y = data['target_x'], data['target_y']
    checked = parent_matches = 0
    for seed in SEEDS:
        folder, split, groups, references = load_episode(seed, data)
        episode = json.loads((out / f'seed_{seed}' / 'episode.json').read_text())
        used = set(sum(episode['target_ids'].values(), []))
        for k, ids in episode['reference_ids'].items():
            assert len(ids) == N_REF and not used & set(ids), 'Reference overlaps a split'
            assert ids == data['target_ids'][references[k]].tolist()
            assert all(y[i] == 0 for i in references[k])
        te = groups['test']
        source = model()
        source.load_weights(folder.parent / 'source.weights.h5')
        original = source.get_weights()
        for row in (r for r in rows if r['seed'] == seed):
            net = model()
            net.load_weights(out / f'seed_{seed}' / f"{row['arm']}.weights.h5")
            probabilities = net(transform(x[te], row['scaler_record']), training=False).numpy()
            np.testing.assert_allclose(probabilities, row['test_probabilities'], atol=1e-6, rtol=0)
            assert row['test_labels'] == y[te].tolist()
            assert np.isclose(row['test']['accuracy'], np.mean(probabilities.argmax(1) == y[te]))
            allowed = {id(v) for v in variables_for(net, row['strategy'])}
            for v, w in zip(net.weights, original):
                if id(v) not in allowed:
                    np.testing.assert_array_equal(v.numpy(), w)
            assert len(row['history']) == row['epochs']
            if row['scaler'] == 'target' and row['learning_rate'] == .001:
                parent = json.loads((folder / f"{row['strategy']}.json").read_text())
                np.testing.assert_allclose(probabilities, parent['test_probabilities'], atol=1e-6, rtol=0)
                parent_matches += 1
            checked += 1
    recomputed = summarize(rows, out)
    stored = json.loads((out / 'summary.json').read_text())
    for a, b in zip(recomputed, stored):
        assert a['arm'] == b['arm'] and np.isclose(a['accuracy_mean'], b['accuracy_mean'])
    write(out / 'verification.json', dict(verified_models=checked, parent_replication_matches=parent_matches,
          checks=['Protocol hash unchanged', 'Reference disjoint from splits and healthy', 'Saved weights reproduce probabilities',
                  'Frozen arrays equal source', 'Fixed epoch counts', 'Target-scaler LR 0.001 arms equal stored replication rows',
                  'Summary recomputed from rows']))
    print(json.dumps(dict(verified_models=checked, parent_replication_matches=parent_matches), indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=OUT)
    p.add_argument('--verify', action='store_true')
    args = p.parse_args()
    verify(args.out) if args.verify else run(args.out)


if __name__ == '__main__':
    main()
