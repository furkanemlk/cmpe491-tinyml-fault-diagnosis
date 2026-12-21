"""Bias-only capacity study on the published CWRU->IMS task. See BIAS_CAPACITY_PROTOCOL.md."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'novelty'), str(ROOT/'baseline')]
from bias_reference_study import tf, reset, fit_updates
from bias_reference_components import fit_calibration, calibrated
from reference_robustness_components import robust_calibration
from structured_reference_study import read, write, digest, metrics, episode
from sklearn.preprocessing import StandardScaler

PARENT = ROOT/'runs/strong_baseline_novelty_v1'
DATA = ROOT/'data/processed/cwru_ims_paper_v2.npz'
OUT = ROOT/'runs/ims_bias_capacity_v1'
SEEDS = (711, 722, 733, 744, 755, 766, 777, 788, 799, 810)
BUDGETS = (10, 150)
SCALERS = ('source', 'target', 'healthy_meanstd', 'robust')
PARAMS = ('conv_bias', 'conv_dense_bias', 'conv_bias_gain', 'affine_conv_bias')
RATES = (.001, .1)
UPDATES = 600


class Affine(tf.keras.layers.Layer):
    """Per-feature learnable scale and shift, identity at initialisation."""
    def build(self, shape):
        self.scale = self.add_weight(name='scale', shape=(shape[-1],), initializer='ones')
        self.shift = self.add_weight(name='shift', shape=(shape[-1],), initializer='zeros')

    def call(self, x):
        return x*self.scale + self.shift


class Gain(tf.keras.layers.Layer):
    """One learnable multiplier per channel, identity at initialisation."""
    def build(self, shape):
        self.gain = self.add_weight(name='gain', shape=(shape[-1],), initializer='ones')

    def call(self, x):
        return x*self.gain


def model(params):
    L = tf.keras.layers
    x = inp = tf.keras.Input((10,))
    if params == 'affine_conv_bias':
        x = Affine(name='affine')(x)
    x = L.Reshape((10, 1))(x)
    x = L.Conv1D(32, 3, activation='relu', name='conv1')(x)
    if params == 'conv_bias_gain':
        x = Gain(name='gain1')(x)
    x = L.Conv1D(16, 3, activation='relu', name='conv2')(x)
    if params == 'conv_bias_gain':
        x = Gain(name='gain2')(x)
    x = L.MaxPool1D(2)(x)
    x = L.SpatialDropout1D(.2)(x)
    x = L.Flatten()(x)
    x = L.Dense(16, activation='relu', name='fc1')(x)
    x = L.Dense(2, activation='softmax', name='fc2')(x)
    return tf.keras.Model(inp, x)


def load_source(net, path):
    from tensorflow_audit import model as base_model
    base = base_model()
    base.load_weights(path)
    for name in ('conv1', 'conv2', 'fc1', 'fc2'):
        net.get_layer(name).set_weights(base.get_layer(name).get_weights())


def variables(net, params):
    v = [net.get_layer('conv1').bias, net.get_layer('conv2').bias]
    if params == 'conv_dense_bias':
        v += [net.get_layer('fc1').bias, net.get_layer('fc2').bias]
    if params == 'conv_bias_gain':
        v += [net.get_layer('gain1').gain, net.get_layer('gain2').gain]
    if params == 'affine_conv_bias':
        v += [net.get_layer('affine').scale, net.get_layer('affine').shift]
    return v


def frozen_arrays(net):
    return {n: net.get_layer(n).kernel.numpy().copy() for n in ('conv1', 'conv2', 'fc1', 'fc2')}


def transform(kind, x, healthy, split):
    if kind == 'source':
        s = split['source_scaler']
        a = 1/np.asarray(s['scale']); b = -np.asarray(s['mean'])*a
        return dict(kind='source', slope=a.tolist(), intercept=b.tolist())
    if kind == 'robust':
        return robust_calibration(x, healthy)
    return fit_calibration('target' if kind == 'target' else 'healthy', x, healthy, healthy)


def stump(train_x, train_y, test_x):
    """Best single-feature threshold on labeled TRAIN; ceiling control, not a method."""
    best = None
    for j in range(train_x.shape[1]):
        order = np.sort(train_x[:, j])
        for t in (order[:-1] + order[1:])/2:
            for sign in (1, -1):
                acc = np.mean((sign*(train_x[:, j]-t) > 0) == (train_y == 1))
                if best is None or acc > best[0]:
                    best = (acc, j, float(t), sign)
    acc, j, t, sign = best
    return (sign*(test_x[:, j]-t) > 0).astype(int), dict(feature=int(j), threshold=t, sign=sign, train_accuracy=float(acc))


def setup():
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.experimental.enable_op_determinism()
    tf.get_logger().setLevel('ERROR')


def run(out):
    if out.exists():
        raise FileExistsError('Use a fresh output directory')
    out.mkdir(parents=True)
    code = ['novelty/BIAS_CAPACITY_PROTOCOL.md', 'novelty/bias_capacity_study.py',
            'novelty/bias_reference_study.py', 'novelty/bias_reference_components.py',
            'novelty/reference_robustness_components.py']
    cfg = dict(date='2026-11-10', seeds=SEEDS, budgets=BUDGETS, scalers=SCALERS, params=PARAMS, rates=RATES,
               updates=UPDATES, data_sha256=digest(DATA), code_sha256={p: digest(ROOT/p) for p in code},
               source_sha256={str(s): digest(PARENT/'ims_strong'/f'seed_{s}'/'source.weights.h5') for s in SEEDS},
               exploratory=True, previously_inspected_test=True, selection='validation accuracy only')
    write(out/'config.json', cfg)
    data = dict(np.load(DATA, allow_pickle=False))
    rows = []
    for seed in SEEDS:
        for budget in BUDGETS:
            split, groups, cal, pick = episode(PARENT, 'ims_strong', seed, budget, data)
            x, y, healthy = data['target_x'][pick], data['target_y'][pick], data['target_x'][cal]
            assert not set(cal) & set(pick) and len(np.unique(y)) == 2
            pred, info = stump(x, y, data['target_x'][groups['test']])
            rows.append(dict(seed=seed, budget=budget, scaler='none', params='decision_stump', lr=None,
                             trainable=0, stump=info, val=None,
                             test=metrics(pred, data['target_y'][groups['test']])))
            for kind in SCALERS:
                c = transform(kind, x, healthy, split)
                for params in PARAMS:
                    for lr in RATES:
                        reset(seed+100)
                        net = model(params)
                        load_source(net, PARENT/'ims_strong'/f'seed_{seed}'/'source.weights.h5')
                        before = frozen_arrays(net)
                        v = variables(net, params)
                        history, seen, state = fit_updates(net, v, calibrated(x, c), y, UPDATES, seed+200, lr)
                        assert len(history) == UPDATES and np.isfinite(history).all()
                        for n, a in before.items():
                            np.testing.assert_array_equal(a, net.get_layer(n).kernel.numpy())
                        d = out/f'seed_{seed}'/f'n{budget}'/kind/params/f'lr{lr:g}'
                        d.mkdir(parents=True)
                        net.save_weights(d/'model.weights.h5')
                        r = dict(seed=seed, budget=budget, scaler=kind, params=params, lr=lr,
                                 trainable=int(sum(int(np.prod(t.shape)) for t in v)), transform=c,
                                 labeled_ids=data['target_ids'][pick].tolist(), history_last=history[-1],
                                 examples_seen=seen, state=state, updates=UPDATES)
                        for g in ('val', 'test'):
                            scores = net(calibrated(data['target_x'][groups[g]], c), training=False).numpy()
                            r[g] = metrics(scores.argmax(1), data['target_y'][groups[g]])
                            np.save(d/f'{g}_scores.npy', scores)
                        write(d/'result.json', r)
                        rows.append(r)
            print('FIT', seed, budget, len(rows), flush=True)
    write(out/'rows.json', rows)
    summarize(out, rows)


def summarize(out, rows):
    summary = []
    keys = ('budget', 'scaler', 'params', 'lr')
    for key in dict.fromkeys(tuple(r[k] for k in keys) for r in rows):
        g = [r for r in rows if tuple(r[k] for k in keys) == key]
        rec = dict(zip(keys, key), runs=len(g), trainable=g[0]['trainable'])
        for phase in ('val', 'test'):
            for m in ('accuracy', 'recall_fault', 'false_alarm'):
                vals = [100*r[phase][m] for r in g if r[phase] is not None]
                rec[f'{phase}_{m}_mean'] = float(np.mean(vals)) if vals else None
                rec[f'{phase}_{m}_sd'] = float(np.std(vals, ddof=1)) if len(vals) > 1 else None
        summary.append(rec)
    write(out/'summary.json', summary)
    for rec in sorted(summary, key=lambda r: (r['budget'], -(r['val_accuracy_mean'] or 0))):
        print(rec['budget'], rec['scaler'], rec['params'], rec['lr'], rec['trainable'],
              'val', None if rec['val_accuracy_mean'] is None else round(rec['val_accuracy_mean'], 2),
              'test', round(rec['test_accuracy_mean'], 2), '±', round(rec['test_accuracy_sd'], 2))


def verify(out):
    cfg = read(out/'config.json')
    assert digest(DATA) == cfg['data_sha256']
    for p, h in cfg['code_sha256'].items():
        assert digest(ROOT/p) == h, p
    data = dict(np.load(DATA, allow_pickle=False))
    rows = read(out/'rows.json')
    n = 0; max_err = 0.
    for r in rows:
        if r['params'] == 'decision_stump':
            continue
        split, groups, cal, pick = episode(PARENT, 'ims_strong', r['seed'], r['budget'], data)
        assert r['labeled_ids'] == data['target_ids'][pick].tolist()
        assert not set(cal) & set(np.concatenate(list(groups.values())))
        assert r['updates'] == UPDATES and r['state']['trainable_float32_bytes'] == 4*r['trainable']
        d = out/f"seed_{r['seed']}"/f"n{r['budget']}"/r['scaler']/r['params']/f"lr{r['lr']:g}"
        net = model(r['params']); net.load_weights(d/'model.weights.h5')
        src = model(r['params']); load_source(src, PARENT/'ims_strong'/f"seed_{r['seed']}"/'source.weights.h5')
        for name in ('conv1', 'conv2', 'fc1', 'fc2'):
            np.testing.assert_array_equal(src.get_layer(name).kernel.numpy(), net.get_layer(name).kernel.numpy())
        for g in ('val', 'test'):
            s = net(calibrated(data['target_x'][groups[g]], r['transform']), training=False).numpy()
            saved = np.load(d/f'{g}_scores.npy')
            max_err = max(max_err, float(np.abs(s-saved).max()))
            assert metrics(saved.argmax(1), data['target_y'][groups[g]]) == r[g]
        n += 1
    assert n == len(SEEDS)*len(BUDGETS)*len(SCALERS)*len(PARAMS)*len(RATES)
    summary = read(out/'summary.json')
    summarize(out, rows)
    assert read(out/'summary.json') == summary
    result = dict(passed=True, models=n, max_replay_error=max_err, frozen_kernels_checked=True,
                  calibration_disjoint=True, summary_recomputed=True)
    write(out/'verification.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('action', choices=['run', 'verify']); p.add_argument('--out', type=Path, default=OUT)
    a = p.parse_args(); setup()
    run(a.out) if a.action == 'run' else verify(a.out)
