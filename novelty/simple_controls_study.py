"""Simple controls and learning-rate sweep. See SIMPLE_CONTROLS_PROTOCOL.md."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'novelty'), str(ROOT/'baseline')]
from reference_robustness_study import (setup, source, tf, model, reset, variables_for, fit_updates,
                                        episode, transform, calibrated, metrics, SEEDS, OLD, digest, read, write)

OUT = ROOT/'runs/simple_controls_v1'
SETTINGS = (('h24_clean', 0), ('h24_fault2', 2), ('h24_fault6', 6))
PANELS = ('ball007', 'ball014')
STD = 4  # index of the standard-deviation feature in FEATURE_NAMES order


def fit(seed, x, y, c, lr):
    reset(seed+100); net = model(); net.load_weights(source(seed)); before = net.get_weights()
    history, seen, state = fit_updates(net, variables_for(net, 'conv_bias'), calibrated(x, c), y, 600, seed+200, lr)
    assert len(history) == 600 and np.isfinite(history).all()
    after = net.get_weights()
    for i in (0, 2, 4, 5, 6, 7):
        np.testing.assert_array_equal(before[i], after[i])
    return net, dict(history_last=history[-1], examples_seen=seen, state=state,
                     max_bias_change=[float(np.abs(after[i]-before[i]).max()) for i in (1, 3)])


def run(out):
    if out.exists():
        raise FileExistsError('Use a fresh output directory')
    out.mkdir(parents=True)
    code = ['novelty/SIMPLE_CONTROLS_PROTOCOL.md', 'novelty/simple_controls_study.py',
            'novelty/reference_robustness_study.py', 'novelty/reference_robustness_components.py']
    cfg = dict(date='2026-11-10', seeds=SEEDS, settings=SETTINGS, prepared_sha256=digest(OLD/'prepared.npz'),
               source_sha256={str(s): digest(source(s)) for s in SEEDS},
               code_sha256={p: digest(ROOT/p) for p in code}, exploratory=True, previously_inspected_test=True)
    write(out/'config.json', cfg)
    d = dict(np.load(OLD/'prepared.npz', allow_pickle=False))
    rows, models = [], []
    for seed in SEEDS:
        x, y, ids, h, hids, hy = episode(d, seed, 24, 0)
        xh = x[y == 0]
        for kind in ('healthy', 'robust'):
            c = transform(kind, x, xh)
            net, info = fit(seed, x, y, c, .1)
            models.append((seed, 'L0_'+kind, 'any', .1, net, c, info))
        for name, nf in SETTINGS:
            x, y, ids, h, hids, hy = episode(d, seed, 24, nf)
            assert int(hy.sum()) == nf
            for lr in (.001, .01):
                for kind in ('healthy', 'pooled', 'robust'):
                    c = transform(kind, x, h)
                    net, info = fit(seed, x, y, c, lr)
                    models.append((seed, 'cnn_'+kind, name, lr, net, c, info))
            # Label-free and labeled-only one-feature rules (no fitting of a CNN).
            c = transform('robust', x, h)
            a, b = np.asarray(c['slope']), np.asarray(c['intercept'])
            mid = (x[y == 0, STD].max() + x[y == 1, STD].min())/2
            for panel in PANELS:
                X, Y = d[panel+'_x'], d[panel+'_y']
                rows.append(dict(seed=seed, method='rule_zstd_gt3', setting=name, lr=None, panel=panel,
                                 **metrics((X[:, STD]*a[STD]+b[STD] > 3).astype(int), Y)))
                rows.append(dict(seed=seed, method='rule_labeled_midpoint', setting=name, lr=None, panel=panel,
                                 threshold=float(mid), **metrics((X[:, STD] > mid).astype(int), Y)))
        print('FIT', seed, len(models), flush=True)
    write(out/'training_complete.json', dict(models=len(models)))
    for seed, method, setting, lr, net, c, info in models:
        folder = out/f'seed_{seed}'/method/setting/f'lr{lr:g}'
        folder.mkdir(parents=True)
        net.save_weights(folder/'model.weights.h5')
        for panel in PANELS:
            scores = net(calibrated(d[panel+'_x'], c), training=False).numpy()
            np.save(folder/f'{panel}_scores.npy', scores)
            rows.append(dict(seed=seed, method=method, setting=setting, lr=lr, panel=panel, transform=c, **info,
                             **metrics(scores.argmax(1), d[panel+'_y'])))
    write(out/'rows.json', rows)
    summarize(out, rows)


def summarize(out, rows):
    keys = ('method', 'setting', 'lr', 'panel')
    summary = []
    for key in dict.fromkeys(tuple(r[k] for k in keys) for r in rows):
        g = [r for r in rows if tuple(r[k] for k in keys) == key]
        rec = dict(zip(keys, key), runs=len(g))
        for m in ('accuracy', 'recall_fault', 'false_alarm'):
            v = [100*r[m] for r in g]
            rec[m+'_mean'] = float(np.mean(v)); rec[m+'_sd'] = float(np.std(v, ddof=1))
        summary.append(rec)
    write(out/'summary.json', summary)
    for rec in summary:
        print(rec['method'], rec['setting'], rec['lr'], rec['panel'],
              round(rec['accuracy_mean'], 2), '±', round(rec['accuracy_sd'], 2))


def verify(out):
    cfg = read(out/'config.json')
    assert digest(OLD/'prepared.npz') == cfg['prepared_sha256']
    for p, h in cfg['code_sha256'].items():
        assert digest(ROOT/p) == h, p
    d = dict(np.load(OLD/'prepared.npz', allow_pickle=False))
    rows = read(out/'rows.json'); n = 0; err = 0.
    for r in rows:
        if r['method'].startswith('rule'):
            continue
        nf = dict(SETTINGS).get(r['setting'], 0)
        x, y, ids, h, hids, hy = episode(d, r['seed'], 24, nf)
        scope = x[y == 0] if r['method'].startswith('L0') else h
        assert transform(r['method'].split('_', 1)[1], x, scope) == r['transform']
        assert r['state']['adam_moment_bytes'] == 384 and r['examples_seen'] == 600*len(y)
        folder = out/f"seed_{r['seed']}"/r['method']/r['setting']/f"lr{r['lr']:g}"
        net = model(); net.load_weights(folder/'model.weights.h5')
        src = model(); src.load_weights(source(r['seed']))
        for i in (0, 2, 4, 5, 6, 7):
            np.testing.assert_array_equal(src.get_weights()[i], net.get_weights()[i])
        s = net(calibrated(d[r['panel']+'_x'], r['transform']), training=False).numpy()
        saved = np.load(folder/f"{r['panel']}_scores.npy")
        err = max(err, float(np.abs(s-saved).max()))
        assert metrics(saved.argmax(1), d[r['panel']+'_y']) == {k: r[k] for k in ('accuracy', 'f1_fault', 'recall_fault', 'false_alarm', 'confusion_matrix')}
        n += 1
    assert n == len(SEEDS)*(2 + 3*2*3)*2
    before = read(out/'summary.json'); summarize(out, rows); assert read(out/'summary.json') == before
    result = dict(passed=True, cnn_panels=n, max_replay_error=err, frozen_checked=True)
    write(out/'verification.json', result); print(json.dumps(result, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('action', choices=['run', 'verify']); p.add_argument('--out', type=Path, default=OUT)
    a = p.parse_args(); setup()
    run(a.out) if a.action == 'run' else verify(a.out)
