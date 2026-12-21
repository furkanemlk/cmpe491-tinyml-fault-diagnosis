"""Control arm for the IMS Task A study: scaler fitted on the healthy rows of L only.

Answers: does the healthy-reference gain need the 141 extra H windows, or does a
healthy-only scaler fitted on the labeled healthy rows already close the gap?
Everything else (checkpoints, splits, label picks, 600 updates, Adam, seeds) is the
same as novelty/bias_capacity_study.py. The 'target' and 'healthy_meanstd' arms are
re-run as a reproduction check against the saved rows of runs/ims_bias_capacity_v1.
"""
import argparse
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'novelty'), str(ROOT/'baseline')]
from bias_capacity_study import (model, load_source, variables, frozen_arrays, transform, setup,
                                 PARENT, DATA, UPDATES)
from bias_reference_study import reset, fit_updates
from bias_reference_components import fit_calibration, calibrated
from reference_robustness_components import robust_calibration
from structured_reference_study import write, metrics, episode

BUDGETS = (10, 150)
RATES = (.001, .1)
SCALERS = ('target', 'healthy_meanstd', 'labeled_healthy_meanstd', 'labeled_healthy_robust')


def scaler(kind, x, y, healthy, split):
    if kind == 'labeled_healthy_meanstd':
        lh = x[y == 0]
        return fit_calibration('healthy', x, lh, lh)
    if kind == 'labeled_healthy_robust':
        return robust_calibration(x, x[y == 0])
    return transform(kind, x, healthy, split)


def run(out, seeds):
    out.mkdir(parents=True, exist_ok=True)
    data = dict(np.load(DATA, allow_pickle=False))
    rows = []
    for seed in seeds:
        for budget in BUDGETS:
            split, groups, cal, pick = episode(PARENT, 'ims_strong', seed, budget, data)
            x, y, healthy = data['target_x'][pick], data['target_y'][pick], data['target_x'][cal]
            assert np.sum(y == 0) == budget
            for kind in SCALERS:
                c = scaler(kind, x, y, healthy, split)
                for lr in RATES:
                    reset(seed+100)
                    net = model('conv_bias')
                    load_source(net, PARENT/'ims_strong'/f'seed_{seed}'/'source.weights.h5')
                    before = frozen_arrays(net)
                    v = variables(net, 'conv_bias')
                    history, seen, state = fit_updates(net, v, calibrated(x, c), y, UPDATES, seed+200, lr)
                    for n, a in before.items():
                        np.testing.assert_array_equal(a, net.get_layer(n).kernel.numpy())
                    r = dict(seed=seed, budget=budget, scaler=kind, params='conv_bias', lr=lr,
                             transform={k: c[k] for k in ('kind', 'slope', 'intercept') if k in c},
                             labeled_ids=data['target_ids'][pick].tolist(), history_last=history[-1])
                    for g in ('val', 'test'):
                        s = net(calibrated(data['target_x'][groups[g]], c), training=False).numpy()
                        r[g] = metrics(s.argmax(1), data['target_y'][groups[g]])
                    rows.append(r)
                    print('FIT', seed, budget, kind, lr, round(100*r['test']['accuracy'], 2), flush=True)
    write(out/f'rows_{seeds[0]}_{seeds[-1]}.json', rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--seeds', type=int, nargs='+', required=True)
    a = p.parse_args(); setup()
    run(a.out, a.seeds)
