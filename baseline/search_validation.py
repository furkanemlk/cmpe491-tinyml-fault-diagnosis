"""Predeclared validation-only sensitivity search, followed by frozen evaluation.

No trial is selected by published test accuracy, local test accuracy, or seed.
Table 5 replication and reaching a similar numerical accuracy are distinct.
"""
import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from bearing_tl.experiment import make_splits, seed_all, tensor_pair, metrics
from bearing_tl.model import PaperCNN, configure_updates, paper_loss
from reproduce import adaptation_epochs, PAPER_WORKSTATION, PAPER_PI, STRATEGIES

SOURCE_POOLS = ('h0-balanced', 'h0-weighted-all', 'all-loads-balanced', 'all-loads-weighted-all')
NORMALIZATIONS = ('source-train', 'domain-train')
SOURCE_EPOCHS = (100, 300)
SEARCH_SEEDS = (11, 22, 33)
EVALUATION_SEEDS = (211, 222, 233, 244, 255, 266, 277, 288, 299, 310)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, payload):
    Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False))


def source_splits(data, pool, seed):
    if pool not in SOURCE_POOLS:
        raise ValueError(pool)
    labels, ids = data['source_y'], data['source_ids']
    keep = np.ones(len(labels), bool) if pool.startswith('all-loads') else np.array(
        [y == 1 or i.startswith('CWRU/97.mat/') for y, i in zip(labels, ids)])
    indices = np.flatnonzero(keep)
    y = labels[indices]
    if pool.endswith('balanced'):
        groups = make_splits(y, seed, cap=1600)
    else:
        train, rest = train_test_split(np.arange(len(y)), test_size=.5, stratify=y, random_state=seed)
        val, test = train_test_split(rest, test_size=.6, stratify=y[rest], random_state=seed)
        groups = train, val, test
    return tuple(indices[g] for g in groups)


def class_weights(y):
    counts = torch.bincount(y, minlength=2).float()
    if torch.any(counts == 0):
        raise ValueError('Both training classes are required')
    return len(y) / (2 * counts)


def fit(model, train, validation, checkpoints, weights=None):
    x, y = train
    vx, vy = validation
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=.001, eps=1e-7)
    snapshots = {}
    for epoch in range(1, max(checkpoints) + 1):
        model.train()
        total = 0.
        for batch in torch.randperm(len(x)).split(128):
            optimizer.zero_grad(set_to_none=True)
            if weights is None:
                loss = paper_loss(model(x[batch]), y[batch])
            else:
                # Average over samples, not batch-specific weighted normalizers.
                loss = (torch.nn.functional.cross_entropy(model(x[batch]), y[batch], reduction='none')
                        * weights[y[batch]]).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite training loss')
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(batch)
        if epoch in checkpoints:
            val, _ = metrics(model, vx, vy)
            model.eval()
            with torch.no_grad():
                val_loss = float(paper_loss(model(vx), vy))
            snapshots[epoch] = dict(state=copy.deepcopy(model.state_dict()), validation=val,
                                    train_loss=total / len(y), val_loss=val_loss)
    return snapshots


def train_source(data, pool, seed, checkpoints):
    seed_all(seed)
    st, sv, se = source_splits(data, pool, seed)
    sx, sy = data['source_x'], data['source_y']
    scaler = StandardScaler().fit(sx[st])
    train = tensor_pair(scaler.transform(sx[st]), sy[st])
    weights = class_weights(train[1]) if pool.endswith('weighted-all') else None
    model = PaperCNN()
    snapshots = fit(model, train, tensor_pair(scaler.transform(sx[sv]), sy[sv]), checkpoints, weights)
    return scaler, (st, sv, se), snapshots


def target_pairs(data, seed, scaler, normalization):
    tt, tv, te = make_splits(data['target_y'], seed + 1000, cap=300)
    target_scaler = StandardScaler().fit(data['target_x'][tt]) if normalization == 'domain-train' else scaler
    pairs = [tensor_pair(target_scaler.transform(data['target_x'][i]), data['target_y'][i]) for i in (tt, tv, te)]
    return target_scaler, (tt, tv, te), pairs


def adapt(state, strategy, seed, pairs, dense_checkpoints=(100, 300, 500)):
    seed_all(seed + 100)
    model = configure_updates(PaperCNN(), strategy)
    model.load_state_dict(state)
    torch.manual_seed(seed + 200)
    checkpoints = dense_checkpoints if strategy == 'dense_wb' else (adaptation_epochs(strategy),)
    snapshots = fit(model, pairs[0], pairs[1], checkpoints)
    return model, snapshots


def config_key(pool, source_epochs, normalization):
    return f'{pool}__source{source_epochs}__{normalization}'


def group_search(rows):
    groups = []
    for key in dict.fromkeys(r['config'] for r in rows):
        group = [r for r in rows if r['config'] == key]
        first = group[0]
        # One global protocol selected for all strategies; never a protocol per strategy.
        paper_rows = [r for r in group if r['epochs'] == adaptation_epochs(r['strategy'])]
        epoch500 = [r for r in group if r['strategy'] == 'dense_wb' and r['epochs'] == 500]
        groups.append(dict(config=key, pool=first['pool'], source_epochs=first['source_epochs'],
                           normalization=first['normalization'],
                           mean_validation_accuracy=float(np.mean([r['validation']['accuracy'] for r in paper_rows])),
                           mean_validation_loss=float(np.mean([r['val_loss'] for r in paper_rows])),
                           dense500_validation_accuracy=float(np.mean([r['validation']['accuracy'] for r in epoch500])),
                           strategies={strategy: float(np.mean([r['validation']['accuracy'] for r in paper_rows
                                                                 if r['strategy'] == strategy])) for strategy in STRATEGIES[1:]},
                           schedule_and_h0_balancing_match=(first['pool'] == 'h0-balanced' and first['source_epochs'] == 100)))
    return groups


def select_validation(groups, predicate=lambda r: True):
    eligible = [r for r in groups if predicate(r)]
    return sorted(eligible, key=lambda r: (-r['mean_validation_accuracy'], r['mean_validation_loss'], r['config']))[0]


def search(data, out):
    rows = []
    for pool in SOURCE_POOLS:
        for seed in SEARCH_SEEDS:
            sc_src, source_indices, sources = train_source(data, pool, seed, SOURCE_EPOCHS)
            for source_epochs, source in sources.items():
                for normalization in NORMALIZATIONS:
                    key = config_key(pool, source_epochs, normalization)
                    trial = out / 'search' / key / f'seed_{seed}'
                    trial.mkdir(parents=True)
                    torch.save(source['state'], trial / 'source.pt')
                    _, target_indices, pairs = target_pairs(data, seed, sc_src, normalization)
                    for strategy in STRATEGIES[1:]:
                        _, snapshots = adapt(source['state'], strategy, seed, pairs)
                        for epoch, snapshot in snapshots.items():
                            row = dict(config=key, pool=pool, source_epochs=source_epochs,
                                       normalization=normalization, seed=seed, strategy=strategy, epochs=epoch,
                                       validation=snapshot['validation'], train_loss=snapshot['train_loss'],
                                       val_loss=snapshot['val_loss'],
                                       source_train_counts=np.bincount(data['source_y'][source_indices[0]], minlength=2).tolist())
                            rows.append(row)
                    print(f'VALIDATION {key} seed={seed}: ' + ', '.join(
                        f"{r['strategy']}@{r['epochs']}={100*r['validation']['accuracy']:.2f}"
                        for r in rows if r['config'] == key and r['seed'] == seed), flush=True)
            save_json(out / 'search_rows.json', rows)
    groups = group_search(rows)
    selection = dict(selection_rule='Maximum mean validation accuracy over four adaptation strategies, then lower validation CE; published and local test results never enter selection.',
                     paper_schedule=select_validation(groups, lambda r: r['schedule_and_h0_balancing_match']),
                     paper_epochs_h0_weighted=select_validation(groups, lambda r: r['pool'].startswith('h0') and r['source_epochs'] == 100),
                     diagnostic=select_validation(groups),
                     all_candidates=groups)
    save_json(out / 'selection.json', selection)
    return selection


def scaler_record(scaler):
    return dict(mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(), n_fit=int(scaler.n_samples_seen_))


def evaluate_frozen_selection(data, selection, out):
    rows = []
    selected = {v['config']: v for k, v in selection.items() if k in ('paper_schedule', 'paper_epochs_h0_weighted', 'diagnostic')}
    for key, config in selected.items():
        for seed in EVALUATION_SEEDS:
            sc_src, (st, sv, se), sources = train_source(data, config['pool'], seed, (config['source_epochs'],))
            state = sources[config['source_epochs']]['state']
            sc_tgt, (tt, tv, te), pairs = target_pairs(data, seed, sc_src, config['normalization'])
            trial = out / 'evaluation' / key / f'seed_{seed}'
            trial.mkdir(parents=True)
            torch.save(state, trial / 'source.pt')
            split = {domain + '_' + name + '_ids': data[domain + '_ids'][indices].tolist()
                     for domain, groups in [('source', (st, sv, se)), ('target', (tt, tv, te))]
                     for name, indices in zip(('train', 'val', 'test'), groups)}
            split.update(source_scaler=scaler_record(sc_src), target_scaler=scaler_record(sc_tgt))
            save_json(trial / 'splits.json', split)
            for strategy in STRATEGIES:
                if strategy == 'none':
                    model = configure_updates(PaperCNN(), strategy)
                    model.load_state_dict(state)
                    epoch_models = {0: (model, {})}
                else:
                    _, checkpoints = adapt(state, strategy, seed, pairs)
                    epoch_models = {}
                    for epoch, snapshot in checkpoints.items():
                        model = configure_updates(PaperCNN(), strategy)
                        model.load_state_dict(snapshot['state'])
                        epoch_models[epoch] = (model, {k: v for k, v in snapshot.items() if k != 'state'})
                for epoch, (model, snapshot) in epoch_models.items():
                    # The 300/500-epoch Dense WB cases are predeclared diagnostics, never paper schedule.
                    pair = tensor_pair(sc_src.transform(data['target_x'][te]), data['target_y'][te]) if strategy == 'none' else pairs[2]
                    test, probabilities = metrics(model, *pair)
                    row = dict(config=key, pool=config['pool'], source_epochs=config['source_epochs'],
                               normalization=config['normalization'], seed=seed, strategy=strategy, epochs=epoch,
                               test=test, test_labels=pair[1].tolist(), test_probabilities=probabilities.tolist(),
                               trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad), **snapshot)
                    rows.append(row)
                    save_json(trial / f'{strategy}_e{epoch}.json', row)
                    torch.save(model.state_dict(), trial / f'{strategy}_e{epoch}.pt')
            print(f'EVALUATION {key} seed={seed}: ' + ', '.join(
                f"{r['strategy']}@{r['epochs']}={100*r['test']['accuracy']:.2f}"
                for r in rows if r['config'] == key and r['seed'] == seed), flush=True)
    summary = []
    for key, strategy, epochs in dict.fromkeys((r['config'], r['strategy'], r['epochs']) for r in rows):
        group = [r for r in rows if (r['config'], r['strategy'], r['epochs']) == (key, strategy, epochs)]
        acc = np.array([r['test']['accuracy'] * 100 for r in group])
        summary.append(dict(config=key, strategy=strategy, epochs=epochs, runs=len(group),
                            accuracy_mean=float(acc.mean()), accuracy_sd=float(acc.std(ddof=1)),
                            f1_fault_mean=float(np.mean([r['test']['f1_fault'] * 100 for r in group])),
                            recall_fault_mean=float(np.mean([r['test']['recall_fault'] * 100 for r in group])),
                            false_alarm_mean=float(np.mean([(1-r['test']['recall_healthy']) * 100 for r in group])),
                            paper_workstation=PAPER_WORKSTATION[strategy], paper_pi=PAPER_PI[strategy],
                            epochs_match_paper=epochs == adaptation_epochs(strategy)))
    save_json(out / 'evaluation_summary.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data/processed/cwru_ims.npz')
    parser.add_argument('--out', type=Path, default=ROOT / 'runs/baseline_validation_search_v1')
    parser.add_argument('--evaluate', action='store_true', help='After freezing validation selection, evaluate new seeds')
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Choose a fresh output path; previous trials must be preserved')
    args.out.mkdir(parents=True)
    with np.load(args.data, allow_pickle=False) as loaded:
        data = dict(loaded)
    config = dict(data_sha256=digest(args.data), code_sha256=digest(__file__), search_seeds=SEARCH_SEEDS,
                  evaluation_seeds=EVALUATION_SEEDS, source_pools=SOURCE_POOLS,
                  source_epochs=SOURCE_EPOCHS, normalizations=NORMALIZATIONS,
                  dense_wb_diagnostic_epochs=[100, 300, 500], target_train_per_class=150,
                  target_split='Balanced 300/class, random stratified 50/20/30; historical benchmark reused',
                  source_weighting='Inverse-frequency sample weights with mean reduction for weighted-all',
                  selection_scope='Validation only; no matching to reported percentages; no seed selection',
                  limitations=['All-loads H differs from the paper Section 2.3 definition.',
                               'Weighted-all source differs from equal-class downsampling.',
                               'Source 300 and Dense WB 300/500 epochs differ from the paper schedule.',
                               'Source 1600/class is not reproduced; random-window splitting is not cross-machine validation.',
                               'IMS labels are MAD-derived; same MAD feature is an input.',
                               'New seeds are repeatability checks on an already explored benchmark, not independent datasets.'])
    save_json(args.out / 'config.json', config)
    selection = search(data, args.out)
    print('FROZEN VALIDATION SELECTION:', json.dumps({k: v['config'] for k, v in selection.items() if k != 'all_candidates' and isinstance(v, dict)}), flush=True)
    if args.evaluate:
        evaluate_frozen_selection(data, selection, args.out)


if __name__ == '__main__':
    main()
