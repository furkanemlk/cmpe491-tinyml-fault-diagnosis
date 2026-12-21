"""Auditable reimplementation of Asutkar et al., Sections 2.3 and 3.1–3.3.

Run via baseline/paper_baseline.py. No novelty, tuning on test, resampling with
replacement, or invented source observations. All preprocessing assumptions
are reported, rather than selecting the one closest to published test accuracy.
"""
import argparse
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from bearing_tl.experiment import make_splits, seed_all, tensor_pair, metrics
from bearing_tl.model import PaperCNN, configure_updates, paper_loss
from keras_compatibility import KerasAdam, training_loss

STRATEGIES = ('none', 'dense_wb', 'conv_wb', 'dense_bias', 'conv_bias')
# Published Table 5, CWRU(H, OR) -> IMS(H, OR). Percent, not proportions.
PAPER_WORKSTATION = dict(zip(STRATEGIES, (77.22, 97.77, 98.88, 71.11, 82.77)))
PAPER_PI = dict(zip(STRATEGIES, (75.55, 97.77, 99.44, 75.0, 79.44)))
MODES = ('none', 'source-train', 'domain-train')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def adaptation_epochs(strategy):
    if strategy not in STRATEGIES:
        raise ValueError(strategy)
    return 0 if strategy == 'none' else (300 if strategy.endswith('_bias') else 100)


def preprocessing(mode, source_train, target_train):
    """Fit on supplied TRAIN rows only; caller supplies no held-out rows.

    Domain-train uses the actual adaptation subset, including in few-shot runs.
    It needs fault feature values; fitting itself does not consume labels.
    """
    if mode not in MODES:
        raise ValueError(mode)
    if mode == 'none':
        return None, None
    source = StandardScaler().fit(source_train)
    target = source if mode == 'source-train' else StandardScaler().fit(target_train)
    return source, target


def transform(scaler, x):
    return x if scaler is None else scaler.transform(x)


def scaler_record(scaler):
    return None if scaler is None else dict(mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(),
                                           n_fit=int(scaler.n_samples_seen_))


def fit(model, x, y, validation, epochs, loss_mode='ce', optimizer_mode='torch'):
    """Fixed final epoch; validation is logged, never used for test-based tuning."""
    parameters = [p for p in model.parameters() if p.requires_grad]
    opt = KerasAdam(parameters) if optimizer_mode == 'keras' else torch.optim.Adam(parameters, lr=.001, eps=1e-7)
    history = []
    vx, vy = validation
    started = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        total = 0.
        for idx in torch.randperm(len(x)).split(128):
            opt.zero_grad(set_to_none=True)
            loss = training_loss(model(x[idx]), y[idx], loss_mode)
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite loss')
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            vloss = float(training_loss(model(vx), vy, loss_mode))
        history.append(dict(epoch=epoch + 1, train_loss=total / len(x), val_loss=vloss))
    return history, time.perf_counter() - started


def audit_dataset(data, meta):
    from bearing_tl.features import FEATURE_NAMES
    if data['feature_names'].tolist() != FEATURE_NAMES:
        raise ValueError('Feature order does not match Table 1')
    for domain in ('source', 'target'):
        x, y, ids = (data[domain + '_' + k] for k in ('x', 'y', 'ids'))
        if x.shape != (len(y), 10) or len(ids) != len(y) or not np.isfinite(x).all():
            raise ValueError(f'Invalid {domain} features')
        if set(np.unique(y)) != {0, 1} or len(set(ids)) != len(ids):
            raise ValueError(f'Invalid labels or duplicated {domain} window IDs')
    if meta.get('target') != 'ims' or meta.get('cwru_window') != 20000:
        raise ValueError('Expected IMS task and 20000-point CWRU windows')
    if meta.get('cwru_healthy_policy') != '1797rpm':
        raise ValueError('Rebuild data with --cwru-healthy-policy 1797rpm; legacy all-load H is not Section 2.3')
    healthy_ids = data['source_ids'][data['source_y'] == 0]
    if not all(i.startswith('CWRU/97.mat/') for i in healthy_ids):
        raise ValueError('Expected 1797 rpm healthy record 97.mat')
    if not all(i.startswith('IMS/test3/') and i.endswith('/channel3') for i in data['target_ids']):
        raise ValueError('Expected IMS test 3 channel 3')
    if not np.array_equal(data['target_y'], (data['target_x'][:, 2] > .06).astype(int)):
        raise ValueError('IMS labels must follow the paper MAD > .06 rule')
    source_counts = np.bincount(data['source_y'], minlength=2).tolist()
    target_counts = np.bincount(data['target_y'], minlength=2).tolist()
    n_source = min(1600, min(source_counts))
    n_target = min(300, min(target_counts))
    return dict(source_available_per_class=source_counts, target_available_per_class=target_counts,
                source_selected_per_class=n_source, target_selected_per_class=n_target,
                paper_source_per_class=1600, paper_target_per_class=300,
                counts_match_paper=n_source == 1600 and n_target == 300,
                exact_replication=False,
                unresolved=['Exact CWRU file/channel manifest and segmentation yielding 1600/class are unavailable.',
                            'Section 3.1 specifies StandardScaler; its fit samples and source/target sharing are unspecified.',
                            'PyTorch reimplementation; original TensorFlow code/version and seeds unavailable.',
                            'Random window split is not an independent-machine or prospective time split.',
                            'IMS MAD-based labels use a feature also supplied to the classifier.'])


def run_seed(data, seed, mode, per_class, out, loss_mode='keras-bce', optimizer_mode='keras'):
    seed_all(seed)
    sx, sy, tx, ty = (data[k] for k in ('source_x', 'source_y', 'target_x', 'target_y'))
    st, sv, se = make_splits(sy, seed, cap=1600)
    tt, tv, te = make_splits(ty, seed + 1000, cap=300)
    rng = np.random.default_rng(seed + 500)
    n = min(np.bincount(ty[tt]))
    if per_class > n:
        raise ValueError(f'Requested {per_class}/class; target train has only {n}/class')
    cap = int(n) if per_class == 0 else per_class
    # Preserve the split order at the full budget for paired framework audits.
    pick = tt.copy() if cap == n else np.concatenate([rng.permutation(tt[ty[tt] == c])[:cap] for c in (0, 1)])
    sc_src, sc_tgt = preprocessing(mode, sx[st], tx[pick])
    source = PaperCNN()
    history, seconds = fit(source, *tensor_pair(transform(sc_src, sx[st]), sy[st]),
                           tensor_pair(transform(sc_src, sx[sv]), sy[sv]), 100, loss_mode, optimizer_mode)
    source_state = {k: v.clone() for k, v in source.state_dict().items()}
    out.mkdir(parents=True, exist_ok=False)
    torch.save(source_state, out / 'source.pt')
    source_test, source_probs = metrics(source, *tensor_pair(transform(sc_src, sx[se]), sy[se]))
    splits = {domain + '_' + name + '_ids': data[domain + '_ids'][indices].tolist()
              for domain, groups in [('source', (st, sv, se)), ('target', (tt, tv, te))]
              for name, indices in zip(('train', 'val', 'test'), groups)}
    splits.update(adaptation_ids=data['target_ids'][pick].tolist(),
                  source_scaler=scaler_record(sc_src), target_scaler=scaler_record(sc_tgt),
                  source_history=history, source_training_seconds=seconds,
                  source_test=source_test, source_test_labels=sy[se].tolist(),
                  source_test_probabilities=source_probs.tolist(),
                  window_counts={name: len(value) for name, value in splits.items()})
    (out / 'splits.json').write_text(json.dumps(splits, indent=2))
    rows = []
    for strategy in STRATEGIES:
        seed_all(seed + 100)
        model = configure_updates(PaperCNN(), strategy)
        model.load_state_dict(source_state)
        epochs = adaptation_epochs(strategy)
        # No-TL never fits or applies a target scaler: no target calibration.
        scaler = sc_src if strategy == 'none' else sc_tgt
        hist, elapsed = [], 0.
        if epochs:
            torch.manual_seed(seed + 200)
            hist, elapsed = fit(model, *tensor_pair(transform(scaler, tx[pick]), ty[pick]),
                                tensor_pair(transform(scaler, tx[tv]), ty[tv]), epochs, loss_mode, optimizer_mode)
        validation, _ = metrics(model, *tensor_pair(transform(scaler, tx[tv]), ty[tv]))
        test, probs = metrics(model, *tensor_pair(transform(scaler, tx[te]), ty[te]))
        row = dict(seed=seed, mode=mode, strategy=strategy, per_class=cap, epochs=epochs,
                   training_loss=loss_mode, optimizer=optimizer_mode,
                   trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                   source_test_accuracy=source_test['accuracy'], validation=validation, test=test,
                   history=hist, training_seconds=elapsed, test_labels=ty[te].tolist(),
                   test_probabilities=probs.tolist(), applied_scaler=scaler_record(scaler))
        (out / f'{strategy}.json').write_text(json.dumps(row, indent=2))
        torch.save(model.state_dict(), out / f'{strategy}.pt')
        rows.append(row)
    return rows


def summarise(rows):
    summary = []
    keys = dict.fromkeys((r['mode'], r['per_class'], r['strategy']) for r in rows)
    for mode, n, strategy in keys:
        group = [r for r in rows if (r['mode'], r['per_class'], r['strategy']) == (mode, n, strategy)]
        acc = np.array([r['test']['accuracy'] * 100 for r in group])
        summary.append(dict(mode=mode, per_class=n, strategy=strategy, runs=len(group),
                            epochs=adaptation_epochs(strategy), accuracy_mean=float(acc.mean()),
                            accuracy_sd=float(acc.std(ddof=1)) if len(acc) > 1 else 0.,
                            f1_fault_mean=float(np.mean([r['test']['f1_fault'] * 100 for r in group])),
                            paper_workstation=PAPER_WORKSTATION[strategy], paper_pi=PAPER_PI[strategy],
                            gap_to_workstation_pp=float(acc.mean() - PAPER_WORKSTATION[strategy])))
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', type=Path, default=ROOT / 'data/processed/cwru_ims_paper_v2.npz')
    ap.add_argument('--out', type=Path, default=ROOT / 'runs/baseline_paper_v4')
    ap.add_argument('--seeds', default='11,22,33,44,55,66,77,88,99,110')
    ap.add_argument('--per-class', default='150', help='Target train windows/class; 0=all, never zero-shot')
    ap.add_argument('--normalizations', default='domain-train,source-train',
                    help='Section 3.1 specifies StandardScaler; domain-train is our explicit fit-scope assumption. none is an optional ablation')
    ap.add_argument('--training-loss', choices=['keras-bce', 'ce'], default='keras-bce',
                    help='Keras cached-logits BCE compatibility; ce retains historical probability-CE control')
    ap.add_argument('--optimizer', choices=['keras', 'torch'], default='keras',
                    help='Keras epsilon-hat Adam formula; torch retains historical control')
    ap.add_argument('--require-paper-counts', action='store_true', help='Refuse a reduced-data diagnostic run')
    ap.add_argument('--paper-bias-epochs', action='store_true', help='Compatibility flag; 300 is already default')
    args = ap.parse_args(argv)
    seeds = [int(s) for s in args.seeds.split(',')]
    budgets = [int(n) for n in args.per_class.split(',')]
    modes = args.normalizations.split(',')
    if not seeds or len(set(seeds)) != len(seeds) or min(budgets) < 0 or len(set(budgets)) != len(budgets):
        ap.error('Use unique seeds and unique non-negative budgets')
    if len(set(modes)) != len(modes) or any(m not in MODES for m in modes):
        ap.error(f'Normalization choices: {MODES}')
    if args.out.exists():
        ap.error('Output exists. Choose a new --out; prior experiments are never overwritten.')
    with np.load(args.data, allow_pickle=False) as loaded:
        data = dict(loaded)
    meta = json.loads(args.data.with_suffix('.json').read_text())
    audit = audit_dataset(data, meta)
    if args.require_paper_counts and not audit['counts_match_paper']:
        ap.error(f"Cannot reproduce paper counts: source selected {audit['source_selected_per_class']}/class, expected 1600")
    if any(n > audit['target_selected_per_class'] // 2 for n in budgets):
        ap.error('Target training budget exceeds the available 50% training split')
    args.out.mkdir(parents=True)
    config = dict(created_utc=datetime.now(timezone.utc).isoformat(), seeds=seeds, budgets=budgets,
                  modes=modes, primary_mode='domain-train' if 'domain-train' in modes else modes[0],
                  normalization_method='StandardScaler (paper Section 3.1); fit scope is an implementation assumption',
                  data_sha256=sha256(args.data), data_metadata=meta,
                  audit=audit, torch=torch.__version__, numpy=np.__version__, python=sys.version,
                  platform=platform.platform(), device='cpu', validation_selection='none; fixed final epoch',
                  source_epochs=100, bias_epochs=300, weight_bias_epochs=100,
                  training_loss=args.training_loss, optimizer=args.optimizer,
                  keras_compatibility='Cached softmax logits BCE and epsilon-hat Adam; authors original code/version unavailable',
                  code_sha256={str(p.relative_to(ROOT)): sha256(p) for p in
                               [Path(__file__), ROOT / 'baseline/paper_baseline.py',
                                ROOT / 'src/bearing_tl/model.py', ROOT / 'src/bearing_tl/experiment.py',
                                ROOT / 'scripts/prepare_data.py', ROOT / 'baseline/keras_compatibility.py']})
    (args.out / 'config.json').write_text(json.dumps(config, indent=2))
    print('Data audit:', json.dumps(audit, ensure_ascii=False), flush=True)
    rows = []
    for mode in modes:
        for n in budgets:
            for seed in seeds:
                result = run_seed(data, seed, mode, n, args.out / mode / f'n{n}' / f'seed_{seed}',
                                  args.training_loss, args.optimizer)
                rows.extend(result)
                print(f'{mode} n/class={n} seed={seed}: ' + ', '.join(
                    f"{r['strategy']}={100*r['test']['accuracy']:.2f}" for r in result), flush=True)
    summary = summarise(rows)
    (args.out / 'summary.json').write_text(json.dumps(dict(config=config, summary=summary), indent=2))
    print(f'Completed: {args.out / "summary.json"}', flush=True)


if __name__ == '__main__':
    main()
