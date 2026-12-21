"""Bounded exploratory search beyond the locked strong baseline.

The old study's exact episodes are reused, without retraining/replacing any
baseline. Hyperparameters use only stratified labeled-TRAIN cross-validation.
"""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(name, '1')
import joblib
import numpy as np
import sklearn
from sklearn.metrics import confusion_matrix, f1_score
from structured_reference_components import METHODS, CS, GAMMA_FACTORS, StructuredReferenceClassifier
from study_components import pick_budget

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT/'runs/strong_baseline_novelty_v1'


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def metrics(pred, y):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(accuracy=float(np.mean(pred == y)), f1_fault=float(f1_score(y, pred, zero_division=0)),
                recall_fault=float(tp/max(1, tp+fn)), false_alarm=float(fp/max(1, tn+fp)),
                confusion_matrix=[[int(tn), int(fp)], [int(fn), int(tp)]])


def episode(parent, case, seed, budget, data):
    folder = parent/case/f'seed_{seed}'
    split = read(folder/'splits.json')
    lookup = {v: i for i, v in enumerate(data['target_ids'])}
    groups = {g: np.asarray([lookup[v] for v in split['target_'+g+'_ids']]) for g in ('train', 'val', 'test')}
    healthy = np.asarray([lookup[v] for v in split['calibration_ids']])
    pick = pick_budget(groups['train'], data['target_y'], budget, seed)
    base = read(folder/f'n{budget}'/'conv_labeled/result.json')
    assert data['target_ids'][pick].tolist() == base['labeled_ids']
    assert not set(healthy)&set(np.concatenate(list(groups.values())))
    assert np.all(data['target_y'][healthy] == 0)
    assert len(set(np.concatenate(list(groups.values())))) == sum(map(len, groups.values()))
    return split, groups, healthy, pick


def compact(row):
    return {k: v for k, v in row.items() if k not in ('selection', 'folds', 'test_scores', 'validation_scores',
        'test_labels', 'labeled_ids', 'calibration_ids', 'train_ids', 'test_ids', 'validation_ids')}


def summarize(rows):
    output = []
    for case, budget, method in dict.fromkeys((r['dataset'], r['per_class'], r['method']) for r in rows):
        group = [r for r in rows if (r['dataset'], r['per_class'], r['method']) == (case, budget, method)]
        summary = dict(dataset=case, per_class=budget, method=method, runs=len(group))
        for key in ('accuracy', 'f1_fault', 'recall_fault', 'false_alarm'):
            values = [100*r['test'][key] for r in group]
            summary[key+'_mean'] = float(np.mean(values))
            summary[key+'_sd'] = float(np.std(values, ddof=1)) if len(group)>1 else 0.
        summary['seconds_mean'] = float(np.mean([r['adaptation_setup_seconds'] for r in group]))
        summary['disk_bytes_mean'] = float(np.mean([r['joblib_disk_bytes'] for r in group]))
        output.append(summary)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', type=Path, default=PARENT)
    parser.add_argument('--out', type=Path, default=ROOT/'runs/structured_reference_v1')
    parser.add_argument('--cases', default='ims_strong,cwru_load,severity_de,severity_fe')
    parser.add_argument('--budgets', default='5,10,150')
    parser.add_argument('--seeds', default='711,722,733,744,755,766,777,788,799,810')
    args = parser.parse_args()
    old = read(args.parent/'config.json')
    cases, budgets, seeds = args.cases.split(','), list(map(int, args.budgets.split(','))), list(map(int, args.seeds.split(',')))
    assert set(cases)<=set(old['cases']) and set(budgets)<=set(old['budgets']) and set(seeds)<=set(old['seeds'])
    if args.out.exists():
        parser.error('Fresh output required; existing experiments are preserved')
    args.out.mkdir(parents=True)
    code = [Path(__file__), ROOT/'novelty/structured_reference_components.py', ROOT/'novelty/study_components.py']
    config = dict(date='2026-10-22', cases=cases, budgets=budgets, seeds=seeds, methods=METHODS,
        parent=str(args.parent), parent_rows_sha256=digest(args.parent/'rows.json'),
        parent_config_sha256=digest(args.parent/'config.json'),
        parent_verification_sha256=digest(args.parent/'independent_verification.json'),
        data={c: old['data'][c] for c in cases}, code_sha256={str(p.relative_to(ROOT)): digest(p) for p in code},
        primary_candidate='healthy_direction_radius_logistic',
        prespecified_contrasts=[['whiten_log_svm', 'healthy_log_svm'],
            ['healthy_direction_radius_logistic', 'healthy_radius_logistic'],
            ['healthy_quadratic_logistic', 'healthy_direction_radius_logistic'],
            ['whiten_linear_logistic', 'healthy_diag_logistic'],
            ['healthy_quadratic_logistic', 'whiten_linear_logistic']],
        regularization_C=CS, gamma_factors=GAMMA_FACTORS,
        selection='Labeled TRAIN 3fold CV balanced error, then sigmoid-margin Brier, then fixed grid order; every fold refits all preprocessing',
        svm_probability_note='Sigmoid of uncalibrated SVM margin; not a calibrated posterior; used only as fixed TRAIN-CV tie-break',
        training='All reference methods use same labeled TRAIN+known-healthy reference with balanced class weights. Target-only SVM is no-reference control.',
        time_scope='Preprocessing + complete TRAIN-CV + final fitting; excludes disk saving and held-out prediction',
        memory_scope='Serialized joblib disk bytes, not runtime/device/peak RAM', sklearn_version=sklearn.__version__,
        limitations=['Exploratory extension on previously inspected benchmark; not unseen confirmatory evaluation.',
            'IMS labels use MAD>.06 and MAD is an input feature.',
            'No author checkpoint/processed CSV; strong baseline changes the original training protocol.',
            'CWRU controls are one engineered-fault rig, not independent machines.',
            'Healthy calibration is additional known-health information, not an entirely label-free system.',
            'Established covariance/SVM/logistic methods; new scientific novelty not established.'], exact_author_replication=False)
    write(args.out/'config.json', config)
    rows = []
    for case in cases:
        path = config['data'][case]
        assert digest(path['path']) == path['sha256']
        data = dict(np.load(path['path'], allow_pickle=False))
        x, y = data['target_x'], data['target_y']
        for seed in seeds:
            for budget in budgets:
                split, groups, cal, pick = episode(args.parent, case, seed, budget, data)
                for method in METHODS:
                    directory = args.out/case/f'seed_{seed}'/f'n{budget}'/method
                    directory.mkdir(parents=True)
                    start = time.perf_counter()
                    head = StructuredReferenceClassifier(method, seed+900).fit(x[pick], y[pick], x[cal])
                    elapsed = time.perf_counter()-start
                    joblib.dump(head, directory/'classifier.joblib')
                    test, val = head.predict_proba(x[groups['test']]), head.predict_proba(x[groups['val']])
                    loaded = joblib.load(directory/'classifier.joblib')
                    np.testing.assert_array_equal(loaded.predict(x[groups['test']]), head.predict(x[groups['test']]))
                    has_reference = not method.startswith('target')
                    training = np.concatenate((pick, cal)) if has_reference else pick
                    row = dict(dataset=case, seed=seed, per_class=budget, method=method,
                        chosen=head.chosen, selection=head.selection, folds=head.folds,
                        labeled_ids=data['target_ids'][pick].tolist(),
                        calibration_ids=data['target_ids'][cal].tolist() if has_reference else [],
                        train_ids=data['target_ids'][training].tolist(),
                        test_ids=data['target_ids'][groups['test']].tolist(),
                        validation_ids=data['target_ids'][groups['val']].tolist(),
                        train_counts=np.bincount(y[training], minlength=2).tolist(),
                        calibration_count=len(cal) if has_reference else 0,
                        adaptation_setup_seconds=elapsed, joblib_disk_bytes=(directory/'classifier.joblib').stat().st_size,
                        support_vectors=int(len(head.classifier.support_)) if method.endswith('svm') else None,
                        test=metrics(head.predict(x[groups['test']]), y[groups['test']]),
                        validation=metrics(head.predict(x[groups['val']]), y[groups['val']]),
                        test_scores=test.tolist(), validation_scores=val.tolist(), test_labels=y[groups['test']].tolist())
                    write(directory/'result.json', row)
                    rows.append(compact(row))
                print('FIT', case, seed, 'n'+str(budget), 'all'+str(len(METHODS))+'methods', flush=True)
            write(args.out/'rows.json', rows)
    expected = len(cases)*len(budgets)*len(seeds)*len(METHODS)
    assert len(rows) == expected
    write(args.out/'summary.json', summarize(rows))
    write(args.out/'inline_verification.json', dict(results=expected, all_saved_classifiers_reloaded=True,
        all_prespecified_methods_and_seeds_retained=True, exact_parent_episodes=True))
    print('COMPLETE', expected, flush=True)


if __name__ == '__main__':
    main()
