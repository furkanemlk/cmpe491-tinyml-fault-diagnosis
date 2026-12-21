"""Read-only model audit: fit/generalization gap, reuse, raw overlap, label rule.

No classifiers are fitted or selected. Original run artifacts remain unchanged.
"""
import argparse
import sys
from pathlib import Path

from structured_reference_study import ROOT, np, joblib, read, write, digest, episode, metrics


def record(identity):
    # CWRU/<file>/<sensor>/<start>:<stop>; IMS/<test>/<timestamp>/<channel>
    return '/'.join(identity.split('/')[:3]) if identity.startswith('CWRU/') else identity


def overlap_count(train, test):
    if not all(v.startswith('CWRU/') for v in train+test):
        return None
    windows = {}
    for identity in train:
        start, stop = map(int, identity.rsplit('/', 1)[1].split(':'))
        windows.setdefault(record(identity), []).append((start, stop))
    return sum(any(a < stop and start < b for a, b in windows.get(record(identity), []))
        for identity in test for start, stop in [tuple(map(int, identity.rsplit('/', 1)[1].split(':'))) ])


def exact_feature_matches(x, tx):
    seen = {row.tobytes() for row in np.ascontiguousarray(x, dtype='float64')}
    return sum(row.tobytes() in seen for row in np.ascontiguousarray(tx, dtype='float64'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, default=ROOT/'runs/structured_reference_v1')
    p.add_argument('--out', type=Path, default=ROOT/'reports/structured_reference_v1/generalization_audit.json')
    p.add_argument('--cnn', action='store_true', help='Also reload prior Conv baseline for training scores')
    args = p.parse_args()
    if args.out.exists():
        p.error('Fresh audit path required')
    cfg = read(args.run/'config.json'); parent = Path(cfg['parent'])
    for file, sha in cfg['code_sha256'].items():
        assert digest(ROOT/file) == sha
    if args.cnn:
        sys.path.insert(0, str(ROOT/'baseline'))
        from accuracy_level_study import tf, model
        tf.get_logger().setLevel('ERROR')
    rows, summaries, populations = [], [], []
    primary = cfg['primary_candidate']
    for case, description in cfg['data'].items():
        assert digest(description['path']) == description['sha256']
        data = dict(np.load(description['path'], allow_pickle=False))
        x, y, ids = data['target_x'], data['target_y'], data['target_ids']
        unique_test, records, all_pool = set(), set(), set()
        for seed in cfg['seeds']:
            for budget in cfg['budgets']:
                split, groups, cal, pick = episode(parent, case, seed, budget, data)
                directory = args.run/case/f'seed_{seed}'/f'n{budget}'/primary
                previous = read(directory/'result.json')
                head = joblib.load(directory/'classifier.joblib')
                training = np.concatenate((pick, cal))
                train_ids, test_ids = ids[training].tolist(), ids[groups['test']].tolist()
                unique_test.update(test_ids)
                records.update(record(v) for v in test_ids)
                all_pool.update(ids[np.concatenate(list(groups.values()))].tolist())
                reused = len(set(train_ids)&set(test_ids))
                raw_overlap = overlap_count(train_ids, test_ids)
                duplicates = exact_feature_matches(x[training], x[groups['test']])
                assert reused == duplicates == 0
                assert raw_overlap in (None, 0)
                train = metrics(head.predict(x[pick]), y[pick])
                aug = metrics(head.predict(x[training]), y[training])
                val = metrics(head.predict(x[groups['val']]), y[groups['val']])
                test = metrics(head.predict(x[groups['test']]), y[groups['test']])
                assert val == previous['validation'] and test == previous['test']
                row = dict(dataset=case, seed=seed, per_class=budget,
                    labeled_train_accuracy=train['accuracy'], augmented_train_accuracy=aug['accuracy'],
                    augmented_train_balanced_accuracy=(aug['recall_fault']+1-aug['false_alarm'])/2,
                    selected_cv_balanced_accuracy=1-previous['chosen']['cv_balanced_error'],
                    validation_accuracy=val['accuracy'], test_accuracy=test['accuracy'],
                    train_test_gap_pp=100*(train['accuracy']-test['accuracy']),
                    labeled_count=len(pick), calibration_count=len(cal), test_count=len(test_ids),
                    test_id_overlap=reused, exact_feature_duplicates=duplicates,
                    overlapping_raw_intervals=raw_overlap,
                    shared_train_test_record_count=len(set(map(record, train_ids))&set(map(record, test_ids))) if case!='ims_strong' else 0,
                    test_record_count=len(set(map(record, test_ids))) if case!='ims_strong' else None)
                if args.cnn:
                    folder = parent/case/f'seed_{seed}'/f'n{budget}'/'conv_labeled'
                    old = read(folder/'result.json')
                    tf.keras.backend.clear_session()
                    net = model(); net.load_weights(folder/'model.weights.h5')
                    def predict(indices):
                        z = ((x[indices]-np.asarray(old['scaler']['mean']))/np.asarray(old['scaler']['scale'])).astype('float32')
                        return net(z, training=False).numpy().argmax(1)
                    row.update(baseline_labeled_train_accuracy=float(np.mean(predict(pick)==y[pick])),
                        baseline_validation_accuracy=old['validation']['accuracy'],
                        baseline_test_accuracy=old['test']['accuracy'])
                    assert metrics(predict(groups['test']), y[groups['test']]) == old['test']
                rows.append(row)
        populations.append(dict(dataset=case, test_predictions_per_budget=len(cfg['seeds'])*180,
            unique_test_windows=len(unique_test), target_pool_union=len(all_pool),
            unique_test_record_sensor_pairs=len(records) if case!='ims_strong' else None,
            known_health_extra_information=True,
            mad_rule_matches_all_target_labels=bool(np.all((x[:, 2]>.06).astype(int)==y)) if case=='ims_strong' else None))
        print('AUDITED', case, flush=True)
    keys = ['labeled_train_accuracy', 'augmented_train_accuracy', 'augmented_train_balanced_accuracy',
        'selected_cv_balanced_accuracy', 'validation_accuracy', 'test_accuracy', 'train_test_gap_pp',
        'calibration_count', 'shared_train_test_record_count']
    if args.cnn:
        keys += ['baseline_labeled_train_accuracy', 'baseline_validation_accuracy', 'baseline_test_accuracy']
    for case in cfg['cases']:
        for budget in cfg['budgets']:
            group = [r for r in rows if (r['dataset'], r['per_class']) == (case, budget)]
            summary = dict(dataset=case, per_class=budget, runs=len(group))
            for key in keys:
                values = np.asarray([r[key] for r in group])
                factor = 100 if key.endswith('accuracy') else 1
                summary[key+'_mean'] = float(values.mean()*factor)
                summary[key+'_sd'] = float(values.std(ddof=1)*factor)
            summary['test_perfect_seeds'] = sum(r['test_accuracy']==1 for r in group)
            summary['no_same_id_exact_feature_or_raw_interval_overlap'] = all(r['test_id_overlap']==r['exact_feature_duplicates']==0 and r['overlapping_raw_intervals'] in (None, 0) for r in group)
            summaries.append(summary)
    write(args.out, dict(date='2026-10-22', audit_code_sha256=digest(Path(__file__)),
        new_models_trained=0, classifiers_reloaded=len(rows), baseline_classifiers_reloaded=len(rows) if args.cnn else 0,
        population=populations, summary=summaries, rows=rows,
        interpretation=['No detected within-episode exact duplicate/raw interval overlap is not proof of no leakage.',
            'Same physical target recordings/rig span phases in CWRU; adjacent windows remain correlated.',
            'Repeated historical test inspection allows benchmark overfitting despite train-only hyperparameter CV.',
            'Selected CV scores are selection-biased; not an independent generalization estimate.',
            'Zero observed errors does not imply zero population error; repeats are not independent machines.',
            'MAD-rule match is a label-definition audit, not a learned classifier result.']))
    print(args.out, flush=True)


if __name__ == '__main__':
    main()
