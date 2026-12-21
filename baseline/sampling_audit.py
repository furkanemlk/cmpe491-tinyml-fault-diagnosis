"""Sampling sensitivity, never an inverse recovery of the authors' manifest.

Six source hypotheses and four target sampling policies, one factor at a time.
Every prespecified condition is published; no paper/test accuracy optimization.
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
os.environ.setdefault('KERAS_HOME', str(ROOT / '.cache/keras'))
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'novelty'))
import numpy as np
import tensorflow as tf
from scipy.io import loadmat
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from bearing_tl.features import extract_features, nonoverlap_windows
from tensorflow_audit import model, fit, splits, variables_for, SEEDS, STRATEGIES
from study_components import scaler_record, apply_transform
from paired_study import scores

SOURCES = (
    ('de20k_all', 'DE', 20000, False),
    ('fe20k_all', 'FE', 20000, False),
    ('de20k_center6', 'DE', 20000, True),
    ('de2k_all', 'DE', 2000, False),
    ('fe2k_all', 'FE', 2000, False),
    ('de2k_center6', 'DE', 2000, True),
)
TARGETS = ('random', 'first', 'last', 'evenly-spaced')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False))


def source_arrays(raw, sensor, window, centered):
    xs, ys, ids, inventory = [], [], [], []
    for entry in json.loads((raw / 'manifest.json').read_text()):
        path = raw / entry['file']
        assert digest(path) == entry['sha256']
        mat = loadmat(path)
        label, load = entry['label'], int(entry['original_label'].rsplit('_', 1)[1])
        own_prefix = 'X' + path.stem.zfill(3) + '_'
        channels = []
        for key, values in mat.items():
            if key.endswith('_time'):
                values = np.asarray(values).ravel()
                channels.append(dict(key=key, samples=len(values), windows20000=len(values)//20000,
                                     own_record=key.startswith(own_prefix), sha256=hashlib.sha256(values.tobytes()).hexdigest()))
        inventory.append(dict(file=entry['file'], original_label=entry['original_label'], channels=channels))
        if label == 0 and load != 0:
            continue  # Section2.3 H definition, never relabel other loads as H.
        if label and centered and '@6_' not in entry['original_label']:
            continue
        key = own_prefix + sensor + '_time'
        if key not in mat:
            raise ValueError(f'Missing own sensor channel: {path}/{key}')
        x = extract_features(nonoverlap_windows(mat[key], window))
        xs.extend(x)
        ys.extend([label] * len(x))
        ids.extend(f'CWRU/{path.name}/{key}/{i*window}:{(i+1)*window}' for i in range(len(x)))
    assert len(set(ids)) == len(ids)
    return dict(x=np.asarray(xs), y=np.asarray(ys), ids=np.asarray(ids)), inventory


def target_splits(y, seed, policy):
    if policy == 'random':
        return splits(y, seed, 300)
    selected = []
    for c in (0, 1):
        available = np.flatnonzero(y == c)
        if len(available) < 300:
            raise ValueError('Need300 distinct target observations/class')
        chosen = available[:300] if policy == 'first' else available[-300:] if policy == 'last' else available[np.linspace(0, len(available)-1, 300, dtype=int)]
        selected.extend(chosen)
    selected = np.asarray(selected)
    train, rest = train_test_split(selected, test_size=.5, stratify=y[selected], random_state=seed)
    val, test = train_test_split(rest, test_size=.6, stratify=y[rest], random_state=seed)
    return train, val, test


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=ROOT / 'runs/sampling_audit_v1')
    p.add_argument('--seeds', default=','.join(map(str, SEEDS)))
    args = p.parse_args()
    if args.out.exists():
        p.error('Choose a fresh output path')
    args.out.mkdir(parents=True)
    seeds = list(map(int, args.seeds.split(',')))
    assert len(seeds) == len(set(seeds))
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.experimental.enable_op_determinism()
    tf.get_logger().setLevel('ERROR')
    original = dict(np.load(ROOT/'data/processed/cwru_ims_paper_v2.npz', allow_pickle=False))
    tx, ty = original['target_x'], original['target_y']
    config = dict(seeds=seeds, sources=SOURCES, target_policies=TARGETS,
                  design='One factor at a time: all sources with random target; de20k_all with other target policies',
                  source_epochs=100, adaptation_epochs='100 W+B;300 bias', normalization='Separate TRAIN-only StandardScalers',
                  source_healthy='1797rpm only', selection='None. All conditions reported; paper and test accuracy never select a manifest',
                  target_policy_note='first/last mean first/last300 per MAD class, then random50/20/30; NOT a future test',
                  deviations={'fe': 'Sensor channel not specified by authors; FE signal in same public files',
                              'center6': 'Only centered outer-race faults, not an author-confirmed file selection',
                              '2k': '2000 instead of stated20000 points: diagnostic deviation, NOT paper replication'},
                  author_manifest_recovered=False, prior_benchmark_exposure=True,
                  manifest_sha256=digest(ROOT/'data/raw/cwru/manifest.json'),
                  target_data_sha256=digest(ROOT/'data/processed/cwru_ims_paper_v2.npz'),
                  code_sha256={str(f.relative_to(ROOT)):digest(f) for f in [Path(__file__),ROOT/'baseline/tensorflow_audit.py',ROOT/'src/bearing_tl/features.py']})
    write(args.out/'config.json', config)  # Freeze design before training.
    rows, checked, reference_matches = [], 0, 0
    for name, sensor, window, centered in SOURCES:
        data, inventory = source_arrays(ROOT/'data/raw/cwru', sensor, window, centered)
        np.savez_compressed(args.out/f'{name}.npz', **data)
        if name == 'de20k_all':
            write(args.out/'channel_inventory.json', inventory)
            for key in ('x','y','ids'):
                np.testing.assert_array_equal(data[key], original['source_'+key])
        for seed in seeds:
            tf.keras.backend.clear_session()
            tf.keras.utils.set_random_seed(seed)
            sx, sy = data['x'], data['y']
            st, sv, se = splits(sy, seed, 1600)
            scs = scaler_record(StandardScaler().fit(sx[st]))
            source = model()
            history = fit(source, source.trainable_variables, apply_transform(sx[st],scs).astype('float32'), sy[st],100,seed)
            source_weights = [w.copy() for w in source.get_weights()]
            trial = args.out/name/f'seed_{seed}'
            trial.mkdir(parents=True)
            source.save_weights(trial/'source.weights.h5')
            source_groups = dict(zip(('train','val','test'), (st,sv,se)))
            policies = TARGETS if name == 'de20k_all' else ('random',)
            for policy in policies:
                tt,tv,te = target_splits(ty,seed+1000,policy)
                sct = scaler_record(StandardScaler().fit(tx[tt]))
                folder = trial/policy
                folder.mkdir()
                split = dict(source_counts=np.bincount(sy,minlength=2).tolist(),
                             source_train_counts=np.bincount(sy[st],minlength=2).tolist(),
                             source_scaler=scs, target_scaler=sct, source_history=history,
                             source_ids={k:data['ids'][v].tolist() for k,v in source_groups.items()},
                             target_ids={k:original['target_ids'][v].tolist() for k,v in zip(('train','val','test'),(tt,tv,te))})
                write(folder/'splits.json',split)
                for strategy in STRATEGIES:
                    tf.keras.utils.set_random_seed(seed+100)
                    net = model()
                    net.set_weights(source_weights)
                    parameters = variables_for(net,strategy)
                    epochs = 0 if strategy=='none' else 300 if strategy.endswith('bias') else 100
                    scaler = scs if strategy=='none' else sct
                    transform = lambda x: apply_transform(x,scaler).astype('float32')
                    hist = fit(net,parameters,transform(tx[tt]),ty[tt],epochs,seed+200) if epochs else []
                    probabilities = net(transform(tx[te]),training=False).numpy()
                    val = net(transform(tx[tv]),training=False).numpy()
                    row = dict(source=name,target_policy=policy,seed=seed,strategy=strategy,epochs=epochs,
                               source_counts=split['source_counts'],source_train_counts=split['source_train_counts'],
                               test=scores(probabilities.argmax(1),ty[te]),validation=scores(val.argmax(1),ty[tv]),
                               test_labels=ty[te].tolist(),test_probabilities=probabilities.tolist(),history=hist)
                    net.save_weights(folder/f'{strategy}.weights.h5')
                    write(folder/f'{strategy}.json',row)
                    # Reopen persisted weights and check every test prediction.
                    loaded=model()
                    loaded.load_weights(folder/f'{strategy}.weights.h5')
                    np.testing.assert_allclose(loaded(transform(tx[te]),training=False).numpy(),probabilities,atol=1e-6,rtol=0)
                    allowed={id(v) for v in parameters}
                    for v,w in zip(net.weights,source_weights):
                        if id(v) not in allowed:
                            np.testing.assert_array_equal(v.numpy(),w)
                    for groups in (source_groups,dict(zip(('train','val','test'),(tt,tv,te)))):
                        flattened=np.concatenate(list(groups.values()))
                        assert len(flattened)==len(set(flattened))
                    if name=='de20k_all' and policy=='random':
                        old=json.loads((ROOT/f'runs/tensorflow_audit_v1/seed_{seed}/{strategy}.json').read_text())
                        np.testing.assert_allclose(probabilities,old['test_probabilities'],rtol=0,atol=1e-6)
                        reference_matches+=1
                    rows.append(row)
                    checked+=1
                print(f'{name} / {policy} / seed{seed}: '+', '.join(f"{r['strategy']}={100*r['test']['accuracy']:.2f}" for r in rows[-5:]),flush=True)
                write(args.out/'rows.json',rows)
    summary=[]
    for a,b,c in dict.fromkeys((r['source'],r['target_policy'],r['strategy']) for r in rows):
        group=[r for r in rows if (r['source'],r['target_policy'],r['strategy'])==(a,b,c)]
        v=np.array([r['test']['accuracy']*100 for r in group])
        summary.append(dict(source=a,target_policy=b,strategy=c,runs=len(group),accuracy_mean=float(v.mean()),accuracy_sd=float(v.std(ddof=1)),
                            validation_mean=float(np.mean([r['validation']['accuracy']*100 for r in group])),source_counts=group[0]['source_counts']))
    write(args.out/'summary.json',summary)
    write(args.out/'verification.json',dict(verified_saved_models=checked,native_reference_matches=reference_matches,
          author_manifest_recovered=False,checks=['SHA256 raw files','Own MAT channel prevents99.mat alias duplication',
          'Reference DE features identical','Disjoint windows/splits','TRAIN-only scalers','Saved weight probabilities',
          'Frozen parameters unchanged','No selection by paper/test proximity']))


if __name__=='__main__':
    main()
