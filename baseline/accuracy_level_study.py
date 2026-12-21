"""Validation-selected numerical accuracy study, NOT exact paper replication.

The fixed search contains three source protocols and six Dense schedules each.
Only target TRAIN and VAL are accessed during search. A separate command freezes
the choice before evaluating every prespecified evaluation seed and comparator.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from tensorflow_audit import tf, np, model, fit, splits, variables_for, STRATEGIES
from prepare_data import cwru_rows
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score

SEARCH_SEEDS = (11, 22, 33)
EVALUATION_SEEDS = (711, 722, 733, 744, 755, 766, 777, 788, 799, 810)
SOURCES = (('h0', 100), ('all_loads', 100), ('all_loads', 300))
LEARNING_RATES = (.001, .003)
DENSE_EPOCHS = (100, 300, 600)
PAPER = dict(none=77.22, dense_wb=97.77, conv_wb=98.88,
             dense_bias=71.11, conv_bias=82.77)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path = Path(path)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def record(scaler):
    return dict(mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(),
                n_fit=int(scaler.n_samples_seen_))


def transform(x, scaler):
    return ((x - np.asarray(scaler['mean'])) / np.asarray(scaler['scale'])).astype('float32')


def reset(seed):
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)


def fit_snapshots(net, variables, x, labels, checkpoints, seed, learning_rate):
    loss_fn = tf.keras.losses.BinaryCrossentropy()
    optimizer = tf.keras.optimizers.Adam(learning_rate, epsilon=1e-7)
    optimizer.build(variables)

    @tf.function(input_signature=[tf.TensorSpec([None, 10], tf.float32),
                                  tf.TensorSpec([None, 2], tf.float32)])
    def step(bx, by):
        with tf.GradientTape() as tape:
            loss = loss_fn(by, net(bx, training=True))
        gradients = tape.gradient(loss, variables)
        optimizer.apply_gradients(zip(gradients, variables))
        return loss

    y = np.eye(2, dtype='float32')[labels]
    rng = np.random.default_rng(seed)
    snapshots, history = {}, []
    for epoch in range(1, max(checkpoints) + 1):
        order = rng.permutation(len(x))
        total = 0.
        for start in range(0, len(order), 128):
            indices = order[start:start + 128]
            loss = float(step(x[indices], y[indices]))
            if not np.isfinite(loss):
                raise FloatingPointError('Nonfinite training loss')
            total += loss * len(indices)
        history.append(total / len(x))
        if epoch in checkpoints:
            snapshots[epoch] = [w.copy() for w in net.get_weights()]
    return snapshots, history


def load_target():
    path = ROOT / 'data/processed/cwru_ims_paper_v2.npz'
    data = dict(np.load(path, allow_pickle=False))
    assert np.array_equal(data['target_y'], (data['target_x'][:, 2] > .06).astype(int))
    return data


def groups(labels, seed, cap):
    result = dict(zip(('train', 'val', 'test'), splits(labels, seed, cap)))
    indices = np.concatenate(list(result.values()))
    assert len(indices) == len(set(indices.tolist()))
    return result


def source_data(data, pool):
    keep = (np.ones(len(data['y']), dtype=bool) if pool == 'all_loads' else
            ((data['y'] == 1) | np.char.startswith(data['ids'], 'CWRU/97.mat/')))
    return {key: value[keep] for key, value in data.items()}


def source_training(data, pool, epochs, seed, directory):
    sd = source_data(data, pool)
    sg = groups(sd['y'], seed, 1600)
    scaler = StandardScaler().fit(sd['x'][sg['train']])
    reset(seed)
    net = model()
    assert net.count_params() == 2498
    history = fit(net, net.trainable_variables,
                  scaler.transform(sd['x'][sg['train']]).astype('float32'),
                  sd['y'][sg['train']], epochs, seed)
    directory.mkdir(parents=True)
    path = directory / 'source.weights.h5'
    net.save_weights(path)
    meta = dict(pool=pool, epochs=epochs, seed=seed, weights_sha256=digest(path),
                counts=np.bincount(sd['y'], minlength=2).tolist(),
                train_counts=np.bincount(sd['y'][sg['train']], minlength=2).tolist(),
                scaler=record(scaler), history=history,
                ids={key: sd['ids'][values].tolist() for key, values in sg.items()})
    write(directory / 'source.json', meta)
    return net.get_weights(), meta


def validation(net, x, labels):
    output = net(x, training=False)
    return dict(accuracy=float(np.mean(output.numpy().argmax(1) == labels)),
                loss=float(tf.keras.losses.BinaryCrossentropy()(np.eye(2)[labels], output)))


def feature_probe(weights, target, tg, source_scaler, target_scaler):
    reset(99)
    net = model()
    net.set_weights(weights)
    encoder = tf.keras.Model(net.inputs, net.get_layer('fc1').input)
    result = {}
    for name, scaler in [('source', source_scaler), ('target', target_scaler)]:
        tx = encoder(transform(target['target_x'][tg['train']], scaler), training=False).numpy()
        vx = encoder(transform(target['target_x'][tg['val']], scaler), training=False).numpy()
        scale = StandardScaler().fit(tx)
        probe = LogisticRegression(C=1., max_iter=2000).fit(scale.transform(tx), target['target_y'][tg['train']])
        result[name] = dict(train_zero_fraction=float(np.mean(tx == 0)),
                            train_feature_rank=int(np.linalg.matrix_rank(tx)),
                            logistic_validation_accuracy=float(probe.score(scale.transform(vx), target['target_y'][tg['val']])))
    return result


def candidate_name(pool, source_epochs, lr, epochs):
    return f'{pool}_source{source_epochs}_lr{lr:g}_dense{epochs}'


def prepare(out):
    if out.exists():
        raise RuntimeError('Fresh output required')
    out.mkdir(parents=True)
    rows = cwru_rows(ROOT / 'data/raw/cwru', 20000)
    data = {key: np.asarray([r[column] for r in rows]) for key, column in [('x', 'x'), ('y', 'y'), ('ids', 'id')]}
    assert len(set(data['ids'])) == len(data['ids'])
    # Extract from checksum-verified original channels, including X099 in 99.mat.
    assert any('/X099_DE_time/' in x for x in data['ids'])
    np.savez_compressed(out / 'source.npz', **data)
    config = dict(date='2026-10-22', parameters=2498, framework='Native TensorFlow/Keras BCE and Adam',
                  tensorflow=tf.__version__, keras=tf.keras.__version__,
                  sources=SOURCES, learning_rates=LEARNING_RATES, dense_epochs=DENSE_EPOCHS,
                  search_seeds=SEARCH_SEEDS, evaluation_seeds=EVALUATION_SEEDS,
                  target='IMS test3 channel3, 300 observations/class, 150/60/90 split/class',
                  batch_size=128, source_learning_rate=.001, source_window=20000,
                  normalization='Separate TRAIN-only StandardScalers; no extra healthy calibration',
                  source_file_sha256=digest(out / 'source.npz'),
                  raw_manifest_sha256=digest(ROOT / 'data/raw/cwru/manifest.json'),
                  target_data_sha256=digest(ROOT / 'data/processed/cwru_ims_paper_v2.npz'),
                  code_sha256={str(p.relative_to(ROOT)): digest(p) for p in [Path(__file__), ROOT/'baseline/tensorflow_audit.py', ROOT/'scripts/prepare_data.py', ROOT/'src/bearing_tl/features.py']},
                  selection='One global Dense protocol: highest mean validation accuracy across all search seeds, then lowest mean native BCE, then shorter training and lexicographic ID. No test or paper accuracy used.',
                  test_access='Search never evaluates target TEST. Separate evaluate command requires persisted frozen selection.',
                  success_criterion='Evaluate frozen choice on all ten seeds; Dense mean>=97.77 and Conv mean>=98.88 are descriptive goals, not selection criteria.',
                  control='h0 source100 with exact local standard schedules; original outputs untouched',
                  exact_paper_replication=False, author_manifest_recovered=False,
                  limitations=['h0 has only6+6 training windows, not original800+800.',
                               'all_loads includes H at other loads, unlike original H=1797rpm.',
                               'Source300, Dense300/600 or lr.003 are explicitly different schedules.',
                               'IMS labels are MAD>.06 while MAD is also an input feature.',
                               'This historical random-window benchmark was explored previously; different seeds are not independent machine validation.'])
    write(out / 'config.json', config)
    return data


def search(out):
    data = prepare(out)
    target = load_target()
    rows = []
    for seed in SEARCH_SEEDS:
        tg = groups(target['target_y'], seed + 1000, 300)
        sc = record(StandardScaler().fit(target['target_x'][tg['train']]))
        for pool, source_epochs in SOURCES:
            directory = out/'search'/f'seed_{seed}'/f'{pool}_source{source_epochs}'
            weights, source = source_training(data, pool, source_epochs, seed, directory)
            write(directory/'target_split.json', dict(scaler=sc, ids={key:target['target_ids'][values].tolist() for key,values in tg.items()}))
            write(directory/'feature_probe.json', feature_probe(weights,target,tg,source['scaler'],sc))
            for lr in LEARNING_RATES:
                reset(seed + 100)
                net = model()
                net.set_weights(weights)
                snapshots, history = fit_snapshots(net, variables_for(net,'dense_wb'),
                    transform(target['target_x'][tg['train']],sc), target['target_y'][tg['train']],
                    DENSE_EPOCHS, seed+200, lr)
                write(directory/f'lr{lr:g}_history.json',history)
                for epochs,values in snapshots.items():
                    net.set_weights(values)
                    name = candidate_name(pool,source_epochs,lr,epochs)
                    path = directory/f'{name}.weights.h5'
                    net.save_weights(path)
                    for layer in ('conv1','conv2'):
                        offset=0 if layer=='conv1' else 2
                        for a,b in zip(net.get_layer(layer).get_weights(),weights[offset:offset+2]):
                            np.testing.assert_array_equal(a,b)
                    row=dict(candidate=name,seed=seed,pool=pool,source_epochs=source_epochs,
                             learning_rate=lr,epochs=epochs,weights_sha256=digest(path),
                             validation=validation(net,transform(target['target_x'][tg['val']],sc),target['target_y'][tg['val']]))
                    rows.append(row)
            write(out/'search_rows.json',rows)
            current=[r for r in rows if r['seed']==seed and r['pool']==pool and r['source_epochs']==source_epochs]
            print('VALIDATION',seed,pool,source_epochs,[(r['learning_rate'],r['epochs'],round(100*r['validation']['accuracy'],2)) for r in current],flush=True)
    summaries=[]
    for name in dict.fromkeys(r['candidate'] for r in rows):
        group=[r for r in rows if r['candidate']==name]
        assert len(group)==len(SEARCH_SEEDS)
        first=group[0]
        summaries.append(dict(candidate=name,pool=first['pool'],source_epochs=first['source_epochs'],
                              learning_rate=first['learning_rate'],epochs=first['epochs'],
                              validation_accuracy=float(np.mean([r['validation']['accuracy'] for r in group])),
                              validation_loss=float(np.mean([r['validation']['loss'] for r in group]))))
    ordered=sorted(summaries,key=lambda r:(-r['validation_accuracy'],r['validation_loss'],r['source_epochs']+r['epochs'],r['candidate']))
    write(out/'selection.json',dict(rule=json.loads((out/'config.json').read_text())['selection'],
          selected=ordered[0],all_candidates=ordered,selection_uses_test=False,
          search_rows_sha256=digest(out/'search_rows.json')))
    print('FROZEN SELECTION',json.dumps(ordered[0]),flush=True)


def evaluate(out):
    selection=json.loads((out/'selection.json').read_text())
    assert not selection['selection_uses_test']
    assert selection['search_rows_sha256']==digest(out/'search_rows.json')
    assert not (out/'evaluation').exists()
    # Freeze immutable provenance before reading test values for scoring.
    write(out/'evaluation_plan.json',dict(selection_sha256=digest(out/'selection.json'),
          seeds=EVALUATION_SEEDS,selected=selection['selected'],all_seeds_reported=True,
          no_test_based_selection=True))
    target=load_target();data=dict(np.load(out/'source.npz',allow_pickle=False))
    chosen=selection['selected'];rows=[]
    for seed in EVALUATION_SEEDS:
        tg=groups(target['target_y'],seed+1000,300)
        scaler=record(StandardScaler().fit(target['target_x'][tg['train']]))
        for family,pool,source_epochs in [('paper_control','h0',100),('selected',chosen['pool'],chosen['source_epochs'])]:
            directory=out/'evaluation'/f'seed_{seed}'/family
            weights,source=source_training(data,pool,source_epochs,seed,directory)
            write(directory/'target_split.json',dict(scaler=scaler,ids={key:target['target_ids'][values].tolist() for key,values in tg.items()}))
            methods=list(STRATEGIES)
            if family=='selected' and (chosen['epochs']!=100 or chosen['learning_rate']!=.001):
                methods.append('dense_wb100_control')
            for method in methods:
                strategy='dense_wb' if method=='dense_wb100_control' else method
                epochs=0 if strategy=='none' else 300 if strategy.endswith('bias') else 100
                lr=.001
                if family=='selected' and method=='dense_wb':epochs,lr=chosen['epochs'],chosen['learning_rate']
                reset(seed+100);net=model();net.set_weights(weights)
                params=variables_for(net,strategy)
                sc=source['scaler'] if strategy=='none' else scaler
                if epochs:
                    _,history=fit_snapshots(net,params,transform(target['target_x'][tg['train']],sc),
                                            target['target_y'][tg['train']],(epochs,),seed+200,lr)
                else:history=[]
                allowed={id(v) for v in params}
                for variable,original in zip(net.weights,weights):
                    if id(variable) not in allowed:np.testing.assert_array_equal(variable.numpy(),original)
                path=directory/f'{method}.weights.h5';net.save_weights(path)
                prob=net(transform(target['target_x'][tg['test']],sc),training=False).numpy()
                pred=prob.argmax(1);labels=target['target_y'][tg['test']]
                row=dict(family=family,method=method,strategy=strategy,seed=seed,pool=pool,source_epochs=source_epochs,
                         epochs=epochs,learning_rate=lr,updated_parameters=sum(int(np.prod(v.shape)) for v in params),
                         source_train_counts=source['train_counts'],scaler=sc,history=history,
                         validation=validation(net,transform(target['target_x'][tg['val']],sc),target['target_y'][tg['val']]),
                         test_accuracy=float(np.mean(pred==labels)),test_f1_fault=float(f1_score(labels,pred,zero_division=0)),
                         confusion_matrix=confusion_matrix(labels,pred,labels=[0,1]).tolist(),
                         test_probabilities=prob.tolist(),test_labels=labels.tolist(),weights_sha256=digest(path))
                write(directory/f'{method}.json',row);rows.append(row)
            write(out/'evaluation_rows.json',rows)
            print('EVALUATION',seed,family,[(r['method'],round(100*r['test_accuracy'],2)) for r in rows if r['seed']==seed and r['family']==family],flush=True)
    summary=[]
    for family,method in dict.fromkeys((r['family'],r['method']) for r in rows):
        group=[r for r in rows if r['family']==family and r['method']==method]
        assert len(group)==10
        a=np.asarray([100*r['test_accuracy'] for r in group])
        summary.append(dict(family=family,method=method,runs=10,mean=float(a.mean()),sd=float(a.std(ddof=1)),
                            validation_mean=float(np.mean([100*r['validation']['accuracy'] for r in group])),
                            paper_workstation=PAPER[group[0]['strategy']],epochs=group[0]['epochs'],
                            learning_rate=group[0]['learning_rate'],source_epochs=group[0]['source_epochs'],pool=group[0]['pool']))
    write(out/'summary.json',summary)
    selected={r['method']:r['mean'] for r in summary if r['family']=='selected'}
    write(out/'accuracy_goal.json',dict(dense_wb_mean=selected['dense_wb'],conv_wb_mean=selected['conv_wb'],
          dense_goal=97.77,conv_goal=98.88,reached=selected['dense_wb']>=97.77 and selected['conv_wb']>=98.88,
          exact_paper_replication=False,selection_sha256=digest(out/'selection.json')))
    verify(out)


def verify(out):
    config=json.loads((out/'config.json').read_text())
    assert config['source_file_sha256']==digest(out/'source.npz')
    for path,sha in config['code_sha256'].items():assert digest(ROOT/path)==sha
    assert config['target_data_sha256']==digest(ROOT/'data/processed/cwru_ims_paper_v2.npz')
    assert json.loads((out/'evaluation_plan.json').read_text())['selection_sha256']==digest(out/'selection.json')
    target=load_target();data=dict(np.load(out/'source.npz',allow_pickle=False))
    lookup={v:i for i,v in enumerate(target['target_ids'])};checked=0
    for seed in EVALUATION_SEEDS:
        for family in ('paper_control','selected'):
            directory=out/'evaluation'/f'seed_{seed}'/family
            source=json.loads((directory/'source.json').read_text());sd=source_data(data,source['pool'])
            sl={v:i for i,v in enumerate(sd['ids'])}
            assert len(sum(source['ids'].values(),[]))==len(set(sum(source['ids'].values(),[])))
            st=np.asarray([sl[v] for v in source['ids']['train']])
            scs=record(StandardScaler().fit(sd['x'][st]));assert scs==source['scaler']
            sp=json.loads((directory/'target_split.json').read_text())
            assert len(sum(sp['ids'].values(),[]))==len(set(sum(sp['ids'].values(),[])))==600
            tt=np.asarray([lookup[v] for v in sp['ids']['train']]);te=np.asarray([lookup[v] for v in sp['ids']['test']])
            sct=record(StandardScaler().fit(target['target_x'][tt]));assert sct==sp['scaler']
            source_net=model();source_net.load_weights(directory/'source.weights.h5');initial=source_net.get_weights()
            for path in directory.glob('*.json'):
                if path.name in ('source.json','target_split.json'):continue
                row=json.loads(path.read_text());weight=path.with_suffix('.weights.h5')
                assert row['weights_sha256']==digest(weight)
                net=model();net.load_weights(weight)
                allowed={id(v) for v in variables_for(net,row['strategy'])}
                for var,original in zip(net.weights,initial):
                    if id(var) not in allowed:np.testing.assert_array_equal(var.numpy(),original)
                expected=scs if row['strategy']=='none' else sct
                assert expected==row['scaler']
                prob=net(transform(target['target_x'][te],expected),training=False).numpy()
                np.testing.assert_allclose(prob,row['test_probabilities'],rtol=0,atol=1e-6)
                assert row['test_labels']==target['target_y'][te].tolist()
                assert row['test_accuracy']==float(np.mean(prob.argmax(1)==target['target_y'][te]))
                assert len(row['history'])==row['epochs']
                checked+=1
    expected=len(json.loads((out/'evaluation_rows.json').read_text()))
    assert checked==expected
    write(out/'verification.json',dict(reloaded_models=checked,source_splits_and_scalers_checked=20,
          target_splits_and_scalers_checked=20,frozen_parameters_verified=True,all_ten_seeds=True,
          original_results_untouched=True,exact_paper_replication=False,
          checks=['File hashes','600 distinct target windows per split','TRAIN-only scalers',
                  'Source sample IDs','Saved model predictions','Frozen layers','Epoch counts','Frozen selection hash']))
    print('RELOAD VERIFIED',checked,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('search','evaluate','verify'))
    parser.add_argument('--out',type=Path,default=ROOT/'runs/accuracy_level_v1')
    args=parser.parse_args()
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.experimental.enable_op_determinism()
    tf.get_logger().setLevel('ERROR')
    {'search':search,'evaluate':evaluate,'verify':verify}[args.phase](args.out)


if __name__=='__main__':main()
