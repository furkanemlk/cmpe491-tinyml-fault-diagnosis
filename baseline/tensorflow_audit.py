"""Actual TensorFlow check of mapped weights, losses, gradients and Adam.

Run in .venv-tensorflow. No Torch dependency; parity fixture is exported by
framework_audit.py. Optional fixed-schedule native TF training shares the same
data split/fit scope; its random initial weights/dropout draws differ from Torch.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
os.environ.setdefault('KERAS_HOME', str(Path(__file__).resolve().parents[1] / '.cache/keras'))
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (511, 522, 533, 544, 555, 566, 577, 588, 599, 610)
STRATEGIES = ('none', 'dense_wb', 'conv_wb', 'dense_bias', 'conv_bias')


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))


def model():
    return tf.keras.Sequential([
        tf.keras.Input((10,)), tf.keras.layers.Reshape((10, 1)),
        tf.keras.layers.Conv1D(32, 3, activation='relu', name='conv1'),
        tf.keras.layers.Conv1D(16, 3, activation='relu', name='conv2'),
        tf.keras.layers.MaxPool1D(2), tf.keras.layers.SpatialDropout1D(.2),
        tf.keras.layers.Flatten(), tf.keras.layers.Dense(16, activation='relu', name='fc1'),
        tf.keras.layers.Dense(2, activation='softmax', name='fc2')])


def parity(fixture):
    f = dict(np.load(fixture, allow_pickle=False))
    net = model()
    assert net.count_params() == 2498
    net.set_weights([f[f'w{i}'] for i in range(8)])
    x, y = tf.constant(f['x']), tf.one_hot(f['y'], 2)
    outputs = net(x, training=False)
    logits = outputs._keras_logits
    logit_error = float(np.max(np.abs(logits.numpy() - f['logits'])))
    bce = tf.keras.losses.BinaryCrossentropy()
    ce = tf.keras.losses.CategoricalCrossentropy()
    result = dict(tensorflow=tf.__version__, keras=tf.keras.__version__, parameters=net.count_params(),
                  logits_max_absolute_error=logit_error, losses={})
    for key, loss in [('ce', ce), ('keras-bce', bce)]:
        with tf.GradientTape() as tape:
            output = net(x, training=False)
            value = loss(y, output)
        grad = tape.gradient(value, net.get_layer('fc2').kernel).numpy()
        error = float(np.max(np.abs(grad - f[key + '_fc2_gradient'])))
        result['losses'][key] = dict(tensorflow=float(value), pytorch=float(f[key + '_loss']), gradient_max_absolute_error=error)
        if not np.isclose(value, f[key + '_loss'], atol=3e-6) or error > 3e-6:
            raise AssertionError(result)
    # tf.identity removes activation metadata: literal probability BCE is CE.
    literal = float(bce(y, tf.identity(outputs)))
    result['probability_bce_without_metadata'] = literal
    result['builtin_bce_differs_from_ce'] = not np.isclose(float(bce(y, outputs)), float(ce(y, outputs)))
    p = tf.Variable(f['adam_initial'])
    optimizer = tf.keras.optimizers.Adam(.001, epsilon=1e-7)
    for gradient in f['adam_gradients']:
        optimizer.apply_gradients([(tf.constant(gradient), p)])
    result['adam_max_absolute_error'] = float(np.max(np.abs(p.numpy() - f['adam_expected'])))
    if logit_error > 3e-6 or result['adam_max_absolute_error'] > 3e-6:
        raise AssertionError(result)
    result['passed'] = True
    return result


def splits(labels, seed, cap):
    rng = np.random.default_rng(seed)
    n = min(cap, int(np.bincount(labels).min()))
    chosen = np.concatenate([rng.choice(np.flatnonzero(labels == c), n, replace=False) for c in (0, 1)])
    train, rest = train_test_split(chosen, test_size=.5, stratify=labels[chosen], random_state=seed)
    val, test = train_test_split(rest, test_size=.6, stratify=labels[rest], random_state=seed)
    return train, val, test


def variables_for(net, strategy):
    if strategy == 'none':
        return []
    layers = ('conv1', 'conv2') if strategy.startswith('conv') else ('fc1', 'fc2')
    variables = []
    for name in layers:
        layer = net.get_layer(name)
        variables += [layer.bias] if strategy.endswith('bias') else [layer.kernel, layer.bias]
    return variables


def fit(net, variables, x, labels, epochs, seed):
    loss_fn = tf.keras.losses.BinaryCrossentropy()
    optimizer = tf.keras.optimizers.Adam(.001, epsilon=1e-7)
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
    for epoch in range(epochs):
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


def evaluate(data, out):
    rows = []
    for seed in SEEDS:
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(seed)
        sx, sy, tx, ty = (data[k] for k in ('source_x', 'source_y', 'target_x', 'target_y'))
        st, sv, se = splits(sy, seed, 1600)
        tt, tv, te = splits(ty, seed + 1000, 300)
        scs, sct = StandardScaler().fit(sx[st]), StandardScaler().fit(tx[tt])
        source = model()
        history = fit(source, source.trainable_variables, scs.transform(sx[st]).astype('float32'), sy[st], 100, seed)
        source_weights = [w.copy() for w in source.get_weights()]
        trial = out / f'seed_{seed}'
        trial.mkdir()
        source.save_weights(trial / 'source.weights.h5')
        split = {domain + '_' + name + '_ids': data[domain + '_ids'][indices].tolist()
                 for domain, groups in [('source', (st, sv, se)), ('target', (tt, tv, te))]
                 for name, indices in zip(('train', 'val', 'test'), groups)}
        split.update(source_scaler=dict(mean=scs.mean_.tolist(), scale=scs.scale_.tolist(), n_fit=len(st)),
                     target_scaler=dict(mean=sct.mean_.tolist(), scale=sct.scale_.tolist(), n_fit=len(tt)),
                     source_history=history)
        write(trial / 'splits.json', split)
        for strategy in STRATEGIES:
            tf.keras.utils.set_random_seed(seed + 100)
            net = model()
            net.set_weights(source_weights)
            parameters = variables_for(net, strategy)
            epochs = 0 if strategy == 'none' else (300 if strategy.endswith('bias') else 100)
            scaler = scs if strategy == 'none' else sct
            hist = fit(net, parameters, scaler.transform(tx[tt]).astype('float32'), ty[tt], epochs, seed + 200) if epochs else []
            updated = {id(v) for v in parameters}
            for variable, original in zip(net.weights, source_weights):
                if id(variable) not in updated and not np.array_equal(variable.numpy(), original):
                    raise AssertionError('Frozen TF parameter changed')
            probabilities = net(scaler.transform(tx[te]).astype('float32'), training=False).numpy()
            predicted = probabilities.argmax(1)
            valprob = net(scaler.transform(tx[tv]).astype('float32'), training=False).numpy()
            row = dict(seed=seed, strategy=strategy, epochs=epochs, accuracy=float(np.mean(predicted == ty[te])),
                       f1_fault=float(f1_score(ty[te], predicted, zero_division=0)),
                       confusion_matrix=confusion_matrix(ty[te], predicted, labels=[0,1]).tolist(),
                       validation_accuracy=float(np.mean(valprob.argmax(1) == ty[tv])),
                       test_labels=ty[te].tolist(), test_probabilities=probabilities.tolist(), history=hist)
            write(trial / f'{strategy}.json', row)
            net.save_weights(trial / f'{strategy}.weights.h5')
            rows.append(row)
        write(out / 'rows.json', rows)
        print(f'TensorFlow seed={seed}: ' + ', '.join(f"{r['strategy']}={100*r['accuracy']:.2f}" for r in rows if r['seed']==seed), flush=True)
    summary=[]
    for strategy in STRATEGIES:
        values=np.array([r['accuracy'] * 100 for r in rows if r['strategy']==strategy])
        summary.append(dict(strategy=strategy, runs=len(values), accuracy_mean=float(values.mean()), accuracy_sd=float(values.std(ddof=1))))
    write(out / 'summary.json', summary)


def verify_evaluation(data, out):
    checked=0
    mapping={d:{v:i for i,v in enumerate(data[d+'_ids'])} for d in ('source','target')}
    for seed in SEEDS:
        trial=out/f'seed_{seed}'
        split=json.loads((trial/'splits.json').read_text())
        for domain in ('source','target'):
            groups=[split[domain+'_'+n+'_ids'] for n in ('train','val','test')]
            flat=sum(groups,[])
            assert len(flat)==len(set(flat))
            train=[mapping[domain][i] for i in groups[0]]
            scaler=StandardScaler().fit(data[domain+'_x'][train])
            np.testing.assert_allclose(scaler.mean_,split[domain+'_scaler']['mean'],rtol=0,atol=0)
            np.testing.assert_allclose(scaler.scale_,split[domain+'_scaler']['scale'],rtol=0,atol=0)
        test=[mapping['target'][i] for i in split['target_test_ids']]
        net=model()
        net.load_weights(trial/'source.weights.h5')
        original=net.get_weights()
        for strategy in STRATEGIES:
            row=json.loads((trial/f'{strategy}.json').read_text())
            net.load_weights(trial/f'{strategy}.weights.h5')
            scaler=split['source_scaler' if strategy=='none' else 'target_scaler']
            x=(data['target_x'][test]-np.array(scaler['mean']))/np.array(scaler['scale'])
            probabilities=net(x.astype('float32'),training=False).numpy()
            np.testing.assert_allclose(probabilities,row['test_probabilities'],atol=1e-6,rtol=0)
            assert row['test_labels']==data['target_y'][test].tolist()
            assert np.isclose(row['accuracy'],np.mean(probabilities.argmax(1)==data['target_y'][test]))
            updated={id(v) for v in variables_for(net,strategy)}
            for variable,source in zip(net.weights,original):
                if id(variable) not in updated:
                    assert np.array_equal(variable.numpy(),source)
            assert len(row['history'])==row['epochs']
            checked+=1
    write(out/'verification.json',dict(verified_models=checked,checks=['Train-only scalers','Disjoint splits',
          'Saved TF weights reproduce probabilities','Frozen TF weights equal source','Fixed epoch counts'],exact_paper_replication=False))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fixture',type=Path,default=ROOT/'runs/framework_audit_v1/parity_fixture.npz')
    p.add_argument('--data',type=Path,default=ROOT/'data/processed/cwru_ims_paper_v2.npz')
    p.add_argument('--out',type=Path,default=ROOT/'runs/tensorflow_audit_v1')
    p.add_argument('--evaluate',action='store_true')
    args=p.parse_args()
    if args.out.exists():
        p.error('Choose a fresh output path')
    args.out.mkdir(parents=True)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.experimental.enable_op_determinism()
    tf.keras.utils.set_random_seed(123)
    write(args.out/'config.json',dict(tensorflow=tf.__version__,keras=tf.keras.__version__,seeds=SEEDS,
          data_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(),
          code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
          loss='Native Keras BinaryCrossentropy with Dense2 softmax',optimizer='Native Keras Adam epsilon=1e-7',
          source_epochs=100,h_policy='1797rpm',source_train_counts=[6,6],normalization='Separate train-only StandardScalers',
          selection='None; fixed final epoch, all 10 seeds reported',
          limitations=['Authors TensorFlow version/code unavailable','Source 1600/class not reproduced',
                       'Native TF versus Torch initial weights/dropout draws differ; mapped-weights parity tested separately']))
    result=parity(args.fixture)
    write(args.out/'parity.json',result)
    print(json.dumps(result,indent=2),flush=True)
    if args.evaluate:
        data=dict(np.load(args.data,allow_pickle=False))
        evaluate(data,args.out)
        verify_evaluation(data,args.out)


if __name__=='__main__':
    main()
