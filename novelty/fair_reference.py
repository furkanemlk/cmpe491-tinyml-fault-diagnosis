"""Equal healthy-reference access: calibration versus extra training data.

Exploratory paired extension of novelty_paired_v2. It preserves source models,
target splits, labeled budgets, and all previous observations. No test selection.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'baseline'))
import numpy as np
from sklearn.preprocessing import StandardScaler
from paired_study import model, fit, variables_for, tf, digest, write, scores, SEEDS, BUDGETS, summarise
from study_components import scaler_record, apply_transform, pick_budget
from fair_reference_components import balanced_weights, WeightedRidge

# name, scaler, classifier, include known-healthy reference rows in training.
METHODS = (
    ('pooled_conv_labeled', 'pooled', 'cnn', False),
    ('pooled_conv_augmented_balanced', 'pooled', 'cnn', True),
    ('srk_conv_augmented_balanced', 'srk', 'cnn', True),
    ('pooled_raw_ridge_labeled', 'pooled', 'raw', False),
    ('pooled_raw_ridge_augmented_balanced', 'pooled', 'raw', True),
    ('srk_log_raw_ridge_augmented_balanced', 'srk-log', 'raw', True),
    ('srk_log_cnn_ridge_augmented_balanced', 'srk-log', 'embedding', True),
)


def fit_updates(net,variables,x,y,updates,seed):
    """100/300 optimizer updates, matching20/300 labeled-only examples.

Full128 batches, final remainder retained, and deterministic reshuffling.
Inverse-frequency weights prevent the extra healthy rows dominating the loss.
"""
    loss=tf.keras.losses.BinaryCrossentropy(reduction='none')
    optimizer=tf.keras.optimizers.Adam(.001,epsilon=1e-7)
    optimizer.build(variables)
    @tf.function(input_signature=[tf.TensorSpec([None,10],tf.float32),tf.TensorSpec([None,2],tf.float32),tf.TensorSpec([None],tf.float32)])
    def step(bx,by,bw):
        with tf.GradientTape() as tape:
            value=tf.reduce_mean(loss(by,net(bx,training=True))*bw)
        grads=tape.gradient(value,variables)
        optimizer.apply_gradients(zip(grads,variables))
        return value
    weights=balanced_weights(y).astype('float32')
    onehot=np.eye(2,dtype='float32')[y]
    rng=np.random.default_rng(seed)
    history=[]
    while len(history)<updates:
        order=rng.permutation(len(x))
        for start in range(0,len(x),128):
            ids=order[start:start+128]
            value=float(step(x[ids],onehot[ids],weights[ids]))
            assert np.isfinite(value)
            history.append(value)
            if len(history)==updates:
                break
    assert int(optimizer.iterations)==updates
    return history


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'runs/fair_reference_v1')
    p.add_argument('--seeds',default=','.join(map(str,SEEDS)))
    args=p.parse_args()
    if args.out.exists():
        p.error('Choose a fresh output path')
    args.out.mkdir(parents=True)
    seeds=list(map(int,args.seeds.split(',')))
    assert len(seeds)==len(set(seeds))
    reference=ROOT/'runs/novelty_paired_v2'
    oldconfig=json.loads((reference/'config.json').read_text())
    write(args.out/'config.json',dict(seeds=seeds,budgets=BUDGETS,methods=METHODS,
          reference=str(reference),reference_rows_sha256=digest(reference/'rows.json'),
          code_sha256={str(f.relative_to(ROOT)):digest(f) for f in [Path(__file__),ROOT/'novelty/fair_reference_components.py',ROOT/'baseline/tensorflow_audit.py',ROOT/'novelty/study_components.py']},
          data=oldconfig['data'],selection='All variants reported. Ridge lambda by TRAIN-only fixed-class-weight analytic LOO',
          prior_test_exposure=True,additional_fault_labels=0,
          calibration_assumption='Reference observations known healthy at commissioning; explicit extra health information',
          scaling='Pooled: actual labeled training + calibration. SRK: calibration only. No validation/test fit.',
          cnn_training='Conv W+B; all augmented runs class weighted. Optimizer updates fixed to labeled-only100epochs:100 at10/class,300 at150/class.',
          timing='Local cold setup: scaler, model creation, fitting/LOO; excludes source training, disk and held-out prediction',
          no_author_replication_or_device_claim=True))
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.experimental.enable_op_determinism()
    tf.get_logger().setLevel('ERROR')
    rows=[]
    for dataset,description in oldconfig['data'].items():
        assert digest(description['path'])==description['sha256']
        data=dict(np.load(description['path'],allow_pickle=False))
        tx,ty=data['target_x'],data['target_y']
        lookup={identity:i for i,identity in enumerate(data['target_ids'])}
        for seed in seeds:
            tf.keras.backend.clear_session()
            trial=reference/dataset/f'seed_{seed}'
            split=json.loads((trial/'splits.json').read_text())
            assert digest(trial/'source.weights.h5')==split['source_sha256']
            groups={k:np.array([lookup[i] for i in split['target_'+k+'_ids']]) for k in ('train','val','test')}
            calibration=np.array([lookup[i] for i in split['calibration_ids']])
            assert np.all(ty[calibration]==0)
            assert not set(calibration)&set(np.concatenate(list(groups.values())))
            source=model()
            source.load_weights(trial/'source.weights.h5')
            source_weights=[w.copy() for w in source.get_weights()]
            for budget in BUDGETS:
                pick=pick_budget(groups['train'],ty,budget,seed)
                for name,scale_kind,classifier,augmented in METHODS:
                    tf.keras.utils.set_random_seed(seed+100)
                    started=time.perf_counter()
                    fit_indices=np.concatenate((pick,calibration)) if scale_kind=='pooled' else calibration
                    scaler=scaler_record(StandardScaler().fit(tx[fit_indices]))
                    training=np.concatenate((pick,calibration)) if augmented else pick
                    transform=lambda x:apply_transform(x,scaler,signed_log=scale_kind=='srk-log').astype('float32')
                    x,y=transform(tx[training]),ty[training]
                    net=None if classifier=='raw' else model()
                    if net is not None:
                        net.set_weights(source_weights)
                    updates=100*math.ceil(2*budget/128) if classifier=='cnn' else 0
                    head=None
                    if classifier=='cnn':
                        parameters=variables_for(net,'conv_wb')
                        history=fit_updates(net,parameters,x,y,updates,seed+200) if augmented else fit(net,parameters,x,y,100,seed+200)
                        seconds=time.perf_counter()-started
                        predict=lambda indices:net(transform(tx[indices]),training=False).numpy()
                        learned=1680
                    else:
                        encoder=None if net is None else tf.keras.Model(net.inputs[0],net.get_layer('fc1').output)
                        embedding=lambda z:z.astype('float64') if encoder is None else encoder(z,training=False).numpy().astype('float64')
                        head=WeightedRidge().fit(embedding(x),y)
                        seconds=time.perf_counter()-started
                        predict=lambda indices:head.scores(embedding(transform(tx[indices])))
                        learned=int(head.weights.size)
                        history=[]
                    test_scores,val_scores=predict(groups['test']),predict(groups['val'])
                    folder=args.out/dataset/f'seed_{seed}'/f'n{budget}'/name
                    folder.mkdir(parents=True)
                    if net is not None:
                        net.save_weights(folder/'model.weights.h5')
                    if head is not None:
                        np.savez(folder/'head.npz',weights=head.weights,lam=head.lam)
                    row=dict(dataset=dataset,seed=seed,per_class=budget,method=name,scale_kind=scale_kind,classifier=classifier,
                             augmented=augmented,calibration_count=len(calibration),scaler=scaler,
                             labeled_ids=data['target_ids'][pick].tolist(),train_ids=data['target_ids'][training].tolist(),
                             scaler_fit_ids=data['target_ids'][fit_indices].tolist(),train_counts=np.bincount(y,minlength=2).tolist(),
                             optimizer_updates=updates,history=history,ridge_lambda=None if head is None else head.lam,
                             ridge_selection=[] if head is None else head.selection,
                             trainable_parameters=learned,persistent_head_bytes=0 if head is None else head.weights.nbytes,
                             adaptation_setup_seconds=seconds,calibration_ids=split['calibration_ids'],
                             test=scores(test_scores.argmax(1),ty[groups['test']]),validation=scores(val_scores.argmax(1),ty[groups['val']]),
                             test_labels=ty[groups['test']].tolist(),test_scores=test_scores.tolist(),validation_scores=val_scores.tolist())
                    write(folder/'result.json',row)
                    # Every persisted model is reloaded; every head independently refit.
                    if net is not None:
                        loaded=model()
                        loaded.load_weights(folder/'model.weights.h5')
                        if classifier=='cnn':
                            np.testing.assert_allclose(loaded(transform(tx[groups['test']]),training=False).numpy(),test_scores,rtol=0,atol=1e-6)
                            allowed={id(v) for v in parameters}
                            for v,w in zip(net.weights,source_weights):
                                if id(v) not in allowed:
                                    np.testing.assert_array_equal(v.numpy(),w)
                        else:
                            for a,b in zip(loaded.get_weights(),source_weights):
                                np.testing.assert_array_equal(a,b)
                    if head is not None:
                        persisted=np.load(folder/'head.npz',allow_pickle=False)
                        np.testing.assert_array_equal(persisted['weights'],WeightedRidge().fit(embedding(x),y).weights)
                        np.testing.assert_allclose(np.column_stack((embedding(transform(tx[groups['test']])),np.ones(len(groups['test']))))@persisted['weights'],test_scores,rtol=0,atol=1e-9)
                    np.testing.assert_array_equal(StandardScaler().fit(tx[fit_indices]).mean_,scaler['mean'])
                    assert not set(training)&set(groups['val']) and not set(training)&set(groups['test'])
                    rows.append(row)
                print(f'{dataset} seed{seed} n{budget}: '+', '.join(f"{r['method']}={100*r['test']['accuracy']:.2f}" for r in rows[-len(METHODS):]),flush=True)
                write(args.out/'rows.json',rows)
    write(args.out/'summary.json',summarise(rows))
    write(args.out/'verification.json',dict(verified_results=len(rows),author_replication=False,
          checks=['Same source checkpoints and held-out IDs as verified600-result study','Calibration disjoint from entire target pool',
                  'Equal extra healthy access','Class-balanced augmented loss/heads','Matched CNN optimizer updates',
                  'Train/calibration-only scaler fit','Saved CNN weights and Ridge heads reproduce predictions',
                  'Independent head refit and training-only lambda selection','Frozen parameters match source']))


if __name__=='__main__':
    main()
