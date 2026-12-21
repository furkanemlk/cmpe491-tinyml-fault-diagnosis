"""Paired novelty experiments against the locked 600-epoch baseline.

All prespecified variants are retained. IMS reuses the actual source weights and
held-out IDs from accuracy_level_v1. Independent-label CWRU controls have their
own source data, so their target recordings never enter source pretraining.
"""
import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'baseline'))
import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from accuracy_level_study import (tf, model, fit, fit_snapshots, reset, variables_for,
                                 digest, write, EVALUATION_SEEDS)
from study_components import (scaler_record, apply_transform, ims_calibration,
                              pick_budget, phase_splits)
from fair_reference_components import balanced_weights, WeightedRidge
from adaptive_reference_components import (mixed_moments, transform, select_reference,
                                           refit_reference, ridge_scores)
from paired_study import scores

CASES = ('ims_strong', 'cwru_load', 'severity_de', 'severity_fe')
BUDGETS = (5, 10, 150)
METHODS = (
    'conv_labeled', 'dense_labeled', 'pooled_conv_labeled', 'srk_conv_labeled',
    'pooled_conv_augmented', 'srk_conv_augmented',
    'target_log_raw_ridge', 'pooled_log_raw_ridge', 'fixed_srk_log_raw_ridge',
    'anrs_stable', 'srk_log_cnn_ridge', 'srk_log_random_ridge', 'decision_stump',
)
PATHS = dict(ims_strong=ROOT/'data/processed/cwru_ims_paper_v2.npz',
             cwru_load=ROOT/'data/processed/novelty_cwru_blocks_v2.npz',
             severity_de=ROOT/'data/processed/anrs_controls_v1/severity_de.npz',
             severity_fe=ROOT/'data/processed/anrs_controls_v1/severity_fe.npz')
EPOCHS, LEARNING_RATE = 600, .003


def fit_balanced_updates(net, variables, x, y, updates, seed):
    """Equal optimizer-step budget; extra healthy data receive balanced loss."""
    loss_fn = tf.keras.losses.BinaryCrossentropy(reduction='none')
    optimizer = tf.keras.optimizers.Adam(LEARNING_RATE, epsilon=1e-7)
    optimizer.build(variables)

    @tf.function(input_signature=[tf.TensorSpec([None, 10], tf.float32),
        tf.TensorSpec([None, 2], tf.float32), tf.TensorSpec([None], tf.float32)])
    def step(xb, yb, wb):
        with tf.GradientTape() as tape:
            loss = tf.reduce_mean(loss_fn(yb, net(xb, training=True)) * wb)
        optimizer.apply_gradients(zip(tape.gradient(loss, variables), variables))
        return loss

    rng = np.random.default_rng(seed)
    weights = balanced_weights(y).astype('float32')
    onehot = np.eye(2, dtype='float32')[y]
    history, examples_seen = [], 0
    while len(history) < updates:
        order = rng.permutation(len(x))
        for start in range(0, len(order), 128):
            chosen = order[start:start+128]
            loss = float(step(x[chosen], onehot[chosen], weights[chosen]))
            if not np.isfinite(loss):
                raise FloatingPointError('Non-finite augmented loss')
            history.append(loss)
            examples_seen += len(chosen)
            if len(history) == updates:
                break
    return history, examples_seen


def prepare(case, data, seed, out):
    folder = out/case/f'seed_{seed}'
    folder.mkdir(parents=True)
    if case == 'ims_strong':
        parent = ROOT/f'runs/accuracy_level_v1/evaluation/seed_{seed}/selected'
        old = json.loads((parent/'target_split.json').read_text())
        source = json.loads((parent/'source.json').read_text())
        shutil.copyfile(parent/'source.weights.h5', folder/'source.weights.h5')
        split = {'target_'+g+'_ids': values for g, values in old['ids'].items()}
        cal = ims_calibration(data, split)
        split.update(source_scaler=source['scaler'], source_train_counts=source['train_counts'],
                     source_ids=source['ids'], source_history=source['history'],
                     source_parent=str(parent), source_parent_weights_sha256=source['weights_sha256'],
                     calibration_ids=data['target_ids'][cal].tolist())
    else:
        st, sv, se = phase_splits(data, 'source', seed, (300, 60, 90))
        tt, tv, te = phase_splits(data, 'target', seed+1000, (150, 60, 90))
        cal = np.flatnonzero(data['target_phase'] == 'calibration')
        sc = scaler_record(StandardScaler().fit(data['source_x'][st]))
        split = {f'{d}_{g}_ids': data[d+'_ids'][indices].tolist()
                 for d, gs in [('source', (st,sv,se)), ('target', (tt,tv,te))]
                 for g, indices in zip(('train','val','test'), gs)}
        split.update(source_scaler=sc, source_train_counts=np.bincount(data['source_y'][st], minlength=2).tolist(),
                     calibration_ids=data['target_ids'][cal].tolist())
        # FE changes only the target sensor; its source is exactly the DE source.
        de = out/'severity_de'/f'seed_{seed}'
        if case == 'severity_fe' and de.exists():
            original = dict(np.load(PATHS['severity_de'], allow_pickle=False))
            np.testing.assert_array_equal(data['source_x'], original['source_x'])
            np.testing.assert_array_equal(data['source_ids'], original['source_ids'])
            previous = json.loads((de/'splits.json').read_text())
            assert previous['source_train_ids'] == split['source_train_ids']
            shutil.copyfile(de/'source.weights.h5', folder/'source.weights.h5')
            split['source_history'] = previous['source_history']
        else:
            reset(seed)
            net = model()
            split['source_history'] = fit(net, net.trainable_variables,
                apply_transform(data['source_x'][st],sc).astype('float32'), data['source_y'][st],300,seed)
            net.save_weights(folder/'source.weights.h5')
    split['source_sha256'] = digest(folder/'source.weights.h5')
    lookup = {v:i for i,v in enumerate(data['target_ids'])}
    groups = {g:np.asarray([lookup[v] for v in split['target_'+g+'_ids']]) for g in ('train','val','test')}
    cal = np.asarray([lookup[v] for v in split['calibration_ids']])
    all_ids = np.concatenate(list(groups.values()))
    assert len(all_ids) == len(set(all_ids.tolist()))
    assert not set(cal)&set(all_ids) and len(cal)>1
    assert np.all(data['target_y'][cal] == 0)
    split['calibration_count'] = len(cal)
    write(folder/'splits.json',split)
    net=model();net.load_weights(folder/'source.weights.h5')
    return folder,split,groups,cal,net.get_weights()


def encoder_for(net):
    part=tf.keras.Model(net.inputs[0], net.get_layer('fc1').output)
    return lambda z:part(np.asarray(z,dtype='float32'),training=False).numpy().astype('float64')


def run_method(name, data, folder, source_weights, groups, calibration, seed, budget):
    tx,ty=data['target_x'],data['target_y']
    pick=pick_budget(groups['train'],ty,budget,seed)
    x,y,healthy=tx[pick],ty[pick],tx[calibration]
    directory=folder/f'n{budget}'/name
    directory.mkdir(parents=True)
    reset(seed+100)
    start=time.perf_counter()
    net,head,clf=None,None,None
    history,selection=[],[]
    chosen=None
    augmented=name.endswith('_augmented') or name in ('pooled_log_raw_ridge','fixed_srk_log_raw_ridge',
        'anrs_stable','srk_log_cnn_ridge','srk_log_random_ridge','decision_stump')
    has_reference=name not in ('conv_labeled','dense_labeled','target_log_raw_ridge')
    training=np.concatenate((pick,calibration)) if augmented else pick
    train_y=ty[training]
    updates,examples_seen=0,0
    logged=name in ('target_log_raw_ridge','pooled_log_raw_ridge','fixed_srk_log_raw_ridge',
                    'anrs_stable','srk_log_cnn_ridge','srk_log_random_ridge')
    scale_kind='srk' if name.startswith(('srk','fixed_srk','anrs')) else 'pooled' if name.startswith('pooled') else 'target'
    scale_ids=calibration if scale_kind=='srk' else np.concatenate((pick,calibration)) if scale_kind=='pooled' else pick
    record=scaler_record(StandardScaler().fit(tx[scale_ids]))
    strategy='dense_wb' if name=='dense_labeled' else 'conv_wb'
    if name=='anrs_stable':
        # Fit preprocessing inside every TRAIN fold; outer VAL/TEST absent.
        adaptive=select_reference(x,y,healthy,None,seed+300,
            representations=('raw',),logs=(True,),criterion='mse')
        chosen,selection,record,head=adaptive['chosen'],adaptive['selection'],adaptive['scaler'],adaptive['weights']
        write(directory/'folds.json',adaptive['folds'])
        scale_kind='adaptive_mixture'
        scale_ids=np.concatenate((pick,calibration))
        predict=lambda values:ridge_scores(transform(values,record,True),head)
    elif name=='decision_stump':
        record=None;scale_kind='none';scale_ids=np.asarray([],dtype=int)
        clf=DecisionTreeClassifier(max_depth=1,class_weight='balanced',random_state=seed)
        clf.fit(tx[training],train_y)
        predict=lambda values:clf.predict_proba(values)
        chosen=dict(feature=int(clf.tree_.feature[0]),threshold=float(clf.tree_.threshold[0]))
    elif name in METHODS[:6]:
        net=model();net.set_weights(source_weights)
        variables=variables_for(net,strategy)
        z=transform(tx[training],record,False).astype('float32')
        updates=EPOCHS*math.ceil(2*budget/128)
        if augmented:
            history,examples_seen=fit_balanced_updates(net,variables,z,train_y,updates,seed+200)
        else:
            _,history=fit_snapshots(net,variables,z,train_y,(EPOCHS,),seed+200,LEARNING_RATE)
            examples_seen=EPOCHS*len(z)
        predict=lambda values:net(transform(values,record,False).astype('float32'),training=False).numpy()
        allowed={id(v) for v in variables}
        for v,w in zip(net.weights,source_weights):
            if id(v) not in allowed:np.testing.assert_array_equal(v.numpy(),w)
    else:
        embedding=lambda z:np.asarray(z,dtype='float64')
        if name in ('srk_log_cnn_ridge','srk_log_random_ridge'):
            net=model()
            if name=='srk_log_cnn_ridge':net.set_weights(source_weights)
            embedding=encoder_for(net)
        fitted=WeightedRidge().fit(embedding(transform(tx[training],record,True)),train_y)
        head,selection=fitted.weights,fitted.selection
        chosen=dict(lam=fitted.lam)
        predict=lambda values:ridge_scores(embedding(transform(values,record,True)),head)
    elapsed=time.perf_counter()-start
    test_scores=predict(tx[groups['test']]);val_scores=predict(tx[groups['val']])
    if net is not None:net.save_weights(directory/'model.weights.h5')
    if head is not None:np.savez(directory/'head.npz',weights=head)
    if clf is not None:joblib.dump(clf,directory/'classifier.joblib')
    # Only primary IMS full-budget baselines must exactly repeat the locked study.
    reference_match=False
    if folder.parent.name=='ims_strong' and budget==150 and name in ('conv_labeled','dense_labeled'):
        path=(ROOT/f'runs/accuracy_level_conv_v1/evaluation/seed_{seed}/conv_wb.json' if name=='conv_labeled' else
              ROOT/f'runs/accuracy_level_v1/evaluation/seed_{seed}/selected/dense_wb.json')
        previous=json.loads(path.read_text())
        np.testing.assert_allclose(test_scores,previous['test_probabilities'],rtol=0,atol=1e-6)
        reference_match=True
    # Reload all saved representations/classifiers and independently refit heads.
    if head is not None:
        persisted=np.load(directory/'head.npz',allow_pickle=False)['weights']
        if name=='anrs_stable':
            _,refitted=refit_reference(x,y,healthy,None,chosen)
            actual=ridge_scores(transform(tx[groups['test']],record,True),persisted)
        else:
            saved_embedding=lambda z:np.asarray(z,dtype='float64')
            if net is not None:
                loaded=model();loaded.load_weights(directory/'model.weights.h5')
                for a,b in zip(loaded.get_weights(),net.get_weights()):np.testing.assert_array_equal(a,b)
                saved_embedding=encoder_for(loaded)
            refitted=WeightedRidge().fit(saved_embedding(transform(tx[training],record,True)),train_y).weights
            actual=ridge_scores(saved_embedding(transform(tx[groups['test']],record,True)),persisted)
        np.testing.assert_array_equal(persisted,refitted)
        np.testing.assert_allclose(actual,test_scores,rtol=0,atol=1e-9)
    elif net is not None:
        loaded=model();loaded.load_weights(directory/'model.weights.h5')
        actual=loaded(transform(tx[groups['test']],record,False).astype('float32'),training=False).numpy()
        np.testing.assert_allclose(actual,test_scores,rtol=0,atol=1e-6)
    else:
        loaded=joblib.load(directory/'classifier.joblib')
        np.testing.assert_array_equal(loaded.predict(tx[groups['test']]),test_scores.argmax(1))
    row=dict(dataset=folder.parent.name,seed=seed,per_class=budget,method=name,scale_kind=scale_kind,
             signed_log=logged,augmented=augmented,strategy=strategy if name in METHODS[:6] else 'none',
             chosen=chosen,selection=selection,scaler=record,
             labeled_ids=data['target_ids'][pick].tolist(),train_ids=data['target_ids'][training].tolist(),
             scaler_fit_ids=data['target_ids'][scale_ids].tolist(),
             calibration_ids=data['target_ids'][calibration].tolist() if has_reference else [],
             calibration_count=len(calibration) if has_reference else 0,
             train_counts=np.bincount(train_y,minlength=2).tolist(),
             target_epochs=EPOCHS if name in METHODS[:6] else 0,
             learning_rate=LEARNING_RATE if name in METHODS[:6] else None,
             optimizer_updates=updates,examples_seen=examples_seen,history=history,
             history_kind='per_update' if augmented and net is not None and head is None else 'per_epoch',
             trainable_parameters=(818 if name=='dense_labeled' else 1680) if updates else int(head.size) if head is not None else None,
             persistent_head_bytes=int(head.nbytes) if head is not None else 0,
             adaptation_setup_seconds=elapsed,
             test=scores(test_scores.argmax(1),ty[groups['test']]),
             validation=scores(val_scores.argmax(1),ty[groups['val']]),
             test_scores=test_scores.tolist(),validation_scores=val_scores.tolist(),test_labels=ty[groups['test']].tolist(),
             native_reference_match=reference_match)
    write(directory/'result.json',row)
    return {k:v for k,v in row.items() if k not in ('history','test_scores','validation_scores','test_labels','selection',
             'labeled_ids','train_ids','scaler_fit_ids','calibration_ids','scaler')}


def summarize(rows):
    output=[]
    for case,budget,name in dict.fromkeys((r['dataset'],r['per_class'],r['method']) for r in rows):
        group=[r for r in rows if (r['dataset'],r['per_class'],r['method'])==(case,budget,name)]
        result=dict(dataset=case,per_class=budget,method=name,runs=len(group))
        for metric in ('accuracy','f1_fault','recall_fault','false_alarm'):
            values=np.asarray([100*r['test'][metric] for r in group])
            result[metric+'_mean']=float(values.mean())
            result[metric+'_sd']=float(values.std(ddof=1)) if len(values)>1 else 0.
        result['seconds_mean']=float(np.mean([r['adaptation_setup_seconds'] for r in group]))
        result['seconds_sd']=float(np.std([r['adaptation_setup_seconds'] for r in group],ddof=1)) if len(group)>1 else 0.
        baseline={r['seed']:r for r in rows if r['dataset']==case and r['per_class']==budget and r['method']=='conv_labeled'}
        delta=np.asarray([100*(r['test']['accuracy']-baseline[r['seed']]['test']['accuracy']) for r in group])
        result.update(paired_accuracy_delta_pp_mean=float(delta.mean()),
                      better_seeds=int(np.sum(delta>1e-10)),equal_seeds=int(np.sum(np.abs(delta)<=1e-10)),
                      worse_seeds=int(np.sum(delta < -1e-10)))
        output.append(result)
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'runs/strong_baseline_novelty_v1')
    parser.add_argument('--cases',default=','.join(CASES))
    parser.add_argument('--budgets',default=','.join(map(str,BUDGETS)))
    parser.add_argument('--seeds',default=','.join(map(str,EVALUATION_SEEDS)))
    args=parser.parse_args()
    cases=tuple(args.cases.split(','));budgets=tuple(map(int,args.budgets.split(',')));seeds=tuple(map(int,args.seeds.split(',')))
    assert set(cases)<=set(CASES) and set(budgets)<=set(BUDGETS) and set(seeds)<=set(EVALUATION_SEEDS)
    assert len(set(seeds))==len(seeds)
    if args.out.exists():parser.error('Fresh output required; old experiments must remain unchanged')
    args.out.mkdir(parents=True)
    write(args.out/'config.json',dict(date='2026-10-22',cases=cases,budgets=budgets,seeds=seeds,methods=METHODS,
        primary_novelty='srk_conv_labeled (healthy-only scaler, same labeled CNN training)',
        secondary_novelty='anrs_stable (raw signed-log, alpha/lambda selected by labeled TRAIN3fold CV-MSE)',
        equal_data_primary_comparison='srk_conv_augmented vs pooled_conv_augmented; identical known-healthy data and balanced loss',
        target_learning_rate=LEARNING_RATE,target_epochs=EPOCHS,batch_size=128,
        cnn_step_budget='600*ceil(2*per_class/128), including augmented methods; not600epochs over augmented data',
        source_epochs=300,source_learning_rate=.001,
        data={c:dict(path=str(PATHS[c]),sha256=digest(PATHS[c])) for c in cases},
        code_sha256={str(p.relative_to(ROOT)):digest(p) for p in [Path(__file__),ROOT/'baseline/accuracy_level_study.py',
            ROOT/'baseline/tensorflow_audit.py',ROOT/'novelty/study_components.py',ROOT/'novelty/fair_reference_components.py',ROOT/'novelty/adaptive_reference_components.py']},
        parent_dense_selection_sha256=digest(ROOT/'runs/accuracy_level_v1/selection.json'),
        parent_conv_selection_sha256=digest(ROOT/'runs/accuracy_level_conv_v1/selection.json'),
        reference_information='Same known-healthy commissioning pool given to all reference-aware controls; extra health information is explicit',
        source_note='IMS exact locked all-loads checkpoint; independent-label controls pretrain only their own loads0/1source, not IMS all-loads source',
        selection='No method selection; all variants reported. Only analytic head hyperparameters use TRAIN-only CV/conditional-feature LOO.',
        time_scope='Cold scaler/model construction, training or full TRAIN-CV, excluding source training, disk saves, held-out prediction, and verification',
        memory_scope='Persisted float64 analytic head bytes only; not peak RAM or device measurements',
        limitations=['Exploratory historical benchmark; test inspected previously.',
                     'IMS labels MAD>.06, MAD is an input.',
                     'Known-healthy calibration is additional health information; whole pipeline is not label-free.',
                     'CWRU controls use same rig and engineered faults, not new machines or prospective faults.',
                     'All-load source and600target epochs differ from original paper.'],
        exact_author_replication=False))
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.experimental.enable_op_determinism();tf.get_logger().setLevel('ERROR')
    rows=[]
    for case in cases:
        data=dict(np.load(PATHS[case],allow_pickle=False))
        for seed in seeds:
            folder,split,groups,calibration,weights=prepare(case,data,seed,args.out)
            for budget in budgets:
                episode=[]
                for name in METHODS:
                    row=run_method(name,data,folder,weights,groups,calibration,seed,budget)
                    rows.append(row);episode.append(row)
                print(case,seed,'n'+str(budget),', '.join(f"{r['method']}={100*r['test']['accuracy']:.2f}" for r in episode),flush=True)
            write(args.out/'rows.json',rows)
    write(args.out/'summary.json',summarize(rows))
    expected=len(cases)*len(budgets)*len(seeds)*len(METHODS)
    assert len(rows)==expected
    write(args.out/'inline_verification.json',dict(results=expected,
        native_reference_matches=sum(r['native_reference_match'] for r in rows),
        saved_models_reloaded=True,analytic_heads_independently_refit=True,
        same_source_splits_and_update_budgets=True,all_variants_retained=True,exact_author_replication=False))
    print('COMPLETED',expected,flush=True)


if __name__=='__main__':main()
