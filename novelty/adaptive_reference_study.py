"""ANRS exploratory study: TRAIN-only calibration/representation selection.

Five source/target settings, two labeled budgets, fixed seeds, strong equal-data
controls. Existing experiments remain untouched. No paper/test-driven selection.
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'baseline'))
import joblib
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import balanced_accuracy_score
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
from fair_reference import tf,model,fit,fit_updates,variables_for,digest,write,scores,summarise,SEEDS,BUDGETS
from fair_reference_components import WeightedRidge,balanced_weights
from study_components import phase_splits,pick_budget,scaler_record,apply_transform
from adaptive_reference_components import (ALPHAS,LAMBDAS,mixed_moments,transform,select_reference,
                                            selection_key,refit_reference,ridge_scores)

CASES=('ims_small_source','ims_overlap_source','cwru_load','severity_de','severity_fe')
BUDGETS=(5,10,150)
METHODS=('conv_labeled','pooled_conv_augmented','srk_conv_augmented','fixed_srk_log_raw_ridge',
         'anrs_raw','anrs_cnn','anrs_select','anrs_stable','anrs_random','rbf_svm','decision_stump')


def lookup_groups(data,split):
    lookup={v:i for i,v in enumerate(data['target_ids'])}
    groups={g:np.array([lookup[v] for v in split['target_'+g+'_ids']]) for g in ('train','val','test')}
    calibration=np.array([lookup[v] for v in split['calibration_ids']])
    assert not set(calibration)&set(np.concatenate(list(groups.values())))
    assert np.all(data['target_y'][calibration]==0)
    return groups,calibration


def prepare_case(case,data,seed,out):
    folder=out/case/f'seed_{seed}'
    folder.mkdir(parents=True)
    if case.startswith('ims') or case=='cwru_load':
        domain='ims' if case.startswith('ims') else 'cwru'
        old=ROOT/f'runs/novelty_paired_v2/{domain}/seed_{seed}'
        split=json.loads((old/'splits.json').read_text())
        source=ROOT/f'runs/overlap_diagnostic_v2/seed_{seed}/source.weights.h5' if case=='ims_overlap_source' else old/'source.weights.h5'
        shutil.copyfile(source,folder/'source.weights.h5')
        split['source_train_counts']=[800,800] if case=='ims_overlap_source' else split['source_train_counts']
    else:
        st,sv,se=phase_splits(data,'source',seed,(300,60,90))
        tt,tv,te=phase_splits(data,'target',seed+1000,(150,60,90))
        calibration=np.flatnonzero(data['target_phase']=='calibration')
        source_scaler=scaler_record(StandardScaler().fit(data['source_x'][st]))
        split={f'{d}_{g}_ids':data[d+'_ids'][ids].tolist()
               for d,groups in [('source',(st,sv,se)),('target',(tt,tv,te))]
               for g,ids in zip(('train','val','test'),groups)}
        split.update(calibration_ids=data['target_ids'][calibration].tolist(),source_scaler=source_scaler,
                     source_train_counts=np.bincount(data['source_y'][st],minlength=2).tolist())
        if case=='severity_fe':
            same=out/'severity_de'/f'seed_{seed}'/'source.weights.h5'
            de=dict(np.load(ROOT/'data/processed/anrs_controls_v1/severity_de.npz',allow_pickle=False))
            np.testing.assert_array_equal(data['source_x'],de['source_x'])
            np.testing.assert_array_equal(data['source_ids'],de['source_ids'])
            shutil.copyfile(same,folder/'source.weights.h5')
        else:
            tf.keras.utils.set_random_seed(seed)
            net=model()
            history=fit(net,net.trainable_variables,apply_transform(data['source_x'][st],source_scaler).astype('float32'),data['source_y'][st],100,seed)
            net.save_weights(folder/'source.weights.h5')
            split['source_history']=history
    split['source_sha256']=digest(folder/'source.weights.h5')
    write(folder/'splits.json',split)
    groups,calibration=lookup_groups(data,split)
    source=model()
    source.load_weights(folder/'source.weights.h5')
    return folder,split,groups,calibration,source.get_weights()


def svm_select(x,y,healthy,seed):
    folds=list(StratifiedKFold(3,shuffle=True,random_state=seed).split(x,y))
    selection=[]
    for log in (False,True):
        for c in (.1,1.,10.):
            oof=np.zeros(len(y),dtype=int)
            for train,hold in folds:
                scaler=mixed_moments(x[train],healthy,1.)
                z=transform(np.concatenate((x[train],healthy)),scaler,log)
                labels=np.concatenate((y[train],np.zeros(len(healthy),dtype=int)))
                clf=SVC(C=c,kernel='rbf',gamma='scale',class_weight='balanced')
                clf.fit(z,labels)
                oof[hold]=clf.predict(transform(x[hold],scaler,log))
            selection.append(dict(log=log,C=c,cv_balanced_accuracy=float(balanced_accuracy_score(y,oof))))
    chosen=min(selection,key=lambda r:(-r['cv_balanced_accuracy'],r['log'],r['C']))
    scaler=mixed_moments(x,healthy,1.)
    clf=SVC(C=chosen['C'],kernel='rbf',gamma='scale',class_weight='balanced')
    clf.fit(transform(np.concatenate((x,healthy)),scaler,chosen['log']),np.concatenate((y,np.zeros(len(healthy),dtype=int))))
    return clf,scaler,chosen,selection


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'runs/adaptive_reference_v1')
    p.add_argument('--seeds',default=','.join(map(str,SEEDS)))
    args=p.parse_args()
    if args.out.exists():
        p.error('Fresh output required')
    seeds=list(map(int,args.seeds.split(',')))
    assert len(set(seeds))==len(seeds)
    args.out.mkdir(parents=True)
    paths={case:ROOT/('data/processed/cwru_ims_paper_v2.npz' if case.startswith('ims') else
                     'data/processed/novelty_cwru_blocks_v2.npz' if case=='cwru_load' else
                     f'data/processed/anrs_controls_v1/{case}.npz') for case in CASES}
    write(args.out/'config.json',dict(seeds=seeds,budgets=BUDGETS,cases=CASES,methods=METHODS,
          primary='anrs_stable: raw10 features,fixed signed-log,alpha+lambda by TRAIN-CV MSE',alphas=ALPHAS,lambdas=LAMBDAS,
          design_history='Refined after one-seed511 smoke at10/150class and review of selection variance; all original variants retained.5class added to cover10total reading of paperFigure6.',
          data={k:dict(path=str(v),sha256=digest(v)) for k,v in paths.items()},
          code_sha256={str(v.relative_to(ROOT)):digest(v) for v in [Path(__file__),ROOT/'novelty/adaptive_reference_components.py',
            ROOT/'novelty/prepare_severity_control.py',ROOT/'novelty/fair_reference_components.py',ROOT/'novelty/fair_reference.py',ROOT/'baseline/tensorflow_audit.py']},
          selection='3-fold stratified CV ONLY within labeled TRAIN; fit every scaler within fold. No outer validation/test selection.',
          head_training='Labeled TRAIN plus same known-healthy calibration pool; balanced class loss. All methods may use same healthy pool.',
          cnn_budget='100/300updates at10/150class; ConvWB1680parameters',
          timing='Cold local setup including full CV search charged to each ANRS variant; source training/disk/test prediction excluded',
          source_reference='IMS original6+6 or explicitnonpaper800+800overlap; CWRU shared176+176source per seed',
          prior_test_exposure='Exploratory extension after earlier benchmark results; no independent confirmatory claim',
          no_device_or_author_replication_claim=True))
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.experimental.enable_op_determinism()
    tf.get_logger().setLevel('ERROR')
    rows=[]
    reference_matches=0
    for case in CASES:
        data=dict(np.load(paths[case],allow_pickle=False))
        tx,ty=data['target_x'],data['target_y']
        for seed in seeds:
            tf.keras.backend.clear_session()
            folder,split,groups,cal,source_weights=prepare_case(case,data,seed,args.out)
            tf.keras.utils.set_random_seed(seed+100)
            source=model()
            source.set_weights(source_weights)
            pretrained=tf.keras.Model(source.inputs[0],source.get_layer('fc1').output)
            pretrained.trainable=False
            encoder=lambda z:pretrained(np.asarray(z,dtype='float32'),training=False).numpy().astype('float64')
            tf.keras.utils.set_random_seed(seed+100)
            random_net=model()
            random_initial=[v.copy() for v in random_net.get_weights()]
            random_net.save_weights(folder/'random.weights.h5')
            random_encoder=tf.keras.Model(random_net.inputs[0],random_net.get_layer('fc1').output)
            random_encoder.trainable=False
            rand=lambda z:random_encoder(np.asarray(z,dtype='float32'),training=False).numpy().astype('float64')
            for budget in BUDGETS:
                pick=pick_budget(groups['train'],ty,budget,seed)
                x,y,healthy=tx[pick],ty[pick],tx[cal]
                episode=folder/f'n{budget}'
                episode.mkdir()
                # CV code has no test or outer-validation arguments.
                started=time.perf_counter()
                adaptive=select_reference(x,y,healthy,encoder,seed+300)
                search_seconds=time.perf_counter()-started
                write(episode/'selection.json',dict(selection=adaptive['selection'],folds=adaptive['folds'],search_seconds=search_seconds))
                for name in METHODS:
                    tf.keras.utils.set_random_seed(seed+100)
                    start=time.perf_counter()
                    directory=episode/name
                    directory.mkdir()
                    chosen,selection,record,head,net,clf=None,[],None,None,None,None
                    updates=0
                    history=[]
                    if name.startswith('anrs_'):
                        if name=='anrs_stable':
                            a=select_reference(x,y,healthy,None,seed+300,representations=('raw',),logs=(True,),criterion='mse')
                            chosen,selection,record,head=a['chosen'],a['selection'],a['scaler'],a['weights']
                            embedding=lambda z:z
                            elapsed=time.perf_counter()-start
                        elif name=='anrs_random':
                            a=select_reference(x,y,healthy,rand,seed+300,representations=('cnn',))
                            chosen,selection,record,head=a['chosen'],a['selection'],a['scaler'],a['weights']
                            embedding=rand
                            elapsed=time.perf_counter()-start
                        else:
                            rep={'anrs_raw':'raw','anrs_cnn':'cnn'}.get(name)
                            allowed=adaptive['selection'] if rep is None else [r for r in adaptive['selection'] if r['representation']==rep]
                            chosen=min(allowed,key=selection_key)
                            record,head=refit_reference(x,y,healthy,encoder,chosen)
                            selection=allowed
                            embedding=(lambda z:z) if chosen['representation']=='raw' else encoder
                            elapsed=search_seconds+time.perf_counter()-start
                        predict=lambda z:ridge_scores(embedding(transform(z,record,chosen['log'])),head)
                    elif name=='fixed_srk_log_raw_ridge':
                        record=mixed_moments(x,healthy,0.)
                        raw=transform(np.concatenate((x,healthy)),record,True)
                        fitted=WeightedRidge().fit(raw,np.concatenate((y,np.zeros(len(healthy),dtype=int))))
                        head=fitted.weights
                        chosen=dict(alpha=0.,log=True,representation='raw',lam=fitted.lam)
                        selection=fitted.selection
                        predict=lambda z:ridge_scores(transform(z,record,True),head)
                        elapsed=time.perf_counter()-start
                    elif name=='rbf_svm':
                        clf,record,chosen,selection=svm_select(x,y,healthy,seed+300)
                        predict=lambda z:np.column_stack((-clf.decision_function(transform(z,record,chosen['log'])),clf.decision_function(transform(z,record,chosen['log']))))
                        elapsed=time.perf_counter()-start
                    elif name=='decision_stump':
                        clf=DecisionTreeClassifier(max_depth=1,class_weight='balanced',random_state=seed)
                        clf.fit(np.concatenate((x,healthy)),np.concatenate((y,np.zeros(len(healthy),dtype=int))))
                        predict=lambda z:clf.predict_proba(z)
                        elapsed=time.perf_counter()-start
                    else:
                        net=model()
                        net.set_weights(source_weights)
                        if name=='pooled_conv_augmented':
                            sc=StandardScaler().fit(np.concatenate((x,healthy)))
                            record=scaler_record(sc)
                        else:
                            record=mixed_moments(x,healthy,1. if name=='conv_labeled' else 0.)
                        augmented=name!='conv_labeled'
                        train_x=np.concatenate((x,healthy)) if augmented else x
                        train_y=np.concatenate((y,np.zeros(len(healthy),dtype=int))) if augmented else y
                        updates=100*int(np.ceil(2*budget/128))
                        variables=variables_for(net,'conv_wb')
                        z=transform(train_x,record,False).astype('float32')
                        history=fit_updates(net,variables,z,train_y,updates,seed+200) if augmented else fit(net,variables,z,train_y,100,seed+200)
                        predict=lambda a:net(transform(a,record,False).astype('float32'),training=False).numpy()
                        elapsed=time.perf_counter()-start
                    test_scores,val_scores=predict(tx[groups['test']]),predict(tx[groups['val']])
                    if head is not None:
                        np.savez(directory/'head.npz',weights=head)
                        saved=np.load(directory/'head.npz',allow_pickle=False)['weights']
                        np.testing.assert_array_equal(saved,head)
                        if name.startswith('anrs_'):
                            used=rand if name=='anrs_random' else encoder
                            _,refitted=refit_reference(x,y,healthy,used,chosen)
                            np.testing.assert_array_equal(refitted,head)
                    if clf is not None:
                        joblib.dump(clf,directory/'classifier.joblib')
                        loaded=joblib.load(directory/'classifier.joblib')
                        actual=loaded.predict(tx[groups['test']]) if name=='decision_stump' else loaded.predict(transform(tx[groups['test']],record,chosen['log']))
                        np.testing.assert_array_equal(actual,test_scores.argmax(1))
                    if net is not None:
                        net.save_weights(directory/'model.weights.h5')
                        loaded=model()
                        loaded.load_weights(directory/'model.weights.h5')
                        np.testing.assert_allclose(loaded(transform(tx[groups['test']],record,False).astype('float32'),training=False).numpy(),test_scores,rtol=0,atol=1e-6)
                        allowed={id(v) for v in variables}
                        for v,w in zip(net.weights,source_weights):
                            if id(v) not in allowed:
                                np.testing.assert_array_equal(v.numpy(),w)
                    for a,b in zip(source.get_weights(),source_weights):
                        np.testing.assert_array_equal(a,b)
                    for a,b in zip(random_net.get_weights(),random_initial):
                        np.testing.assert_array_equal(a,b)
                    if name=='conv_labeled' and budget==150 and case in ('ims_small_source','ims_overlap_source'):
                        path=ROOT/f'runs/tensorflow_audit_v1/seed_{seed}/conv_wb.json' if case=='ims_small_source' else ROOT/f'runs/overlap_diagnostic_v2/seed_{seed}/n150_conv_wb_target.json'
                        previous=json.loads(path.read_text())
                        np.testing.assert_allclose(test_scores,previous['test_probabilities'],rtol=0,atol=1e-6)
                        reference_matches+=1
                    row=dict(dataset=case,seed=seed,per_class=budget,method=name,chosen=chosen,selection=selection,
                             scaler=record,labeled_ids=data['target_ids'][pick].tolist(),calibration_ids=data['target_ids'][cal].tolist(),
                             calibration_count=0 if name=='conv_labeled' else len(cal),optimizer_updates=updates,history=history,
                             trainable_parameters=1680 if net is not None else int(head.size) if head is not None else None,
                             persistent_head_bytes=int(head.nbytes) if head is not None else 0,adaptation_setup_seconds=elapsed,
                             test=scores(test_scores.argmax(1),ty[groups['test']]),validation=scores(val_scores.argmax(1),ty[groups['val']]),
                             test_scores=test_scores.tolist(),validation_scores=val_scores.tolist(),test_labels=ty[groups['test']].tolist())
                    write(directory/'result.json',row)
                    rows.append(row)
                write(args.out/'rows.json',rows)
                print(f'{case} seed{seed} n{budget}: '+', '.join(f"{r['method']}={100*r['test']['accuracy']:.2f}" for r in rows[-len(METHODS):]),flush=True)
    # SVM/tree trainable parameters do not have the CNN parameter meaning.
    write(args.out/'summary.json',summarise(rows))
    write(args.out/'verification.json',dict(verified_results=len(rows),native_reference_matches=reference_matches,
          checks=['Training-only3fold selection','Every scaler refit inside fold','External validation not used in selection',
                  'Same extra healthy reference for controls','Same held-out IDs/source per seed','Saved classifiers/weights reproduce predictions',
                  'Analytic heads independently refit','Frozen source/random encoders unchanged'],exact_author_replication=False))


if __name__=='__main__':
    main()
