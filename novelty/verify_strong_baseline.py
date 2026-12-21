"""Independent reload/refit and data-budget audit of the strong-baseline study."""
import argparse
import json
import math
from pathlib import Path

from strong_baseline_study import (ROOT, tf, np, joblib, model, reset, encoder_for,
    digest, write, scores, METHODS, StandardScaler, scaler_record, transform,
    WeightedRidge, select_reference, refit_reference, ridge_scores, ims_calibration)


def audit_source(run,case,data,folder,split):
    assert digest(folder/'source.weights.h5')==split['source_sha256']
    if case=='ims_strong':
        source_data=dict(np.load(ROOT/'runs/accuracy_level_v1/source.npz',allow_pickle=False))
        source_ids=split['source_ids']['train']
        lookup={v:i for i,v in enumerate(source_data['ids'])}
        training=source_data['x'][[lookup[v] for v in source_ids]]
        assert split['source_parent_weights_sha256']==split['source_sha256']
        assert digest(Path(split['source_parent'])/'source.weights.h5')==split['source_sha256']
    else:
        lookup={v:i for i,v in enumerate(data['source_ids'])}
        ids=np.asarray([lookup[v] for v in split['source_train_ids']])
        training=data['source_x'][ids]
        assert np.all(data['source_phase'][ids]=='train')
        source_records={v.split('/')[1] for v in data['source_ids']}
        target_records={v.split('/')[1] for v in data['target_ids']}
        assert not source_records&target_records
        assert len(set(sum((split['source_'+g+'_ids'] for g in ('train','val','test')),[]))) == sum(len(split['source_'+g+'_ids']) for g in ('train','val','test'))
    assert scaler_record(StandardScaler().fit(training))==split['source_scaler']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=ROOT/'runs/strong_baseline_novelty_v1')
    args=parser.parse_args();config=json.loads((args.run/'config.json').read_text())
    for file,sha in config['code_sha256'].items():assert digest(ROOT/file)==sha,file
    assert config['parent_dense_selection_sha256']==digest(ROOT/'runs/accuracy_level_v1/selection.json')
    assert config['parent_conv_selection_sha256']==digest(ROOT/'runs/accuracy_level_conv_v1/selection.json')
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.get_logger().setLevel('ERROR')
    checked,heads,reference=0,0,0
    for case,description in config['data'].items():
        assert digest(description['path'])==description['sha256']
        data=dict(np.load(description['path'],allow_pickle=False));tx,ty=data['target_x'],data['target_y']
        lookup={v:i for i,v in enumerate(data['target_ids'])}
        for seed in config['seeds']:
            tf.keras.backend.clear_session()
            folder=args.run/case/f'seed_{seed}';split=json.loads((folder/'splits.json').read_text())
            audit_source(args.run,case,data,folder,split)
            groups={g:np.asarray([lookup[v] for v in split['target_'+g+'_ids']]) for g in ('train','val','test')}
            flat=np.concatenate(list(groups.values()))
            assert len(flat)==len(set(flat.tolist()))
            cal=np.asarray([lookup[v] for v in split['calibration_ids']])
            assert not set(cal)&set(flat) and np.all(ty[cal]==0)
            if case=='ims_strong':np.testing.assert_array_equal(cal,ims_calibration(data,split))
            else:
                assert np.all(data['target_phase'][cal]=='calibration')
                for g,indices in groups.items():assert np.all(data['target_phase'][indices]==g)
            source=model();source.load_weights(folder/'source.weights.h5');source_weights=source.get_weights()
            for budget in config['budgets']:
                first_pick=None
                for name in config['methods']:
                    directory=folder/f'n{budget}'/name
                    row=json.loads((directory/'result.json').read_text())
                    pick=np.asarray([lookup[v] for v in row['labeled_ids']])
                    assert set(pick)<=set(groups['train'])
                    assert np.bincount(ty[pick],minlength=2).tolist()==[budget,budget]
                    if first_pick is None:first_pick=pick
                    np.testing.assert_array_equal(first_pick,pick)
                    expected_train=np.concatenate((pick,cal)) if row['augmented'] else pick
                    assert row['train_ids']==data['target_ids'][expected_train].tolist()
                    assert row['train_counts']==np.bincount(ty[expected_train],minlength=2).tolist()
                    assert not set(expected_train)&set(groups['val']) and not set(expected_train)&set(groups['test'])
                    if row['calibration_count']:
                        assert row['calibration_ids']==split['calibration_ids']
                    else:assert row['calibration_ids']==[]
                    net=None
                    path=directory/'model.weights.h5'
                    if path.exists():net=model();net.load_weights(path)
                    if name=='decision_stump':
                        assert row['scaler'] is None and row['scaler_fit_ids']==[]
                        classifier=joblib.load(directory/'classifier.joblib')
                        test=classifier.predict_proba(tx[groups['test']])
                        val=classifier.predict_proba(tx[groups['val']])
                    else:
                        record=row['scaler']
                        if name=='anrs_stable':
                            adaptive=select_reference(tx[pick],ty[pick],tx[cal],None,seed+300,
                                representations=('raw',),logs=(True,),criterion='mse')
                            assert adaptive['chosen']==row['chosen']
                            assert adaptive['selection']==row['selection']
                            assert adaptive['scaler']==record
                            assert adaptive['folds']==json.loads((directory/'folds.json').read_text())
                            actual=adaptive['weights']
                        else:
                            fit_ids=np.asarray([lookup[v] for v in row['scaler_fit_ids']])
                            expected=(cal if row['scale_kind']=='srk' else np.concatenate((pick,cal))
                                      if row['scale_kind']=='pooled' else pick)
                            np.testing.assert_array_equal(fit_ids,expected)
                            assert scaler_record(StandardScaler().fit(tx[fit_ids]))==record
                        if name in METHODS[:6]:
                            initial=source_weights[:4] if name=='dense_labeled' else source_weights[4:]
                            values=net.get_weights()[:4] if name=='dense_labeled' else net.get_weights()[4:]
                            for a,b in zip(initial,values):np.testing.assert_array_equal(a,b)
                            assert row['target_epochs']==600 and row['learning_rate']==.003
                            assert row['optimizer_updates']==600*math.ceil(2*budget/128)
                            assert len(row['history'])==(row['optimizer_updates'] if row['augmented'] else 600)
                            test=net(transform(tx[groups['test']],record,False).astype('float32'),training=False).numpy()
                            val=net(transform(tx[groups['val']],record,False).astype('float32'),training=False).numpy()
                        else:
                            embedding=lambda x:np.asarray(x,dtype='float64')
                            if net is not None:
                                expected_weights=source_weights
                                if name=='srk_log_random_ridge':
                                    reset(seed+100);expected_weights=model().get_weights()
                                for a,b in zip(net.get_weights(),expected_weights):np.testing.assert_array_equal(a,b)
                                embedding=encoder_for(net)
                            if name!='anrs_stable':
                                fitted=WeightedRidge().fit(embedding(transform(tx[expected_train],record,True)),ty[expected_train])
                                actual=fitted.weights
                                assert fitted.selection==row['selection'] and fitted.lam==row['chosen']['lam']
                            persisted=np.load(directory/'head.npz',allow_pickle=False)['weights']
                            np.testing.assert_array_equal(persisted,actual)
                            test=ridge_scores(embedding(transform(tx[groups['test']],record,True)),persisted)
                            val=ridge_scores(embedding(transform(tx[groups['val']],record,True)),persisted)
                            assert row['optimizer_updates']==0
                            heads+=1
                    np.testing.assert_allclose(test,row['test_scores'],rtol=0,atol=1e-6)
                    np.testing.assert_allclose(val,row['validation_scores'],rtol=0,atol=1e-6)
                    assert scores(test.argmax(1),ty[groups['test']])==row['test']
                    assert scores(val.argmax(1),ty[groups['val']])==row['validation']
                    assert row['test_labels']==ty[groups['test']].tolist()
                    if row['native_reference_match']:
                        assert case=='ims_strong' and budget==150
                        previous=(ROOT/f'runs/accuracy_level_conv_v1/evaluation/seed_{seed}/conv_wb.json' if name=='conv_labeled' else
                                  ROOT/f'runs/accuracy_level_v1/evaluation/seed_{seed}/selected/dense_wb.json')
                        np.testing.assert_allclose(test,json.loads(previous.read_text())['test_probabilities'],rtol=0,atol=1e-6)
                        reference+=1
                    checked+=1
            print('Verified',case,seed,flush=True)
    expected=len(config['cases'])*len(config['seeds'])*len(config['budgets'])*len(config['methods'])
    assert checked==expected
    write(args.run/'independent_verification.json',dict(independently_verified_results=checked,
        verifier_sha256=digest(Path(__file__)),
        independently_refit_heads=heads,native_reference_matches=reference,
        source_models_checked=len(config['cases'])*len(config['seeds']),
        all_seeds_and_methods_reported=True,exact_author_replication=False,
        checks=['Code/data hashes','Source train-only scaler and source provenance','Disjoint calibration/full held-out pool',
                'Same labeled budget and test IDs for every method','Raw-block source/target phases in controls',
                'TRAIN-only head selection independently repeated','All scaler fits recalculated',
                'Saved predictions and metrics independently reproduced','Frozen weights','Matched CNN updates']))
    print('INDEPENDENT VERIFICATION COMPLETE',checked,heads,reference,flush=True)


if __name__=='__main__':main()
