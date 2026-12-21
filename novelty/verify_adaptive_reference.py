"""Independent reload, refit and protocol audit of the ANRS study."""
import argparse
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'baseline'))
import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler
from adaptive_reference_study import tf,model,digest,write,lookup_groups
from adaptive_reference_components import mixed_moments,transform,refit_reference,ridge_scores,selection_key
from fair_reference_components import WeightedRidge


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,default=ROOT/'runs/adaptive_reference_v2')
    args=p.parse_args()
    config=json.loads((args.run/'config.json').read_text())
    for file,sha in config['code_sha256'].items():
        assert digest(ROOT/file)==sha, file
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.threading.set_intra_op_parallelism_threads(1)
    checked,heads=0,0
    for case,description in config['data'].items():
        assert digest(description['path'])==description['sha256']
        data=dict(np.load(description['path'],allow_pickle=False))
        tx,ty=data['target_x'],data['target_y']
        lookup={v:i for i,v in enumerate(data['target_ids'])}
        for seed in config['seeds']:
            tf.keras.backend.clear_session()
            folder=args.run/case/f'seed_{seed}'
            split=json.loads((folder/'splits.json').read_text())
            groups,cal=lookup_groups(data,split)
            assert digest(folder/'source.weights.h5')==split['source_sha256']
            source=model()
            source.load_weights(folder/'source.weights.h5')
            source_weights=source.get_weights()
            pre=tf.keras.Model(source.inputs[0],source.get_layer('fc1').output)
            encoder=lambda z:pre(np.asarray(z,dtype='float32'),training=False).numpy().astype('float64')
            random=model()
            random.load_weights(folder/'random.weights.h5')
            rand_model=tf.keras.Model(random.inputs[0],random.get_layer('fc1').output)
            rand=lambda z:rand_model(np.asarray(z,dtype='float32'),training=False).numpy().astype('float64')
            for budget in config['budgets']:
                episode=folder/f'n{budget}'
                cv=json.loads((episode/'selection.json').read_text())
                for name in config['methods']:
                    directory=episode/name
                    r=json.loads((directory/'result.json').read_text())
                    pick=np.array([lookup[v] for v in r['labeled_ids']])
                    assert set(pick)<=set(groups['train'])
                    assert np.bincount(ty[pick],minlength=2).tolist()==[budget,budget]
                    assert r['calibration_ids']==split['calibration_ids']
                    test=tx[groups['test']]
                    if name=='decision_stump':
                        clf=joblib.load(directory/'classifier.joblib')
                        predicted=clf.predict_proba(test)
                    elif name=='rbf_svm':
                        record=mixed_moments(tx[pick],tx[cal],1.)
                        assert record==r['scaler']
                        clf=joblib.load(directory/'classifier.joblib')
                        margin=clf.decision_function(transform(test,record,r['chosen']['log']))
                        predicted=np.column_stack((-margin,margin))
                        assert r['chosen']==min(r['selection'],key=lambda a:(-a['cv_balanced_accuracy'],a['log'],a['C']))
                    elif name.startswith('anrs') or name=='fixed_srk_log_raw_ridge':
                        chosen=r['chosen']
                        record=mixed_moments(tx[pick],tx[cal],chosen['alpha'])
                        assert record==r['scaler']
                        head=np.load(directory/'head.npz',allow_pickle=False)['weights']
                        embed=rand if name=='anrs_random' else encoder
                        if name=='fixed_srk_log_raw_ridge':
                            train=transform(np.concatenate((tx[pick],tx[cal])),record,True)
                            labels=np.concatenate((ty[pick],np.zeros(len(cal),dtype=int)))
                            fitted=WeightedRidge().fit(train,labels)
                            np.testing.assert_array_equal(fitted.weights,head)
                        else:
                            _,fitted=refit_reference(tx[pick],ty[pick],tx[cal],embed,chosen)
                            np.testing.assert_array_equal(fitted,head)
                            if name=='anrs_stable':
                                assert all(a['representation']=='raw' and a['log'] for a in r['selection'])
                                best=min(r['selection'],key=lambda a:(round(a['cv_mse'],12),a['representation']!='raw',-a['lam'],abs(a['alpha']-.5),a['alpha']))
                            else:
                                best=min(r['selection'],key=selection_key)
                            assert chosen==best
                        z=transform(test,record,chosen['log'])
                        predicted=ridge_scores(z if chosen['representation']=='raw' else embed(z),head)
                        heads+=1
                    else:
                        record=scaler_record= r['scaler']
                        if name=='pooled_conv_augmented':
                            sc=StandardScaler().fit(np.concatenate((tx[pick],tx[cal])))
                            np.testing.assert_array_equal(sc.mean_,record['mean'])
                            np.testing.assert_array_equal(sc.scale_,record['scale'])
                        else:
                            assert record==mixed_moments(tx[pick],tx[cal],1. if name=='conv_labeled' else 0.)
                        net=model()
                        net.load_weights(directory/'model.weights.h5')
                        predicted=net(transform(test,record,False).astype('float32'),training=False).numpy()
                        for layer in ('fc1','fc2'):
                            for a,b in zip(net.get_layer(layer).get_weights(),source.get_layer(layer).get_weights()):
                                np.testing.assert_array_equal(a,b)
                        assert r['optimizer_updates']==100*int(np.ceil(2*budget/128))
                    np.testing.assert_allclose(predicted,r['test_scores'],rtol=0,atol=1e-6)
                    assert r['test_labels']==ty[groups['test']].tolist()
                    assert np.isclose(r['test']['accuracy'],np.mean(predicted.argmax(1)==ty[groups['test']]))
                    checked+=1
                for fold in cv['folds']:
                    assert not set(fold['fit'])&set(fold['holdout'])
                    assert sorted(fold['fit']+fold['holdout'])==list(range(2*budget))
            print(f'Verified {case} seed{seed}',flush=True)
    result=dict(independently_verified_results=checked,independently_refit_heads=heads,
                test_and_validation_used_for_selection=False,exact_author_replication=False,
                checks=['Code/data hashes match pre-training plan','Disjoint labeled/calibration/outer test',
                        'Ridge selection matches saved TRAIN-CV criterion','Raw stable branch uses no source encoder',
                        'Every input scaler refit from labeled TRAIN/calibration','All saved predictions independently reproduced',
                        'All Ridge heads refit from labeled TRAIN+calibration','Frozen dense weights match source'])
    write(args.run/'independent_verification.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
