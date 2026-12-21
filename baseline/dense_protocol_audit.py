"""Dense/no-transfer protocol sensitivity, never recovery by accuracy matching.

Keep two fixed local source checkpoints, cross four target protocols and two
explicit scaler scopes. Dense-hidden/head-only controls are non-paper ablations.
All conditions are fixed before running and every result is retained.
"""
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'novelty'))
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow_audit import tf,model,fit,variables_for,SEEDS
from sampling_audit import write,digest
from study_components import scaler_record,apply_transform

POLICIES=('random_paper100','endpoints_paper100','endpoints_code100','endpoints_code150')
METHODS=('none_source','normalization_only','dense_wb','conv_wb')

def variables(net,name):
    if name in ('none_source','normalization_only'):return []
    if name in ('dense_hidden','dense_head'):
        layer=net.get_layer('fc1' if name=='dense_hidden' else 'fc2')
        return [layer.kernel,layer.bias]
    return variables_for(net,name)

def main():
    out=ROOT/'runs/dense_protocol_v1'
    if out.exists():raise RuntimeError('Fresh output required')
    out.mkdir(parents=True)
    path=ROOT/'data/processed/cwru_ims_paper_v2.npz'
    data=dict(np.load(path,allow_pickle=False))
    x,y=data['target_x'],data['target_y']
    lookup={v:i for i,v in enumerate(data['target_ids'])}
    endpoints=np.r_[np.arange(300),np.arange(len(y)-301,len(y)-1)]
    assert np.bincount(y[endpoints]).tolist()==[300,300]
    write(out/'config.json',dict(code_sha256=digest(Path(__file__)),data_sha256=digest(path),seeds=SEEDS,
        policies=POLICIES,methods=METHODS,extra_ablation=['dense_hidden784','dense_head34'],
        epochs='100 except endpoints_code150:150; fixed final epoch',optimizer='Native Adam.001 epsilon1e-7',
        loss='Native Keras BCE',batch_size=128,source_checkpoints=['small6+6','overlap800+800_NONPAPER'],
        author_checkpoint_available=False,author_processed_csv_available=False,exact_author_replication=False,
        scaler_scopes='TRAIN only for all policies; separate all-selected600 DIAGNOSTIC only for code150',
        uncertainty='Public convolutional script target settings extended to Dense; not verified original Dense protocol',
        selection='None; all480 conditions retained, no selection by test/paper proximity',
        source_provenance='Actual overlap source IDs from source.npz; copied legacy source IDs in old splits are not used'))
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.experimental.enable_op_determinism()
    rows=[]
    source_checks=[]
    for seed in SEEDS:
        native=json.loads((ROOT/f'runs/tensorflow_audit_v1/seed_{seed}/splits.json').read_text())
        random_groups={g:np.array([lookup[i] for i in native['target_'+g+'_ids']]) for g in ('train','val','test')}
        tt,rest=train_test_split(endpoints,test_size=.5,stratify=y[endpoints],random_state=seed+1000)
        tv,te=train_test_split(rest,test_size=.6,stratify=y[rest],random_state=seed+1000)
        endpoint_groups=dict(train=tt,val=tv,test=te)
        original=json.loads((ROOT/f'runs/author_protocol_v1/small/seed_{seed}/conv_wb/splits.json').read_text())
        code_groups={g:np.array([lookup[i] for i in original[g+'_ids']]) for g in ('train','val','test')}
        for source_name,run in [('small','tensorflow_audit_v1'),('overlap','overlap_diagnostic_v2')]:
            source_dir=ROOT/f'runs/{run}/seed_{seed}'
            split=json.loads((source_dir/'splits.json').read_text())
            source_path=source_dir/'source.weights.h5'
            if source_name=='small':
                sx=data['source_x'];mapping={v:i for i,v in enumerate(data['source_ids'])}
                si=np.array([mapping[i] for i in split['source_train_ids']])
                source_ids=data['source_ids'][si].tolist()
            else:
                overlap=dict(np.load(ROOT/'runs/overlap_diagnostic_v2/source.npz',allow_pickle=False))
                sx=overlap['x'];si=np.flatnonzero(overlap['phase']=='train');source_ids=overlap['ids'][si].tolist()
                assert len(si)==1600
            scs=StandardScaler().fit(sx[si])
            np.testing.assert_allclose(scs.mean_,split['source_scaler']['mean'],rtol=1e-12,atol=1e-12)
            np.testing.assert_allclose(scs.scale_,split['source_scaler']['scale'],rtol=1e-12,atol=1e-12)
            source_record=scaler_record(scs)
            source_checks.append(dict(source=source_name,seed=seed,actual_source_train_count=len(si),source_sha256=digest(source_path)))
            for policy in POLICIES:
                groups=random_groups if policy=='random_paper100' else endpoint_groups if policy=='endpoints_paper100' else code_groups
                flat=np.concatenate(list(groups.values()))
                assert len(flat)==len(set(flat))==600
                directory=out/source_name/f'seed_{seed}'/policy
                directory.mkdir(parents=True)
                write(directory/'splits.json',dict(source_path=str(source_path),source_sha256=digest(source_path),actual_source_train_ids=source_ids,
                    source_scaler=source_record,**{g+'_ids':data['target_ids'][v].tolist() for g,v in groups.items()}))
                epochs=150 if policy.endswith('150') else 100
                scopes=('target_train_clean','target_all_DIAGNOSTIC') if policy.endswith('150') else ('target_train_clean',)
                methods=METHODS+('dense_hidden','dense_head') if policy.endswith('150') else METHODS
                for scope in scopes:
                    target_scaler=StandardScaler().fit(x[endpoints if scope.endswith('DIAGNOSTIC') else groups['train']])
                    for name in methods:
                        tf.keras.backend.clear_session();tf.keras.utils.set_random_seed(seed+100)
                        net=model();net.load_weights(source_path);initial=net.get_weights()
                        params=variables(net,name)
                        scaler=scs if name=='none_source' else target_scaler
                        record=scaler_record(scaler)
                        history=fit(net,params,scaler.transform(x[groups['train']]).astype('float32'),y[groups['train']],epochs,seed+200) if params else []
                        prob=net(scaler.transform(x[groups['test']]).astype('float32'),training=False).numpy()
                        vp=net(scaler.transform(x[groups['val']]).astype('float32'),training=False).numpy()
                        allowed={id(v) for v in params}
                        for variable,value in zip(net.weights,initial):
                            if id(variable) not in allowed:np.testing.assert_array_equal(variable.numpy(),value)
                        namepath=directory/f'{scope}__{name}'
                        net.save_weights(str(namepath)+'.weights.h5')
                        row=dict(source=source_name,seed=seed,policy=policy,scope=scope,method=name,
                            epochs=epochs if params else 0,trainable_parameters=sum(int(np.prod(v.shape)) for v in params),
                            train_counts=np.bincount(y[groups['train']],minlength=2).tolist(),scaler=record,
                            test_accuracy=float(np.mean(prob.argmax(1)==y[groups['test']])),
                            validation_accuracy=float(np.mean(vp.argmax(1)==y[groups['val']])),
                            test_probabilities=prob.tolist(),test_labels=y[groups['test']].tolist(),history=history)
                        write(Path(str(namepath)+'.json'),row);rows.append(row)
                        if source_name=='small' and policy=='random_paper100' and name in ('none_source','dense_wb','conv_wb'):
                            ref='none' if name=='none_source' else name
                            prev=json.loads((ROOT/f'runs/tensorflow_audit_v1/seed_{seed}/{ref}.json').read_text())
                            np.testing.assert_allclose(prob,prev['test_probabilities'],rtol=0,atol=1e-6)
                print(source_name,seed,policy,[(r['method'],r['scope'],round(100*r['test_accuracy'],2)) for r in rows if r['source']==source_name and r['seed']==seed and r['policy']==policy],flush=True)
        write(out/'rows.json',rows)
    assert len(rows)==480
    summary=[]
    for key in dict.fromkeys((r['source'],r['policy'],r['scope'],r['method']) for r in rows):
        group=[r for r in rows if (r['source'],r['policy'],r['scope'],r['method'])==key]
        vals=np.array([100*r['test_accuracy'] for r in group])
        summary.append(dict(zip(('source','policy','scope','method'),key),runs=len(vals),mean=float(vals.mean()),sd=float(vals.std(ddof=1))))
    write(out/'summary.json',summary)
    write(out/'source_provenance.json',source_checks)
    # Separate reload pass, including scaler scopes, frozen weights and labels.
    checked=0
    for row in rows:
        directory=out/row['source']/f"seed_{row['seed']}"/row['policy']
        s=json.loads((directory/'splits.json').read_text());ids={g:np.array([lookup[i] for i in s[g+'_ids']]) for g in ('train','val','test')}
        record=s['source_scaler'] if row['method']=='none_source' else scaler_record(StandardScaler().fit(x[endpoints if row['scope'].endswith('DIAGNOSTIC') else ids['train']]))
        np.testing.assert_allclose(record['mean'],row['scaler']['mean'],rtol=0,atol=0)
        np.testing.assert_allclose(record['scale'],row['scaler']['scale'],rtol=0,atol=0)
        net=model();net.load_weights(s['source_path']);original=net.get_weights()
        net.load_weights(directory/f"{row['scope']}__{row['method']}.weights.h5")
        allowed={id(v) for v in variables(net,row['method'])}
        for variable,value in zip(net.weights,original):
            if id(variable) not in allowed:np.testing.assert_array_equal(variable.numpy(),value)
        prob=net(apply_transform(x[ids['test']],record).astype('float32'),training=False).numpy()
        np.testing.assert_allclose(prob,row['test_probabilities'],rtol=0,atol=1e-6)
        assert np.isclose(np.mean(prob.argmax(1)==y[ids['test']]),row['test_accuracy'])
        checked+=1
    write(out/'verification.json',dict(reloaded_models=checked,native_reference_matches=30,source_provenance_checked=20,
        train_and_diagnostic_scaler_scopes_verified=True,frozen_parameters_verified=True,exact_author_replication=False))
    print('Completed and independently verified:',checked,flush=True)

if __name__=='__main__':main()
