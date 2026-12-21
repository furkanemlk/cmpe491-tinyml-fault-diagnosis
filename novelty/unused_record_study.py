"""Locked new ball-record evaluation. No tuning after final test is opened."""
import json
import math
import shutil
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'baseline'),str(ROOT/'scripts'),str(ROOT/'src')]
import numpy as np
from scipy.io import loadmat
from bearing_tl.features import extract_features,nonoverlap_windows,FEATURE_NAMES
from prepare_data import drive_end_key
from bias_reference_study import tf,model,reset,variables_for,fit_updates,source_healthy
from bias_reference_components import fit_calibration,calibrated
from structured_reference_study import read,write,digest,metrics

OUT=ROOT/'runs/unused_ball_records_v1'
SEEDS=(711,722,733,744,755,766,777,788,799,810)
METHODS=('target_bias','pooled_bias','healthy_bias','target_wb','healthy_wb','healthy_frozen')


def features(path):
    m=loadmat(path); key=drive_end_key(m,int(path.stem))
    x=extract_features(nonoverlap_windows(m[key],2000))
    ids=np.array([f'CWRU/{path.name}/{key}/{i*2000}:{(i+1)*2000}' for i in range(len(x))])
    return x,ids


def main():
    assert not (OUT/'config.json').exists(),'Preserve old runs'
    lock=read(OUT/'protocol_lock.json')
    assert digest(ROOT/'novelty/UNUSED_RECORD_DESIGN.md')==lock['protocol_sha256']
    raw=ROOT/'data/raw/cwru'; new=ROOT/'data/raw/cwru_ball_holdout_v1'
    manifest=read(new/'manifest.json')
    for e in manifest: assert digest(new/e['file'])==e['sha256']
    # Fixed protocol and all source hashes are recorded before extracting test features.
    checkpoints={str(s):str(ROOT/f'runs/strong_baseline_novelty_v1/severity_de/seed_{s}/source.weights.h5') for s in SEEDS}
    cfg=dict(date='2026-10-22',lock=lock,seeds=SEEDS,methods=METHODS,budgets=[10,150],
             source_hashes={s:digest(p) for s,p in checkpoints.items()},
             raw_hashes={str(p):digest(p) for p in [raw/'99.mat',raw/'100.mat',new/'124.mat',new/'125.mat',new/'192.mat']},
             official_labels=True,normal_test_historically_seen=True,new_ball_records=True,
             independent_machine=False,code_sha256=digest(Path(__file__)),test_selection='None')
    write(OUT/'config.json',cfg)
    xa,ia=features(raw/'99.mat'); xf,iff=features(new/'124.mat')
    ncal=int(.1*len(xa));h=xa[:ncal];hids=ia[:ncal]; xa=xa[ncal+2:];ia=ia[ncal+2:]
    xh,ih=features(raw/'100.mat')
    tests={}
    for name,file in [('ball007','125.mat'),('ball014','192.mat')]:
        xx,ii=features(new/file)
        tests[name]=(np.concatenate((xh,xx)),np.r_[np.zeros(len(xh),int),np.ones(len(xx),int)],np.r_[ih,ii])
    payload=dict(healthy_x=h,healthy_ids=hids,adapt_healthy_x=xa,adapt_healthy_ids=ia,adapt_fault_x=xf,adapt_fault_ids=iff)
    for name,(xt,yt,it) in tests.items():
        payload.update({name+'_x':xt,name+'_y':yt,name+'_ids':it})
    np.savez_compressed(OUT/'prepared.npz',**payload)
    cfg['prepared_sha256']=digest(OUT/'prepared.npz');write(OUT/'config.json',cfg)
    write(OUT/'data_counts.json',dict(healthy_reference=len(h),adaptation_healthy=len(xa),adaptation_fault=len(xf),
          tests={k:np.bincount(v[1]).tolist() for k,v in tests.items()},feature_names=FEATURE_NAMES))
    source_data=dict(np.load(ROOT/'data/processed/anrs_controls_v1/severity_de.npz',allow_pickle=False))
    tf.config.threading.set_inter_op_parallelism_threads(1);tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.experimental.enable_op_determinism();tf.get_logger().setLevel('ERROR')
    rows=[]
    for seed in SEEDS:
        sp=read(ROOT/f'runs/strong_baseline_novelty_v1/severity_de/seed_{seed}/splits.json')
        assert all(v.split('/')[1] not in ('99.mat','100.mat','124.mat','125.mat','192.mat') for v in sp['source_train_ids'])
        sz,_=source_healthy(source_data,'severity_de',sp)
        for budget in (10,150):
            if min(len(xa),len(xf))<budget: continue
            rng=np.random.default_rng(seed)
            a=rng.permutation(len(xa))[:budget];f=rng.permutation(len(xf))[:budget]
            x=np.concatenate((xa[a],xf[f]));y=np.repeat([0,1],budget);ids=np.r_[ia[a],iff[f]]
            for name in METHODS:
                kind=name.split('_')[0];frozen=name.endswith('frozen');wb=name.endswith('_wb')
                reset(seed+100);net=model();net.load_weights(checkpoints[str(seed)]);initial=net.get_weights()
                calibration=fit_calibration(kind,x,h,sz)
                xx=x if kind=='target' else np.concatenate((x,h))
                yy=y if kind=='target' else np.r_[y,np.zeros(len(h),int)]
                trainids=ids if kind=='target' else np.r_[ids,hids]
                params=[] if frozen else variables_for(net,'conv_wb' if wb else 'conv_bias')
                updates=0 if frozen else 600*math.ceil(2*budget/128);lr=None if frozen else (.003 if wb else .1)
                start=time.perf_counter()
                history,seen,state=([],0,{}) if frozen else fit_updates(net,params,calibrated(xx,calibration),yy,updates,seed+200,lr)
                elapsed=time.perf_counter()-start
                directory=OUT/f'seed_{seed}'/f'n{budget}'/name;directory.mkdir(parents=True)
                net.save_weights(directory/'model.weights.h5')
                allowed={id(v) for v in params}
                for v,old in zip(net.weights,initial):
                    if id(v) not in allowed:np.testing.assert_array_equal(v.numpy(),old)
                result=dict(seed=seed,per_class=budget,method=name,learning_rate=lr,updates=updates,
                    source_sha256=cfg['source_hashes'][str(seed)],updated_parameters=sum(int(np.prod(v.shape)) for v in params),
                    labeled_ids=ids.tolist(),calibration_ids=hids.tolist() if kind!='target' else [],train_ids=trainids.tolist(),
                    transform=calibration,history=history,examples_seen=seen,state=state,fit_seconds=elapsed,tests={})
                for task,(xt,yt,it) in tests.items():
                    assert not set(it)&set(trainids)
                    scores=net(calibrated(xt,calibration),training=False).numpy()
                    result['tests'][task]=dict(metrics=metrics(scores.argmax(1),yt),ids=it.tolist(),labels=yt.tolist(),scores=scores.tolist())
                    rows.append(dict(dataset=task,seed=seed,per_class=budget,method=name,test=result['tests'][task]['metrics']))
                write(directory/'result.json',result)
            print('FIT',seed,budget,'all6methods',flush=True)
            write(OUT/'rows.json',rows)
    summaries=[]
    for dataset,budget,name in dict.fromkeys((r['dataset'],r['per_class'],r['method']) for r in rows):
        g=[r for r in rows if (r['dataset'],r['per_class'],r['method'])==(dataset,budget,name)]
        rec=dict(dataset=dataset,per_class=budget,method=name,runs=len(g))
        for metric in ('accuracy','f1_fault','recall_fault','false_alarm'):
            v=[100*r['test'][metric] for r in g];rec[metric+'_mean']=float(np.mean(v));rec[metric+'_sd']=float(np.std(v,ddof=1))
        summaries.append(rec)
    write(OUT/'summary.json',summaries)
    print('COMPLETE',len(rows),'test panels',flush=True)


if __name__=='__main__':main()
