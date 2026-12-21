"""Fixed exploratory stress study. Training completes before test evaluation."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'novelty'), str(ROOT/'baseline')]
from bias_reference_study import tf, model, reset, variables_for, fit_updates
from bias_reference_components import fit_calibration, calibrated
from reference_robustness_components import SCENARIOS, episode, robust_calibration
from structured_reference_study import read, write, digest, metrics

OLD = ROOT/'runs/unused_ball_records_v1'
OUT = ROOT/'runs/reference_robustness_v2'
SEEDS = (711,722,733,744,755,766,777,788,799,810)
METHODS = ('pooled', 'healthy', 'robust')
MODES = ('calibration_only', 'augmented', 'clean_scaler_augmented')


def source(seed):
    return ROOT/f'runs/strong_baseline_novelty_v1/severity_de/seed_{seed}/source.weights.h5'


def transform(kind, x, h):
    return robust_calibration(x,h) if kind=='robust' else fit_calibration(kind,x,h,h)


def setup():
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.experimental.enable_op_determinism()
    tf.get_logger().setLevel('ERROR')


def assert_lock(run):
    cfg = read(run/'config.json')
    assert digest(OLD/'prepared.npz') == cfg['prepared_sha256']
    for p,h in cfg['code_sha256'].items(): assert digest(ROOT/p)==h
    for seed,h in cfg['source_sha256'].items(): assert digest(source(int(seed)))==h
    return cfg


def run_study(run):
    if run.exists(): raise FileExistsError('Use a fresh output directory; preserve old runs')
    run.mkdir(parents=True)
    old=read(OLD/'config.json')
    assert digest(OLD/'prepared.npz')==old['prepared_sha256']
    code=['novelty/REFERENCE_ROBUSTNESS_DESIGN.md','novelty/reference_robustness_study.py',
          'novelty/reference_robustness_components.py','novelty/bias_reference_components.py',
          'novelty/bias_reference_study.py','baseline/accuracy_level_study.py',
          'baseline/tensorflow_audit.py']
    cfg=dict(date='2026-10-27',seeds=SEEDS,scenarios=SCENARIOS,methods=METHODS,modes=MODES,
             per_class=10,updates=600,learning_rate=.1,expected_models=360,
             prepared_sha256=digest(OLD/'prepared.npz'),
             source_sha256={str(s):digest(source(s)) for s in SEEDS},
             code_sha256={p:digest(ROOT/p) for p in code},
             exploratory=True,previously_inspected_test=True,independent_machine=False,
             selection='None. Every scenario/mode/method/seed retained.')
    write(run/'config.json',cfg)
    with np.load(OLD/'prepared.npz',allow_pickle=False) as prepared:
        # Explicitly access only adaptation/reference arrays during fitting.
        d={k:prepared[k] for k in prepared.files if k.startswith(('healthy_','adapt_'))}
    for seed in SEEDS:
        for scenario,nh,nf in SCENARIOS:
            x,y,ids,h,hids,hy=episode(d,seed,nh,nf)
            for mode in MODES:
                if mode=='clean_scaler_augmented' and nf==0: continue
                scaler_h=episode(d,seed,nh,0)[3] if mode=='clean_scaler_augmented' else h
                xx=x if mode=='calibration_only' else np.r_[x,h]
                yy=y if mode=='calibration_only' else np.r_[y,np.zeros(len(h),dtype=int)]
                trainids=ids if mode=='calibration_only' else np.r_[ids,hids]
                for kind in METHODS:
                    reset(seed+100); net=model(); net.load_weights(source(seed))
                    before=net.get_weights(); params=variables_for(net,'conv_bias')
                    c=transform(kind,x,scaler_h)
                    history,seen,state=fit_updates(net,params,calibrated(xx,c),yy,600,seed+200,.1)
                    assert len(history)==600 and np.isfinite(history).all()
                    for i in (0,2,4,5,6,7): np.testing.assert_array_equal(before[i],net.get_weights()[i])
                    directory=run/f'seed_{seed}'/scenario/mode/kind
                    directory.mkdir(parents=True); net.save_weights(directory/'model.weights.h5')
                    r=dict(seed=seed,scenario=scenario,mode=mode,method=kind,
                           reference_size=nh,contaminants=nf,reference_true_labels=hy.tolist(),
                           labeled_ids=ids.tolist(),reference_ids=hids.tolist(),train_ids=trainids.tolist(),
                           train_labels=yy.tolist(),transform=c,history=history,examples_seen=seen,state=state,
                           updated_parameters=48,updates=600,learning_rate=.1,
                           source_sha256=cfg['source_sha256'][str(seed)],
                           weights_sha256=digest(directory/'model.weights.h5'))
                    write(directory/'result.json',r)
            print('FIT',seed,scenario,('9models' if nf else '6models'),flush=True)
    assert len(list(run.glob('seed_*/*/*/*/result.json')))==360
    write(run/'training_complete.json',dict(models=360,all_models_fit_before_this_study_test_evaluation=True))
    evaluate(run)


def evaluate(run):
    assert_lock(run); assert read(run/'training_complete.json')['models']==360
    d=dict(np.load(OLD/'prepared.npz',allow_pickle=False)); rows=[]
    for path in sorted(run.glob('seed_*/*/*/*/result.json')):
        r=read(path); net=model();net.load_weights(path.parent/'model.weights.h5')
        r['tests']={}
        for panel in ('ball007','ball014'):
            scores=net(calibrated(d[panel+'_x'],r['transform']),training=False).numpy()
            result=metrics(scores.argmax(1),d[panel+'_y'])
            r['tests'][panel]=dict(scores=scores.tolist(),metrics=result)
            rows.append(dict(seed=r['seed'],scenario=r['scenario'],mode=r['mode'],method=r['method'],
                             dataset=panel,**result))
        write(path,r)
    write(run/'rows.json',rows)
    summary=[]
    for key in dict.fromkeys((r['scenario'],r['mode'],r['method'],r['dataset']) for r in rows):
        group=[r for r in rows if (r['scenario'],r['mode'],r['method'],r['dataset'])==key]
        rec=dict(zip(('scenario','mode','method','dataset'),key));rec['runs']=len(group)
        for metric in ('accuracy','f1_fault','recall_fault','false_alarm'):
            vals=[100*r[metric] for r in group]
            rec[metric+'_mean']=float(np.mean(vals));rec[metric+'_sd']=float(np.std(vals,ddof=1))
        summary.append(rec)
    write(run/'summary.json',summary)
    print('EVALUATED',len(rows),'panels',flush=True)


def verify(run):
    cfg=assert_lock(run); d=dict(np.load(OLD/'prepared.npz',allow_pickle=False))
    max_error=0.;count=0;clean_checks=0;fallback=0
    seen=set(); replay_rows=[]
    for path in sorted(run.glob('seed_*/*/*/*/result.json')):
        r=read(path); s=r['seed'];nh=r['reference_size'];nf=r['contaminants'];kind=r['method']
        x,y,ids,h,hids,hy=episode(d,s,nh,nf)
        assert r['labeled_ids']==ids.tolist() and r['reference_ids']==hids.tolist()
        assert r['reference_true_labels']==hy.tolist() and int(hy.sum())==nf
        lookup={v:row for key in ('healthy','adapt_fault') for v,row in zip(d[key+'_ids'],d[key+'_x'])}
        np.testing.assert_array_equal(h,np.array([lookup[v] for v in r['reference_ids']]))
        trainids=ids if r['mode']=='calibration_only' else np.r_[ids,hids]
        yy=y if r['mode']=='calibration_only' else np.r_[y,np.zeros(nh,dtype=int)]
        assert r['train_ids']==trainids.tolist() and r['train_labels']==yy.tolist()
        assert r['updates']==600 and r['learning_rate']==.1 and len(r['history'])==600
        assert r['updated_parameters']==48 and r['state']['adam_moment_bytes']==384
        assert r['examples_seen']==600*len(yy) and np.isfinite(r['history']).all()
        scaler_h=episode(d,s,nh,0)[3] if r['mode']=='clean_scaler_augmented' else h
        c=transform(kind,x,scaler_h)
        assert c==r['transform']
        # Independently check closed-form affine coefficients.
        if kind!='robust':
            scope=scaler_h if kind=='healthy' else np.r_[x,scaler_h]
            scale=scope.std(0);scale[scale==0]=1
            np.testing.assert_allclose(c['slope'],1/scale,rtol=1e-10)
            np.testing.assert_allclose(c['intercept'],-scope.mean(0)/scale,rtol=1e-10)
        else:
            np.testing.assert_array_equal(c['center'],np.median(scaler_h,0))
            fallback+=sum(v!=0 for v in c['fallback_level'])
        assert digest(source(s))==r['source_sha256']==cfg['source_sha256'][str(s)]
        assert digest(path.parent/'model.weights.h5')==r['weights_sha256']
        net=model();net.load_weights(source(s));initial=net.get_weights()
        net.load_weights(path.parent/'model.weights.h5');actual=net.get_weights()
        for i in (0,2,4,5,6,7):np.testing.assert_array_equal(initial[i],actual[i])
        sp=read(source(s).parent/'splits.json')
        source_records={i.split('/')[1] for i in sp['source_train_ids']}
        adapt_records={i.split('/')[1] for i in np.r_[ids,hids]}
        assert not source_records&adapt_records
        for panel,t in r['tests'].items():
            test_records={i.split('/')[1] for i in d[panel+'_ids']}
            assert not test_records&(source_records|adapt_records)
            score=net(calibrated(d[panel+'_x'],c),training=False).numpy()
            max_error=max(max_error,float(np.max(np.abs(score-np.asarray(t['scores'])))))
            np.testing.assert_allclose(score,t['scores'],rtol=0,atol=1e-6)
            met=metrics(score.argmax(1),d[panel+'_y']); assert met==t['metrics']
            replay_rows.append(dict(seed=s,scenario=r['scenario'],mode=r['mode'],method=kind,dataset=panel,**met))
        if r['scenario']=='h24_clean' and r['mode']=='augmented' and kind!='robust':
            oldpath=OLD/f'seed_{s}/n10/{kind}_bias'
            oldnet=model();oldnet.load_weights(oldpath/'model.weights.h5')
            for a,b in zip(actual,oldnet.get_weights()):np.testing.assert_allclose(a,b,atol=1e-7,rtol=0)
            clean_checks+=1
        key=(s,r['scenario'],r['mode'],kind);assert key not in seen;seen.add(key);count+=1
    assert count==360 and len(replay_rows)==720 and clean_checks==20
    assert replay_rows==read(run/'rows.json')
    for row in read(run/'summary.json'):
        group=[r for r in replay_rows if all(r[k]==row[k] for k in ('scenario','mode','method','dataset'))]
        assert len(group)==10
        for metric in ('accuracy','f1_fault','recall_fault','false_alarm'):
            vals=[100*r[metric] for r in group]
            assert float(np.mean(vals))==row[metric+'_mean']
            assert float(np.std(vals,ddof=1))==row[metric+'_sd']
    result=dict(passed=True,models=count,test_panels=len(replay_rows),maximum_prediction_error=max_error,
                clean_prior_models_reproduced=clean_checks,frozen_parameters_checked=True,
                scaler_fit_rechecked=True,reference_contaminants_exclude_labeled_and_test=True,
                true_contaminant_labels_hidden_from_training=True,summary_recalculated=True,
                robust_non_MAD_fallback_coordinates=fallback,independent_machine=False,
                previously_inspected_tests=True)
    write(run/'verification.json',result);print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['run','verify']);p.add_argument('--out',type=Path,default=OUT)
    args=p.parse_args();setup()
    if args.action=='run':run_study(args.out)
    else:verify(args.out)
