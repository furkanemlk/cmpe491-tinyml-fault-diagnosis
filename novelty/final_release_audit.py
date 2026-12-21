"""Reproduce the frozen candidate through its release API and audit controls."""
import json
import sys
import warnings
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'novelty'),str(ROOT/'baseline')]
from final_method import fit_bundle,export_bundle,load_bundle,predict_bundle,normalize
from reference_robustness_components import episode,robust_calibration
from bias_reference_study import tf,model,reset,variables_for,fit_updates
from structured_reference_study import read,write,digest,metrics
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning

OUT=ROOT/'runs/final_release_v1'
SEEDS=(711,722,733,744,755,766,777,788,799,810)
SETTINGS=(('h24_clean',0),('h24_fault2',2),('h24_fault6',6))
METHODS=('pretrained_bias','frozen_source','random_bias','logistic')


def main():
    assert not OUT.exists(),'Preserve existing runs'
    OUT.mkdir(parents=True)
    inputfile=ROOT/'runs/unused_ball_records_v1/prepared.npz'
    prior=ROOT/'runs/reference_robustness_v2'
    assert read(prior/'verification.json')['passed']
    assert digest(inputfile)==read(prior/'config.json')['prepared_sha256']
    paths=['novelty/final_method.py','novelty/final_release_audit.py','novelty/FINAL_RELEASE_PROTOCOL.md',
           'novelty/reference_robustness_components.py','novelty/bias_reference_study.py','novelty/masked_bias_engine.py']
    cfg=dict(date='2026-11-02',seeds=SEEDS,settings=SETTINGS,methods=METHODS,
             input_sha256=digest(inputfile),code_sha256={p:digest(ROOT/p) for p in paths},
             prior_summary_sha256=digest(prior/'summary.json'),previously_seen_test=True,
             selection='None; report all controls. Method frozen before audit.')
    write(OUT/'config.json',cfg)
    tf.config.threading.set_inter_op_parallelism_threads(1);tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.experimental.enable_op_determinism();tf.get_logger().setLevel('ERROR')
    with np.load(inputfile,allow_pickle=False) as z:
        d={k:z[k] for k in z.files if k.startswith(('healthy_','adapt_'))}
    count=0
    for seed in SEEDS:
        source=ROOT/f'runs/strong_baseline_novelty_v1/severity_de/seed_{seed}/source.weights.h5'
        for setting,nf in SETTINGS:
            x,y,ids,h,hids,_=episode(d,seed,24,nf)
            directory=OUT/f'seed_{seed}'/setting;directory.mkdir(parents=True)
            net,meta,history=fit_bundle(source,x,y,h,directory/'pretrained_bias.npz',seed)
            old=model();old.load_weights(prior/f'seed_{seed}/{setting}/calibration_only/robust/model.weights.h5')
            for a,b in zip(net.get_weights(),old.get_weights()):np.testing.assert_allclose(a,b,atol=1e-7,rtol=0)
            assert meta['calibration']==read(prior/f'seed_{seed}/{setting}/calibration_only/robust/result.json')['transform']
            cal=meta['calibration']
            frozen=model();frozen.load_weights(source)
            export_bundle(directory/'frozen_source.npz',frozen.get_weights(),cal,dict(seed=seed,control=True,updates=0))
            reset(seed+100);random=model();initial=random.get_weights()
            rh,_,_=fit_updates(random,variables_for(random,'conv_bias'),normalize(x,cal),y,600,seed+200,.1)
            for i in (0,2,4,5,6,7):np.testing.assert_array_equal(random.get_weights()[i],initial[i])
            export_bundle(directory/'random_bias.npz',random.get_weights(),cal,dict(seed=seed,control=True,updates=600))
            with warnings.catch_warnings():
                warnings.simplefilter('error',ConvergenceWarning)
                lr=LogisticRegression(C=1.,class_weight='balanced',solver='lbfgs',max_iter=2000).fit(normalize(x,cal),y)
            assert lr.classes_.tolist()==[0,1]
            np.savez_compressed(directory/'logistic.npz',coef=lr.coef_,intercept=lr.intercept_)
            write(directory/'fit.json',dict(seed=seed,setting=setting,labeled_ids=ids.tolist(),reference_ids=hids.tolist(),
                calibration=cal,source_sha256=digest(source),prior_weights_match=True,
                labeled_count=len(x),reference_count=len(h),final_history=history,random_history=rh,
                file_sha256={n:digest(directory/(n+'.npz')) for n in METHODS}))
            count+=1
        print('FIT',seed,'3episodes,all4methods',flush=True)
    write(OUT/'training_complete.json',dict(episodes=count,models=count*4))
    with np.load(inputfile,allow_pickle=False) as z:tests={k:z[k] for k in z.files if k.startswith('ball')}
    rows=[];tferr=0.;batcherr=0.;disagreements=0
    from scipy.special import expit
    for path in sorted(OUT.glob('seed_*/*/fit.json')):
        r=read(path);cal=r['calibration'];directory=path.parent
        for panel in ('ball007','ball014'):
            x=tests[panel+'_x'];y=tests[panel+'_y']
            assert not set(tests[panel+'_ids']) & set(r['labeled_ids']+r['reference_ids'])
            for method in METHODS:
                assert digest(directory/(method+'.npz'))==r['file_sha256'][method]
                if method=='logistic':
                    with np.load(directory/'logistic.npz',allow_pickle=False) as l:
                        p=expit(normalize(x,cal)@l['coef'].T+l['intercept']).reshape(-1)
                    scores=np.c_[1-p,p]
                else:
                    weights,meta=load_bundle(directory/(method+'.npz'))
                    scores=predict_bundle(directory/(method+'.npz'),x)
                    n=model();n.set_weights(weights)
                    expected=n(normalize(x,cal),training=False).numpy()
                    tferr=max(tferr,float(np.abs(scores-expected).max()))
                    np.testing.assert_allclose(scores,expected,atol=2e-5,rtol=1e-5)
                    disagreements+=int(np.count_nonzero(scores.argmax(1)!=expected.argmax(1)))
                    if method=='pretrained_bias':
                        single=predict_bundle(directory/(method+'.npz'),x,1)
                        batcherr=max(batcherr,float(np.abs(single-scores).max()))
                        np.testing.assert_allclose(single,scores,atol=2e-5,rtol=1e-5)
                        assert np.array_equal(single.argmax(1),scores.argmax(1))
                        prior_result=read(prior/f"seed_{r['seed']}/{r['setting']}/calibration_only/robust/result.json")
                        np.testing.assert_array_equal(scores.argmax(1),np.asarray(prior_result['tests'][panel]['scores']).argmax(1))
                met=metrics(scores.argmax(1),y)
                write(directory/f'{method}_{panel}_predictions.json',dict(scores=scores.tolist(),labels=y.tolist(),ids=tests[panel+'_ids'].tolist(),metrics=met))
                rows.append(dict(seed=r['seed'],setting=r['setting'],dataset=panel,method=method,**met))
    assert len(rows)==240 and disagreements==0
    write(OUT/'rows.json',rows)
    summary=[]
    for setting,_ in SETTINGS:
        for panel in ('ball007','ball014'):
            for method in METHODS:
                g=[r for r in rows if (r['setting'],r['dataset'],r['method'])==(setting,panel,method)]
                s=dict(setting=setting,dataset=panel,method=method,runs=len(g))
                for key in ('accuracy','recall_fault','false_alarm','f1_fault'):
                    vals=[100*r[key] for r in g];s[key+'_mean']=float(np.mean(vals));s[key+'_sd']=float(np.std(vals,ddof=1))
                summary.append(s)
    write(OUT/'summary.json',summary)
    for p,h in cfg['code_sha256'].items():assert digest(ROOT/p)==h
    write(OUT/'verification.json',dict(passed=True,refit_final_models=30,prior_weights_and_transforms_match=True,
        controls=90,test_panels=240,maximum_numpy_tensorflow_probability_error=tferr,
        maximum_batch_probability_error=batcherr,numpy_tensorflow_label_disagreements=disagreements,
        reference_excluded_from_training=True,independent_dataset=False,physical_device=False))
    print('COMPLETE',json.dumps(read(OUT/'verification.json')),flush=True)


if __name__=='__main__':main()
