"""Locked follow-up: change only LR, never retune or overwrite final release."""
import json
import sys
import hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'novelty'),str(ROOT/'baseline'),str(ROOT/'src')]
from bias_reference_study import tf,model,reset,variables_for,fit_updates
from reference_robustness_components import episode,robust_calibration
from final_method import normalize,export_bundle,predict_bundle
from structured_reference_study import metrics

OUT=ROOT/'runs/lr_sensitivity_v1'
OLD=ROOT/'runs/final_release_v1'
SEEDS=list(range(711,811,11))
SETTINGS=[('h24_clean',0),('h24_fault2',2),('h24_fault6',6)]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda p:json.loads(Path(p).read_text())
def write(p,obj):Path(p).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')

def main():
    if OUT.exists():raise FileExistsError('Keep all old results; use new run version')
    tf.config.threading.set_inter_op_parallelism_threads(1);tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.experimental.enable_op_determinism();tf.get_logger().setLevel('ERROR')
    old=read(OLD/'config.json')
    for p,h in old['code_sha256'].items():assert sha(ROOT/p)==h
    prepared=ROOT/'runs/unused_ball_records_v1/prepared.npz'
    assert sha(prepared)==old['input_sha256']
    source=lambda s:ROOT/f'runs/strong_baseline_novelty_v1/severity_de/seed_{s}/source.weights.h5'
    OUT.mkdir()
    code=['novelty/learning_rate_sensitivity.py','novelty/LR_SENSITIVITY_PROTOCOL.md']+list(old['code_sha256'])
    write(OUT/'config.json',dict(date='2026-11-03',lr=.001,updates=600,seeds=SEEDS,settings=SETTINGS,
        input_sha256=sha(prepared),source_sha256={str(s):sha(source(s)) for s in SEEDS},
        code_sha256={p:sha(ROOT/p) for p in code},previously_seen_test=True,
        selection='None; fixed method remains LR 0.1. Not an author protocol reproduction.'))
    with np.load(prepared,allow_pickle=False) as d:adapt={k:d[k] for k in d.files if k.startswith(('healthy_','adapt_'))}
    for s in SEEDS:
        for name,nf in SETTINGS:
            x,y,ids,h,hids,hy=episode(adapt,s,24,nf)
            reset(s+100);net=model();net.load_weights(source(s));before=net.get_weights()
            c=robust_calibration(x,h)
            previous=read(OLD/f'seed_{s}/{name}/fit.json')
            assert c==previous['calibration']
            history,seen,state=fit_updates(net,variables_for(net,'conv_bias'),normalize(x,c),y,600,s+200,.001)
            weights=net.get_weights()
            for i in (0,2,4,5,6,7):np.testing.assert_array_equal(weights[i],before[i])
            folder=OUT/f'seed_{s}'/name;folder.mkdir(parents=True)
            meta=dict(seed=s,setting=name,learning_rate=.001,updates=600,updated_parameters=48,
                labeled_ids=ids.tolist(),reference_ids=hids.tolist(),true_training_labels=y.tolist(),
                labeled_count=len(x),reference_count=len(h),frozen_kernels_and_dense_checked=True,
                source_sha256=sha(source(s)),history=history,examples_seen=seen,state=state)
            export_bundle(folder/'model.npz',weights,c,meta)
            write(folder/'fit.json',dict(**meta,calibration=c,model_sha256=sha(folder/'model.npz')))
            print('FIT',s,name,flush=True)
    write(OUT/'training_complete.json',dict(models=30,all_fit_before_scoring=True))
    data=dict(np.load(prepared,allow_pickle=False));rows=[];maxerr=0.;disagreements=0
    for folder in sorted(OUT.glob('seed_*/*')):
        f=read(folder/'fit.json')
        from final_method import load_bundle
        weights,_=load_bundle(folder/'model.npz');net=model();net.set_weights(weights)
        for panel in ('ball007','ball014'):
            scores=predict_bundle(folder/'model.npz',data[panel+'_x'])
            tfscore=net(normalize(data[panel+'_x'],f['calibration']),training=False).numpy()
            maxerr=max(maxerr,float(np.abs(scores-tfscore).max()))
            disagreements+=int(np.sum(scores.argmax(1)!=tfscore.argmax(1)))
            np.testing.assert_allclose(scores,tfscore,atol=1e-5,rtol=0)
            assert not set(data[panel+'_ids'])&set(f['labeled_ids']+f['reference_ids'])
            met=metrics(scores.argmax(1),data[panel+'_y'])
            write(folder/(panel+'.json'),dict(ids=data[panel+'_ids'].tolist(),labels=data[panel+'_y'].tolist(),scores=scores.tolist(),metrics=met))
            rows.append(dict(seed=f['seed'],setting=f['setting'],dataset=panel,**met))
    summary=[]
    for name,_ in SETTINGS:
        for panel in ('ball007','ball014'):
            g=[r for r in rows if r['setting']==name and r['dataset']==panel]
            out=dict(setting=name,dataset=panel,learning_rate=.001,runs=len(g))
            for key in ('accuracy','recall_fault','false_alarm','f1_fault'):
                vals=[100*r[key] for r in g];out[key+'_mean']=float(np.mean(vals));out[key+'_sd']=float(np.std(vals,ddof=1))
            summary.append(out)
    assert len(rows)==60 and disagreements==0
    write(OUT/'rows.json',rows);write(OUT/'summary.json',summary)
    write(OUT/'verification.json',dict(passed=True,models=30,panels=60,max_numpy_tensorflow_error=maxerr,
        label_disagreements=disagreements,frozen_parameters_checked=True,reference_excluded_from_training=True,
        original_paper_reproduction=False,independent_validation=False))
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':main()
