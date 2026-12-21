"""Preserve pretrained CNN transfer; test healthy calibration + Conv-bias-only.

All eight fixed scalar/LR combinations plus a frozen aligned CNN are reported.
No model/seed is selected by test scores. Old experiments remain unchanged.
"""
import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'baseline'))
import numpy as np
from accuracy_level_study import tf, model, reset, variables_for, digest, write
from structured_reference_study import read, episode, metrics
from bias_reference_components import fit_calibration, calibrated
from fair_reference_components import balanced_weights

KINDS=('target','pooled','healthy','aligned')
RATES=(.001,.1)
METHODS=tuple(f'{kind}_bias_lr{lr:g}' for kind in KINDS for lr in RATES)+('aligned_frozen',)


def source_healthy(data, case, split):
    if case=='ims_strong':
        source=dict(np.load(ROOT/'runs/accuracy_level_v1/source.npz',allow_pickle=False))
        lookup={v:i for i,v in enumerate(source['ids'])}
        ids=split['source_ids']['train']
        ix=np.asarray([lookup[v] for v in ids])
        x,y=source['x'][ix],source['y'][ix]
        selected=np.asarray(ids)[y==0].tolist()
    else:
        lookup={v:i for i,v in enumerate(data['source_ids'])}
        ix=np.asarray([lookup[v] for v in split['source_train_ids']])
        x,y=data['source_x'][ix],data['source_y'][ix]
        selected=data['source_ids'][ix][y==0].tolist()
    scaler=split['source_scaler']
    z=(x[y==0]-np.asarray(scaler['mean']))/np.asarray(scaler['scale'])
    return z,selected


def fit_updates(net, variables, x, y, updates, seed, learning_rate):
    loss_fn=tf.keras.losses.BinaryCrossentropy(reduction='none')
    optimizer=tf.keras.optimizers.Adam(learning_rate,epsilon=1e-7)
    optimizer.build(variables)
    watched=[v.value for v in variables]
    @tf.function(input_signature=[tf.TensorSpec([None,10],tf.float32),tf.TensorSpec([None,2],tf.float32),tf.TensorSpec([None],tf.float32)])
    def step(xb,yb,wb):
        # Frozen weights participate in propagation but are never watched/updated.
        with tf.GradientTape(watch_accessed_variables=False) as tape:
            tape.watch(watched)
            loss=tf.reduce_mean(loss_fn(yb,net(xb,training=True))*wb)
        gradient=tape.gradient(loss,watched)
        optimizer.apply_gradients(zip(gradient,variables))
        return loss
    onehot=np.eye(2,dtype='float32')[y]
    weights=balanced_weights(y).astype('float32')
    rng=np.random.default_rng(seed)
    history=[];seen=0
    while len(history)<updates:
        order=rng.permutation(len(x))
        for start in range(0,len(order),128):
            pick=order[start:start+128]
            loss=float(step(x[pick],onehot[pick],weights[pick]))
            if not np.isfinite(loss):
                raise FloatingPointError('Nonfinite loss')
            history.append(loss);seen+=len(pick)
            if len(history)==updates: break
    # Exact tensor payloads, not activation or peak RAM.
    state=dict(trainable_float32_bytes=sum(int(np.prod(v.shape))*4 for v in variables),
               adam_moment_bytes=sum(int(np.prod(v.shape))*4*2 for v in variables),
               optimizer_total_tensor_bytes=sum(int(np.prod(v.shape))*np.dtype(v.dtype).itemsize for v in optimizer.variables),
               model_float32_bytes=sum(int(np.prod(v.shape))*4 for v in net.weights))
    return history,seen,state


def summarize(rows):
    summary=[]
    for case,budget,name in dict.fromkeys((r['dataset'],r['per_class'],r['method']) for r in rows):
        group=[r for r in rows if (r['dataset'],r['per_class'],r['method'])==(case,budget,name)]
        r=dict(dataset=case,per_class=budget,method=name,runs=len(group))
        for metric in ('accuracy','f1_fault','recall_fault','false_alarm'):
            v=[100*g['test'][metric] for g in group]
            r[metric+'_mean']=float(np.mean(v));r[metric+'_sd']=float(np.std(v,ddof=1)) if len(v)>1 else 0.
        r['fit_seconds_mean']=float(np.mean([g['fit_seconds'] for g in group]))
        summary.append(r)
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--parent',type=Path,default=ROOT/'runs/strong_baseline_novelty_v1')
    p.add_argument('--out',type=Path,default=ROOT/'runs/bias_reference_v1')
    p.add_argument('--cases',default='ims_strong,cwru_load,severity_de,severity_fe')
    p.add_argument('--budgets',default='10,150')
    p.add_argument('--seeds',default='711,722,733,744,755,766,777,788,799,810')
    args=p.parse_args();old=read(args.parent/'config.json')
    cases=args.cases.split(',');budgets=list(map(int,args.budgets.split(',')));seeds=list(map(int,args.seeds.split(',')))
    assert set(cases)<=set(old['cases']) and set(budgets)<=set(old['budgets']) and set(seeds)<=set(old['seeds'])
    if args.out.exists():p.error('Fresh directory required')
    args.out.mkdir(parents=True)
    cfg=dict(date='2026-10-22',cases=cases,budgets=budgets,seeds=seeds,methods=METHODS,
        parent=str(args.parent),parent_config_sha256=digest(args.parent/'config.json'),
        data={c:old['data'][c] for c in cases},
        code_sha256={str(f.relative_to(ROOT)):digest(f) for f in [Path(__file__),ROOT/'novelty/bias_reference_components.py']},
        primary_candidate='aligned_bias_lr0.001',secondary_lr_candidate='aligned_bias_lr0.1',
        updated='Only conv1.bias(32) and conv2.bias(16); all kernels and Dense parameters frozen',
        calibration='Aligned: target healthy moments -> source-TRAIN-healthy moments in original CNN input coordinates',
        extra_reference='Same disjoint known-healthy H for pooled/healthy/aligned; balanced labeled+H training. Target control sees labeled only.',
        schedule='600*ceil(2*per_class/128) optimizer updates; same as locked W+B baseline. Fixed LR.001/.1 variants all retained; no search/selection.',
        source_note='Exact prior source checkpoints and TRAIN source/scaler IDs; no source retraining.',
        memory_note='Exact optimizer tensor payload recorded; not activation/peak RAM. Calibration folds to20float32 coefficients(80bytes).',
        selection='None; report all variants. Historical exploratory benchmark.',
        exact_author_replication=False)
    write(args.out/'config.json',cfg)
    tf.config.threading.set_inter_op_parallelism_threads(1);tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.experimental.enable_op_determinism();tf.get_logger().setLevel('ERROR')
    rows=[]
    for case in cases:
        data=dict(np.load(cfg['data'][case]['path'],allow_pickle=False));tx,ty=data['target_x'],data['target_y']
        assert digest(cfg['data'][case]['path'])==cfg['data'][case]['sha256']
        for seed in seeds:
            parent=args.parent/case/f'seed_{seed}'
            folder=args.out/case/f'seed_{seed}';folder.mkdir(parents=True)
            shutil.copyfile(parent/'source.weights.h5',folder/'source.weights.h5')
            for budget in budgets:
                split,groups,cal,pick=episode(args.parent,case,seed,budget,data)
                source_z,source_ids=source_healthy(data,case,split)
                for name in METHODS:
                    kind='aligned' if name=='aligned_frozen' else name.split('_bias_')[0]
                    lr=None if name=='aligned_frozen' else float(name.split('_lr')[1])
                    reset(seed+100)
                    net=model();net.load_weights(folder/'source.weights.h5');initial=net.get_weights()
                    params=[] if lr is None else variables_for(net,'conv_bias')
                    count=sum(int(np.prod(v.shape)) for v in params)
                    assert count==(0 if lr is None else 48)
                    transform=fit_calibration(kind,tx[pick],tx[cal],source_z)
                    training=pick if kind=='target' else np.concatenate((pick,cal))
                    steps=0 if lr is None else 600*math.ceil(2*budget/128)
                    start=time.perf_counter()
                    if steps:
                        history,seen,state=fit_updates(net,params,calibrated(tx[training],transform),ty[training],steps,seed+200,lr)
                    else:
                        history,seen,state=[],0,dict(trainable_float32_bytes=0,adam_moment_bytes=0,optimizer_total_tensor_bytes=0,model_float32_bytes=9992)
                    seconds=time.perf_counter()-start
                    directory=folder/f'n{budget}'/name;directory.mkdir(parents=True)
                    net.save_weights(directory/'model.weights.h5')
                    allowed={id(v) for v in params}
                    for v,w in zip(net.weights,initial):
                        if id(v) not in allowed:np.testing.assert_array_equal(v.numpy(),w)
                    test=net(calibrated(tx[groups['test']],transform),training=False).numpy()
                    val=net(calibrated(tx[groups['val']],transform),training=False).numpy()
                    loaded=model();loaded.load_weights(directory/'model.weights.h5')
                    np.testing.assert_allclose(loaded(calibrated(tx[groups['test']],transform),training=False).numpy(),test,rtol=0,atol=1e-6)
                    result=dict(dataset=case,seed=seed,per_class=budget,method=name,calibration_kind=kind,
                        learning_rate=lr,optimizer_updates=steps,examples_seen=seen,updated_parameters=count,
                        source_sha256=digest(folder/'source.weights.h5'),source_healthy_ids=source_ids,
                        labeled_ids=data['target_ids'][pick].tolist(),calibration_ids=data['target_ids'][cal].tolist() if kind!='target' else [],
                        train_ids=data['target_ids'][training].tolist(),test_ids=split['target_test_ids'],validation_ids=split['target_val_ids'],
                        calibration_count=len(cal) if kind!='target' else 0,transform=transform,fit_seconds=seconds,state=state,history=history,
                        test=metrics(test.argmax(1),ty[groups['test']]),validation=metrics(val.argmax(1),ty[groups['val']]),
                        test_scores=test.tolist(),validation_scores=val.tolist())
                    write(directory/'result.json',result)
                    rows.append({k:v for k,v in result.items() if k not in ('source_healthy_ids','labeled_ids','calibration_ids','train_ids','test_ids','validation_ids','transform','history','test_scores','validation_scores')})
                print('FIT',case,seed,'n'+str(budget),'all9methods',flush=True)
            write(args.out/'rows.json',rows)
    expected=len(cases)*len(seeds)*len(budgets)*len(METHODS)
    assert len(rows)==expected
    write(args.out/'summary.json',summarize(rows))
    write(args.out/'inline_verification.json',dict(results=expected,saved_predictions_reloaded=True,
        all_frozen_parameters_bitwise_unchanged=True,original_source_checkpoints_retained=True,
        strict_bias_updated_parameters=48,calibration_inference_bytes=80,all_variants_retained=True))
    print('COMPLETE',expected,flush=True)


if __name__=='__main__':main()
