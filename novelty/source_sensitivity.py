"""Does the healthy-reference improvement survive a stronger source model?

Uses the explicitly non-paper overlapping-source diagnostic. Same IMS held-out
data and source checkpoint for every method within a seed. All methods reported.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'baseline'))
from fair_reference import (np,tf,StandardScaler,model,fit,variables_for,fit_updates,WeightedRidge,
                            SEEDS,BUDGETS,METHODS,pick_budget,scaler_record,apply_transform,digest,write,scores,summarise)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'runs/source_sensitivity_v1')
    args=p.parse_args()
    if args.out.exists():
        p.error('Fresh output required')
    args.out.mkdir(parents=True)
    baseline=ROOT/'runs/overlap_diagnostic_v2'
    data_path=ROOT/'data/processed/cwru_ims_paper_v2.npz'
    conditions=(('conv_wb_labeled','labeled','cnn',False),)+METHODS
    write(args.out/'config.json',dict(seeds=SEEDS,budgets=BUDGETS,methods=conditions,
          source_reference=str(baseline),source_hypothesis='1600 distinct overlapping windows/class,100epochs; contradicts paper no-overlap',
          source_data_sha256=digest(baseline/'source.npz'),target_data_sha256=digest(data_path),
          code_sha256={str(f.relative_to(ROOT)):digest(f) for f in [Path(__file__),ROOT/'novelty/fair_reference.py',ROOT/'novelty/fair_reference_components.py',ROOT/'baseline/tensorflow_audit.py']},
          selection='None; all variants reported',prior_benchmark_exposure=True,exact_author_replication=False,
          control='Fixed same source per seed, same target IDs;class-weighted augmented training;100/300 matched CNN updates'))
    data=dict(np.load(data_path,allow_pickle=False))
    tx,ty=data['target_x'],data['target_y']
    lookup={v:i for i,v in enumerate(data['target_ids'])}
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.experimental.enable_op_determinism()
    tf.get_logger().setLevel('ERROR')
    rows=[]
    matched=0
    for seed in SEEDS:
        tf.keras.backend.clear_session()
        ref=baseline/f'seed_{seed}'
        split=json.loads((ref/'splits.json').read_text())
        groups={k:np.array([lookup[v] for v in split['target_'+k+'_ids']]) for k in ('train','val','test')}
        original=json.loads((ROOT/f'runs/novelty_paired_v2/ims/seed_{seed}/splits.json').read_text())
        calibration=np.array([lookup[v] for v in original['calibration_ids']])
        assert not set(calibration)&set(np.concatenate(list(groups.values())))
        assert np.all(ty[calibration]==0)
        source=model()
        source.load_weights(ref/'source.weights.h5')
        weights=[w.copy() for w in source.get_weights()]
        for budget in BUDGETS:
            pick=pick_budget(groups['train'],ty,budget,seed)
            for name,kind,classifier,augmented in conditions:
                tf.keras.utils.set_random_seed(seed+100)
                started=time.perf_counter()
                fit_ids=pick if kind=='labeled' else np.concatenate((pick,calibration)) if kind=='pooled' else calibration
                scaler=scaler_record(StandardScaler().fit(tx[fit_ids]))
                training=np.concatenate((pick,calibration)) if augmented else pick
                transform=lambda x:apply_transform(x,scaler,signed_log=kind=='srk-log').astype('float32')
                x,y=transform(tx[training]),ty[training]
                net=None if classifier=='raw' else model()
                if net is not None:
                    net.set_weights(weights)
                head=None
                updates=100*math.ceil(2*budget/128) if classifier=='cnn' else 0
                if classifier=='cnn':
                    variables=variables_for(net,'conv_wb')
                    history=fit_updates(net,variables,x,y,updates,seed+200) if augmented else fit(net,variables,x,y,100,seed+200)
                    seconds=time.perf_counter()-started
                    predict=lambda indices:net(transform(tx[indices]),training=False).numpy()
                    learned=1680
                else:
                    encoder=None if net is None else tf.keras.Model(net.inputs[0],net.get_layer('fc1').output)
                    embed=lambda z:z.astype('float64') if encoder is None else encoder(z,training=False).numpy().astype('float64')
                    head=WeightedRidge().fit(embed(x),y)
                    seconds=time.perf_counter()-started
                    predict=lambda indices:head.scores(embed(transform(tx[indices])))
                    learned=int(head.weights.size)
                    history=[]
                prob,vp=predict(groups['test']),predict(groups['val'])
                folder=args.out/f'seed_{seed}'/f'n{budget}'/name
                folder.mkdir(parents=True)
                if net is not None:
                    net.save_weights(folder/'model.weights.h5')
                    loaded=model()
                    loaded.load_weights(folder/'model.weights.h5')
                    if classifier=='cnn':
                        np.testing.assert_allclose(loaded(transform(tx[groups['test']]),training=False).numpy(),prob,rtol=0,atol=1e-6)
                        allowed={id(v) for v in variables}
                        for v,w in zip(net.weights,weights):
                            if id(v) not in allowed:
                                np.testing.assert_array_equal(v.numpy(),w)
                    else:
                        for a,b in zip(loaded.get_weights(),weights):
                            np.testing.assert_array_equal(a,b)
                if head is not None:
                    np.savez(folder/'head.npz',weights=head.weights,lam=head.lam)
                    np.testing.assert_array_equal(WeightedRidge().fit(embed(x),y).weights,head.weights)
                if name=='conv_wb_labeled':
                    old=json.loads((ref/f'n{budget}_conv_wb_target.json').read_text())
                    np.testing.assert_allclose(prob,old['test_probabilities'],rtol=0,atol=1e-6)
                    matched+=1
                row=dict(dataset='ims',seed=seed,per_class=budget,method=name,scale_kind=kind,classifier=classifier,
                         augmented=augmented,source_sha256=digest(ref/'source.weights.h5'),
                         scaler=scaler,train_ids=data['target_ids'][training].tolist(),labeled_ids=data['target_ids'][pick].tolist(),
                         scaler_fit_ids=data['target_ids'][fit_ids].tolist(),calibration_count=0 if kind=='labeled' else len(calibration),
                         train_counts=np.bincount(y,minlength=2).tolist(),optimizer_updates=updates,history=history,
                         ridge_lambda=None if head is None else head.lam,ridge_selection=[] if head is None else head.selection,
                         adaptation_setup_seconds=seconds,trainable_parameters=learned,persistent_head_bytes=0 if head is None else head.weights.nbytes,
                         test=scores(prob.argmax(1),ty[groups['test']]),validation=scores(vp.argmax(1),ty[groups['val']]),
                         test_labels=ty[groups['test']].tolist(),test_scores=prob.tolist(),validation_scores=vp.tolist())
                write(folder/'result.json',row)
                rows.append(row)
            print(f'Stronger source seed{seed} n{budget}: '+', '.join(f"{r['method']}={100*r['test']['accuracy']:.2f}" for r in rows[-len(conditions):]),flush=True)
            write(args.out/'rows.json',rows)
    write(args.out/'summary.json',summarise(rows))
    write(args.out/'verification.json',dict(verified_results=len(rows),exact_overlapping_baseline_matches=matched,
          checks=['Same stronger source checkpoint','Same disjoint target IDs','Calibration outside target pool',
                  'Fixed100/300updates','Class balanced augmented loss','Saved model probabilities','Frozen weights','Independent Ridge refit'],
          exact_author_replication=False))


if __name__=='__main__':
    main()
