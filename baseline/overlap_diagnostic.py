"""Explicitly NON-paper diagnostic:1600 distinct overlapping source windows/class.

This contradicts the paper's no-overlap statement. It tests a sampling/count
explanation; it does not recover the authors' protocol. Train/val/test raw blocks
remain separate, and the IMS target test is the same independently held-out data.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'novelty'))
from sampling_audit import (tf,np,model,fit,variables_for,SEEDS,STRATEGIES,StandardScaler,
                            scaler_record,apply_transform,scores,digest,write,loadmat,extract_features)
from study_components import pick_budget,ims_calibration


def make_data(raw):
    manifest=json.loads((raw/'manifest.json').read_text())
    recordings=[]
    for e in manifest:
        if e['label']==0 and not e['original_label'].endswith('_0'):
            continue
        p=raw/e['file']
        assert digest(p)==e['sha256']
        key='X'+p.stem.zfill(3)+'_DE_time'
        signal=loadmat(p)[key].ravel()
        recordings.append((e['label'],p.name,key,signal))
    rows=[]
    for phase,count in (('train',800),('val',320),('test',480)):
        for label in (0,1):
            candidates=[]
            for y,name,key,signal in recordings:
                if y!=label:
                    continue
                n=len(signal)
                a,b=(0,int(n*.5)-2000) if phase=='train' else (int(n*.5)+2000,int(n*.7)-2000) if phase=='val' else (int(n*.7)+2000,n)
                available=b-a-20000+1
                assert available>0
                candidates.append((name,key,signal,a,available))
            cumulative=np.cumsum([r[-1] for r in candidates])
            assert cumulative[-1]>=count
            # Unique, evenly spaced raw starts; no replacement or repeated windows.
            selected=np.linspace(0,cumulative[-1]-1,count,dtype=np.int64)
            for index,candidate in enumerate(candidates):
                name,key,signal,start,n=candidate
                lower=0 if index==0 else cumulative[index-1]
                starts=selected[(selected>=lower)&(selected<cumulative[index])]-lower+start
                for at in range(0,len(starts),64):
                    chosen=starts[at:at+64]
                    x=extract_features(np.stack([signal[s:s+20000] for s in chosen]))
                    rows.extend((f,label,f'CWRU/{name}/{key}/{s}:{s+20000}',phase) for f,s in zip(x,chosen))
    data={k:np.asarray([r[i] for r in rows]) for i,k in enumerate(('x','y','ids','phase'))}
    assert len(set(data['ids']))==3200
    # Prove no shared RAW sample across the three source splits.
    intervals={}
    for identity,phase in zip(data['ids'],data['phase']):
        _,record,key,interval=identity.split('/')
        a,b=map(int,interval.split(':'))
        intervals.setdefault(record,{}).setdefault(phase,[]).append((a,b))
    for groups in intervals.values():
        for earlier,later in (('train','val'),('val','test'),('train','test')):
            if earlier in groups and later in groups:
                assert max(b for a,b in groups[earlier])+4000<=min(a for a,b in groups[later])
    return data


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'runs/overlap_diagnostic_v1')
    args=p.parse_args()
    if args.out.exists():
        p.error('Fresh output required')
    args.out.mkdir(parents=True)
    write(args.out/'config.json',dict(seeds=SEEDS,source_windows_per_class=1600,source_train_per_class=800,
          source_epochs=100,source_optimizer_updates=1300,window=20000,
          source_split='50/20/30 in raw time per file;4000point gaps; overlap ONLY WITHIN each split',
          hypothesis='Unreported overlap could explain count; NOT supported by paper and contradicts stated no-overlap',
          duplication='No repeated raw interval, no sampling with replacement. High raw overlap does not create independent data.',
          selection='Fixed diagnostic; all seeds and methods reported, no paper/test accuracy selection',
          target_reference='runs/novelty_paired_v2 IMS exact300/60/180 split; actual10/class and150/class budgets',
          author_manifest_recovered=False,prior_benchmark_exposure=True,
          code_sha256={str(f.relative_to(ROOT)):digest(f) for f in [Path(__file__),ROOT/'baseline/sampling_audit.py',ROOT/'baseline/tensorflow_audit.py']},
          raw_manifest_sha256=digest(ROOT/'data/raw/cwru/manifest.json')))
    data=make_data(ROOT/'data/raw/cwru')
    np.savez_compressed(args.out/'source.npz',**data)
    target=dict(np.load(ROOT/'data/processed/cwru_ims_paper_v2.npz',allow_pickle=False))
    tx,ty=target['target_x'],target['target_y']
    lookup={v:i for i,v in enumerate(target['target_ids'])}
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.experimental.enable_op_determinism()
    tf.get_logger().setLevel('ERROR')
    rows=[]
    for seed in SEEDS:
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(seed)
        st=np.flatnonzero(data['phase']=='train')
        scs=scaler_record(StandardScaler().fit(data['x'][st]))
        source=model()
        history=fit(source,source.trainable_variables,apply_transform(data['x'][st],scs).astype('float32'),data['y'][st],100,seed)
        initial=[w.copy() for w in source.get_weights()]
        directory=args.out/f'seed_{seed}'
        directory.mkdir()
        source.save_weights(directory/'source.weights.h5')
        split=json.loads((ROOT/f'runs/novelty_paired_v2/ims/seed_{seed}/splits.json').read_text())
        groups={g:np.array([lookup[v] for v in split['target_'+g+'_ids']]) for g in ('train','val','test')}
        calibration=ims_calibration(target,split)
        split.update(source_scaler=scs,source_history=history)
        write(directory/'splits.json',split)
        conditions=[(150,s,'target') for s in STRATEGIES]+[(10,'conv_wb','target'),(10,'conv_wb','srk'),(150,'conv_wb','srk')]
        for budget,strategy,scale_kind in conditions:
            tf.keras.utils.set_random_seed(seed+100)
            net=model()
            net.set_weights(initial)
            pick=pick_budget(groups['train'],ty,budget,seed)
            scaler=scs if strategy=='none' else scaler_record(StandardScaler().fit(tx[calibration if scale_kind=='srk' else pick]))
            transform=lambda x:apply_transform(x,scaler).astype('float32')
            parameters=variables_for(net,strategy)
            epochs=0 if strategy=='none' else 300 if strategy.endswith('bias') else 100
            hist=fit(net,parameters,transform(tx[pick]),ty[pick],epochs,seed+200) if epochs else []
            prob=net(transform(tx[groups['test']]),training=False).numpy()
            vp=net(transform(tx[groups['val']]),training=False).numpy()
            name=f'n{budget}_{strategy}_{scale_kind}'
            net.save_weights(directory/f'{name}.weights.h5')
            row=dict(seed=seed,per_class=budget,strategy=strategy,scale_kind=scale_kind,
                     test=scores(prob.argmax(1),ty[groups['test']]),validation=scores(vp.argmax(1),ty[groups['val']]),
                     scaler=scaler,train_ids=target['target_ids'][pick].tolist(),calibration_ids=target['target_ids'][calibration].tolist(),
                     test_probabilities=prob.tolist(),test_labels=ty[groups['test']].tolist(),history=hist)
            write(directory/f'{name}.json',row)
            loaded=model()
            loaded.load_weights(directory/f'{name}.weights.h5')
            np.testing.assert_allclose(loaded(transform(tx[groups['test']]),training=False).numpy(),prob,rtol=0,atol=1e-6)
            allowed={id(v) for v in parameters}
            for v,w in zip(net.weights,initial):
                if id(v) not in allowed:
                    np.testing.assert_array_equal(v.numpy(),w)
            rows.append(row)
        write(args.out/'rows.json',rows)
        print(f'Overlapping-source diagnostic seed{seed}: '+', '.join(f"n{r['per_class']}/{r['strategy']}/{r['scale_kind']}={100*r['test']['accuracy']:.2f}" for r in rows[-8:]),flush=True)
    summary=[]
    for budget,strategy,kind in dict.fromkeys((r['per_class'],r['strategy'],r['scale_kind']) for r in rows):
        g=[r for r in rows if (r['per_class'],r['strategy'],r['scale_kind'])==(budget,strategy,kind)]
        a=np.array([r['test']['accuracy']*100 for r in g])
        summary.append(dict(per_class=budget,strategy=strategy,scale_kind=kind,runs=len(g),accuracy_mean=float(a.mean()),accuracy_sd=float(a.std(ddof=1)),
                            validation_mean=float(np.mean([r['validation']['accuracy']*100 for r in g]))))
    write(args.out/'summary.json',summary)
    write(args.out/'verification.json',dict(verified_saved_models=len(rows),source_counts=[1600,1600],source_train_counts=[800,800],
          source_raw_split_gap=4000,unique_raw_intervals=3200,within_split_raw_overlap=True,exact_author_replication=False,
          checks=['Raw SHA256','Unique intervals','No shared raw samples between source splits','Unchanged IMS held-out IDs',
                  'TRAIN/calibration-only scalers','Saved probabilities','Frozen parameters','100 source epochs1300updates']))


if __name__=='__main__':
    main()
