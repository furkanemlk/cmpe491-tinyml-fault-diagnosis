"""Give Conv W+B the same validation search budget as the Dense study.

Keep the globally selected source, exact saved checkpoints, splits, and Dense
result from accuracy_level_v1. This is an explicitly exploratory continuation on
a previously inspected benchmark, not an untouched confirmatory experiment.
"""
import argparse
import json
from pathlib import Path

from accuracy_level_study import (ROOT, tf, np, model, variables_for, reset, record,
    transform, write, digest, validation, fit_snapshots, load_target,
    LEARNING_RATES, DENSE_EPOCHS, SEARCH_SEEDS, EVALUATION_SEEDS)


def split_indices(target, directory):
    saved=json.loads((directory/'target_split.json').read_text())
    lookup={v:i for i,v in enumerate(target['target_ids'])}
    groups={key:np.asarray([lookup[v] for v in values]) for key,values in saved['ids'].items()}
    assert len(set(np.concatenate(list(groups.values())).tolist()))==600
    return groups,saved['scaler']


def assert_frozen_dense(net, initial):
    for value,original in zip(net.get_weights()[4:],initial[4:]):
        np.testing.assert_array_equal(value,original)


def search(previous,out):
    if out.exists():raise RuntimeError('Fresh output required')
    out.mkdir(parents=True)
    parent=json.loads((previous/'selection.json').read_text())['selected']
    assert parent['pool']=='all_loads' and parent['source_epochs']==300
    config=dict(previous=str(previous),parent_selection_sha256=digest(previous/'selection.json'),
                parent_evaluation_sha256=digest(previous/'evaluation_rows.json'),
                search_seeds=SEARCH_SEEDS,evaluation_seeds=EVALUATION_SEEDS,
                learning_rates=LEARNING_RATES,epochs=DENSE_EPOCHS,method='conv_wb',batch_size=128,
                source='Reuse selected all_loads300 source weights without retraining',
                target='Exact same TRAIN/VAL/TEST window IDs as parent study',
                selection='Maximum mean validation accuracy, then minimum validation native BCE, then fewer epochs and lower lr',
                benchmark_previously_tested=True,
                exploration_note='v1 test results were already inspected before this symmetric Conv search; this is not fresh confirmatory evidence.',
                exact_paper_replication=False,author_manifest_recovered=False,
                code_sha256={str(p.relative_to(ROOT)):digest(p) for p in [Path(__file__),ROOT/'baseline/accuracy_level_study.py',ROOT/'baseline/tensorflow_audit.py']},
                target_sha256=digest(ROOT/'data/processed/cwru_ims_paper_v2.npz'))
    write(out/'config.json',config)
    target=load_target();rows=[]
    for seed in SEARCH_SEEDS:
        source=previous/'search'/f'seed_{seed}'/'all_loads_source300'
        tg,sc=split_indices(target,source)
        directory=out/'search'/f'seed_{seed}';directory.mkdir(parents=True)
        write(directory/'provenance.json',dict(source=str(source),source_weights_sha256=digest(source/'source.weights.h5'),target_split_sha256=digest(source/'target_split.json')))
        for lr in LEARNING_RATES:
            reset(seed+100);net=model();net.load_weights(source/'source.weights.h5');initial=net.get_weights()
            snapshots,history=fit_snapshots(net,variables_for(net,'conv_wb'),
                transform(target['target_x'][tg['train']],sc),target['target_y'][tg['train']],DENSE_EPOCHS,seed+200,lr)
            write(directory/f'lr{lr:g}_history.json',history)
            for epochs,weights in snapshots.items():
                net.set_weights(weights);assert_frozen_dense(net,initial)
                name=f'lr{lr:g}_epochs{epochs}';path=directory/f'{name}.weights.h5'
                net.save_weights(path)
                rows.append(dict(candidate=name,seed=seed,learning_rate=lr,epochs=epochs,
                    weights_sha256=digest(path),validation=validation(net,transform(target['target_x'][tg['val']],sc),target['target_y'][tg['val']])))
        write(out/'search_rows.json',rows)
        print('CONV VALIDATION',seed,[(r['candidate'],round(100*r['validation']['accuracy'],2)) for r in rows if r['seed']==seed],flush=True)
    summary=[]
    for name in dict.fromkeys(r['candidate'] for r in rows):
        group=[r for r in rows if r['candidate']==name];assert len(group)==3
        summary.append(dict(candidate=name,learning_rate=group[0]['learning_rate'],epochs=group[0]['epochs'],
            validation_accuracy=float(np.mean([r['validation']['accuracy'] for r in group])),
            validation_loss=float(np.mean([r['validation']['loss'] for r in group]))))
    ordered=sorted(summary,key=lambda r:(-r['validation_accuracy'],r['validation_loss'],r['epochs'],r['learning_rate']))
    write(out/'selection.json',dict(selected=ordered[0],all_candidates=ordered,
                                  search_rows_sha256=digest(out/'search_rows.json'),selection_uses_test=False))
    print('CONV FROZEN SELECTION',json.dumps(ordered[0]),flush=True)


def evaluate(previous,out):
    if (out/'evaluation').exists():raise RuntimeError('Evaluation already exists')
    selected=json.loads((out/'selection.json').read_text())['selected']
    write(out/'evaluation_plan.json',dict(selection_sha256=digest(out/'selection.json'),
          selected=selected,seeds=EVALUATION_SEEDS,all_seeds_reported=True))
    target=load_target();rows=[]
    for seed in EVALUATION_SEEDS:
        source=previous/'evaluation'/f'seed_{seed}'/'selected'
        tg,sc=split_indices(target,source)
        directory=out/'evaluation'/f'seed_{seed}';directory.mkdir(parents=True)
        reset(seed+100);net=model();net.load_weights(source/'source.weights.h5');initial=net.get_weights()
        _,history=fit_snapshots(net,variables_for(net,'conv_wb'),transform(target['target_x'][tg['train']],sc),
                  target['target_y'][tg['train']],(selected['epochs'],),seed+200,selected['learning_rate'])
        assert_frozen_dense(net,initial)
        path=directory/'conv_wb.weights.h5';net.save_weights(path)
        probabilities=net(transform(target['target_x'][tg['test']],sc),training=False).numpy()
        row=dict(seed=seed,epochs=selected['epochs'],learning_rate=selected['learning_rate'],
                 source=str(source),source_weights_sha256=digest(source/'source.weights.h5'),
                 target_split_sha256=digest(source/'target_split.json'),weights_sha256=digest(path),
                 updated_parameters=1680,history=history,scaler=sc,
                 validation=validation(net,transform(target['target_x'][tg['val']],sc),target['target_y'][tg['val']]),
                 test_accuracy=float(np.mean(probabilities.argmax(1)==target['target_y'][tg['test']])),
                 test_probabilities=probabilities.tolist(),test_labels=target['target_y'][tg['test']].tolist())
        write(directory/'conv_wb.json',row);rows.append(row);write(out/'evaluation_rows.json',rows)
        print('CONV EVALUATION',seed,round(100*row['test_accuracy'],2),flush=True)
    values=np.asarray([100*r['test_accuracy'] for r in rows])
    dense=next(r for r in json.loads((previous/'summary.json').read_text()) if r['family']=='selected' and r['method']=='dense_wb')
    write(out/'summary.json',dict(runs=10,conv_wb_mean=float(values.mean()),conv_wb_sd=float(values.std(ddof=1)),
          dense_wb_mean=dense['mean'],dense_wb_sd=dense['sd'],conv_epochs=selected['epochs'],conv_learning_rate=selected['learning_rate'],
          dense_epochs=dense['epochs'],dense_learning_rate=dense['learning_rate'],source_epochs=300,
          source_pool='all_loads',paper_workstation_conv=98.88,paper_workstation_dense=97.77,
          reached_accuracy_goals=bool(values.mean()>=98.88 and dense['mean']>=97.77),
          exact_paper_replication=False,benchmark_previously_tested=True))
    verify(previous,out)


def verify(previous,out):
    config=json.loads((out/'config.json').read_text())
    for path,sha in config['code_sha256'].items():assert digest(ROOT/path)==sha
    assert config['parent_selection_sha256']==digest(previous/'selection.json')
    assert config['parent_evaluation_sha256']==digest(previous/'evaluation_rows.json')
    assert config['target_sha256']==digest(ROOT/'data/processed/cwru_ims_paper_v2.npz')
    assert json.loads((out/'evaluation_plan.json').read_text())['selection_sha256']==digest(out/'selection.json')
    target=load_target();checked=0
    from sklearn.preprocessing import StandardScaler
    for seed in EVALUATION_SEEDS:
        source=previous/'evaluation'/f'seed_{seed}'/'selected'
        tg,sc=split_indices(target,source)
        assert record(StandardScaler().fit(target['target_x'][tg['train']]))==sc
        directory=out/'evaluation'/f'seed_{seed}';row=json.loads((directory/'conv_wb.json').read_text())
        assert row['source_weights_sha256']==digest(source/'source.weights.h5')
        assert row['weights_sha256']==digest(directory/'conv_wb.weights.h5')
        assert row['target_split_sha256']==digest(source/'target_split.json')
        net=model();net.load_weights(source/'source.weights.h5');initial=net.get_weights()
        net.load_weights(directory/'conv_wb.weights.h5');assert_frozen_dense(net,initial)
        p=net(transform(target['target_x'][tg['test']],sc),training=False).numpy()
        np.testing.assert_allclose(p,row['test_probabilities'],rtol=0,atol=1e-6)
        assert row['test_labels']==target['target_y'][tg['test']].tolist()
        assert row['test_accuracy']==float(np.mean(p.argmax(1)==target['target_y'][tg['test']]))
        assert len(row['history'])==row['epochs']
        checked+=1
    write(out/'verification.json',dict(reloaded_models=checked,frozen_dense_verified=True,
          parent_source_and_split_hashes_verified=True,train_only_scalers_verified=True,all_ten_seeds=True,
          exact_paper_replication=False,benchmark_previously_tested=True))
    print('CONV RELOAD VERIFIED',checked,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('search','evaluate','verify'))
    p.add_argument('--previous',type=Path,default=ROOT/'runs/accuracy_level_v1')
    p.add_argument('--out',type=Path,default=ROOT/'runs/accuracy_level_conv_v1')
    args=p.parse_args()
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.experimental.enable_op_determinism();tf.get_logger().setLevel('ERROR')
    {'search':search,'evaluate':evaluate,'verify':verify}[args.phase](args.previous,args.out)


if __name__=='__main__':main()
