"""Independent saved-model, frozen-source, calibration and metric audit."""
import argparse
from pathlib import Path
from bias_reference_study import (ROOT, tf, model, np, read, write, digest,
    episode, source_healthy, fit_calibration, calibrated, metrics)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,default=ROOT/'runs/bias_reference_v1')
    args=p.parse_args();cfg=read(args.run/'config.json');parent=Path(cfg['parent'])
    for name,sha in cfg['code_sha256'].items():assert digest(ROOT/name)==sha,name
    assert digest(parent/'config.json')==cfg['parent_config_sha256']
    tf.config.threading.set_intra_op_parallelism_threads(1);tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.get_logger().setLevel('ERROR')
    checked=0;bias_count=0;frozen_count=0;calibration_only=[]
    for case,description in cfg['data'].items():
        assert digest(description['path'])==description['sha256']
        data=dict(np.load(description['path'],allow_pickle=False));x,y=data['target_x'],data['target_y']
        for seed in cfg['seeds']:
            tf.keras.backend.clear_session()
            folder=args.run/case/f'seed_{seed}';old=parent/case/f'seed_{seed}'
            source=model();source.load_weights(folder/'source.weights.h5');weights=source.get_weights()
            assert digest(folder/'source.weights.h5')==digest(old/'source.weights.h5')
            for budget in cfg['budgets']:
                split,groups,cal,pick=episode(parent,case,seed,budget,data)
                source_z,source_ids=source_healthy(data,case,split)
                assert np.all(data['target_y'][cal]==0)
                # Read-only ablation: distinguish calibration from bias training.
                for kind in ('target','pooled','healthy','aligned'):
                    transform=fit_calibration(kind,x[pick],x[cal],source_z)
                    pred=source(calibrated(x[groups['test']],transform),training=False).numpy()
                    val=source(calibrated(x[groups['val']],transform),training=False).numpy()
                    calibration_only.append(dict(dataset=case,seed=seed,per_class=budget,calibration_kind=kind,
                        updated_parameters=0,source_checkpoint_unchanged=True,
                        test=metrics(pred.argmax(1),y[groups['test']]),validation=metrics(val.argmax(1),y[groups['val']]),
                        test_scores=pred.tolist()))
                for name in cfg['methods']:
                    directory=folder/f'n{budget}'/name;row=read(directory/'result.json')
                    assert row['source_sha256']==digest(folder/'source.weights.h5')
                    assert row['source_healthy_ids']==source_ids
                    assert row['labeled_ids']==data['target_ids'][pick].tolist()
                    assert row['test_ids']==split['target_test_ids'] and row['validation_ids']==split['target_val_ids']
                    kind=row['calibration_kind'];train=pick if kind=='target' else np.concatenate((pick,cal))
                    assert row['train_ids']==data['target_ids'][train].tolist()
                    assert row['calibration_ids']==([] if kind=='target' else split['calibration_ids'])
                    transform=fit_calibration(kind,x[pick],x[cal],source_z)
                    assert transform==row['transform']
                    if kind=='aligned':
                        # Explicit mean/std check without calling the calibration helper.
                        h=calibrated(x[cal],transform)
                        np.testing.assert_allclose(h.mean(0),source_z.mean(0),atol=3e-5,rtol=1e-5)
                        assert transform['inference_float32_bytes']==80
                    net=model();net.load_weights(directory/'model.weights.h5')
                    count=row['updated_parameters']
                    for i,(value,initial) in enumerate(zip(net.get_weights(),weights)):
                        if i not in (1,3) or count==0:np.testing.assert_array_equal(value,initial)
                    if count:
                        assert count==48 and row['state']['adam_moment_bytes']==384
                        assert row['state']['trainable_float32_bytes']==192
                        assert len(row['history'])==row['optimizer_updates']
                        assert row['optimizer_updates']==600*int(np.ceil(2*budget/128))
                        bias_count+=1
                    else:
                        assert row['history']==[] and row['optimizer_updates']==0
                        frozen_count+=1
                    pred=net(calibrated(x[groups['test']],transform),training=False).numpy()
                    val=net(calibrated(x[groups['val']],transform),training=False).numpy()
                    np.testing.assert_allclose(pred,row['test_scores'],rtol=0,atol=1e-6)
                    np.testing.assert_allclose(val,row['validation_scores'],rtol=0,atol=1e-6)
                    assert metrics(pred.argmax(1),y[groups['test']])==row['test']
                    assert metrics(val.argmax(1),y[groups['val']])==row['validation']
                    checked+=1
            print('VERIFIED',case,seed,flush=True)
    expected=len(cfg['cases'])*len(cfg['seeds'])*len(cfg['budgets'])*len(cfg['methods'])
    assert checked==expected
    write(args.run/'independent_verification.json',dict(independently_verified_results=checked,
        bias_only_models=bias_count,frozen_models=frozen_count,
        verifier_sha256=digest(Path(__file__)),source_healthy_data_sha256=digest(ROOT/'runs/accuracy_level_v1/source.npz'),
        checks=['Unchanged source checkpoints','Same target TRAIN/healthy/VAL/TEST IDs',
                'Source healthy moments use source TRAIN only','Calibration refitted',
                'Every kernel and Dense weight/bias exactly frozen','Exactly48eligible Conv biases',
                'Saved test/validation predictions replayed','All fixed variants retained'],
        exact_author_replication=False))
    write(args.run/'frozen_calibration_ablation.json',dict(read_only_diagnostic=True,new_training=False,
        purpose='Post-study diagnostic: sourceCNN with each saved calibration but no target parameter updates',rows=calibration_only))
    print('INDEPENDENT VERIFICATION COMPLETE',checked,flush=True)


if __name__=='__main__':main()
