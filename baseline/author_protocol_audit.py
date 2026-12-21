"""Independent diagnostic of author-associated public scripts, not an exact replication.

Never executes or redistributes the downloaded code. Missing author H5/CSV are
replaced by explicitly identified local artifacts. Test-fitted scaling is kept
as a separately labelled diagnostic, with a paired train-only counterpart.
"""
import json
import shutil
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'novelty'))
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow_audit import tf,model,variables_for,SEEDS
from sampling_audit import digest,write
from study_components import scaler_record,apply_transform

REPO=ROOT/'.cache/author_sources/transfer_learning'
COMMIT='bde8ffdab692661f8d648932fe88f3e22f419e5d'


def fit_local(net,variables,x,y,epochs,seed,bias):
    optimizer=tf.keras.optimizers.Adam(.1 if bias else .001,epsilon=1e-7)
    optimizer.build(variables)
    loss_fn=tf.keras.losses.BinaryCrossentropy()
    @tf.function(input_signature=[tf.TensorSpec([None,10],tf.float32),tf.TensorSpec([None,2],tf.float32)])
    def step(a,b):
        with tf.GradientTape() as tape:
            loss=loss_fn(b,net(a,training=True))
        optimizer.apply_gradients(zip(tape.gradient(loss,variables),variables))
        if bias:
            # Public bias script performs a second training=True metric pass.
            tf.reduce_mean(net(a,training=True))
        return loss
    rng=np.random.default_rng(seed)
    labels=np.eye(2,dtype='float32')[y]
    history=[]
    for epoch in range(epochs):
        order=np.arange(len(x)) if bias else rng.permutation(len(x))
        losses=[]
        for start in range(0,len(order),128):
            ids=order[start:start+128]
            losses.append(float(step(x[ids],labels[ids])))
        assert np.isfinite(losses).all()
        history.append(float(np.mean(losses)))
    return history


def main():
    out=ROOT/'runs/author_protocol_v1'
    if out.exists():
        raise RuntimeError('Fresh output required')
    out.mkdir(parents=True)
    data_path=ROOT/'data/processed/cwru_ims_paper_v2.npz'
    data=dict(np.load(data_path,allow_pickle=False))
    x,y=data['target_x'],data['target_y']
    scripts={p.name:digest(p) for p in REPO.glob('*.py')}
    write(out/'config.json',dict(repository='https://github.com/SupriyaAsutkarIITB/Transfer-learning-finetuning-weights-and-biases',
          commit=COMMIT,scripts_sha256=scripts,code_sha256=digest(Path(__file__)),data_sha256=digest(data_path),seeds=SEEDS,
          selected_rows='ConvWB:first300 + [-301:-1]; ConvBias:[100:400] + [-301:-1]',
          mapping_assumption='IMS_3.csv unavailable; chronological cached IMS test3/channel3 used as row-order proxy',
          split='Unstratified70/30; WB:last20%of70%validation; bias:random20%of70%validation',
          authors_source_model_available=False,author_csv_available=False,exact_replication=False,
          scaling_scopes=['all_selected_including_test_DIAGNOSTIC','train_only_clean'],
          sources=['small_6per_class','overlap_800per_class_NONPAPER'],
          differences=['Modern TensorFlow/Keras; exact original versions unknown','Our deterministic seeds and NumPy WB shuffle; original unspecified',
                       'Architecture inferred from paper; missing H5 prevents confirming indexed layer mapping',
                       'Missing CSV prevents confirming feature column order and original preprocessing'],
          redistributes_author_code=False))
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.experimental.enable_op_determinism()
    rows=[]
    for seed in SEEDS:
        for strategy in ('conv_wb','conv_bias'):
            bias=strategy=='conv_bias'
            selected=np.r_[np.arange(100,400) if bias else np.arange(300),np.arange(len(y)-301,len(y)-1)]
            assert np.bincount(y[selected]).tolist()==[300,300]
            remaining,test=train_test_split(selected,test_size=.3,random_state=seed+1000)
            if bias:
                train,val=train_test_split(remaining,test_size=.2,random_state=seed+2000)
            else:
                train,val=remaining[:336],remaining[336:]
            assert (len(train),len(val),len(test))==(336,84,180)
            assert len(set(np.r_[train,val,test]))==600
            for source_name,source_dir in [('small','tensorflow_audit_v1'),('overlap','overlap_diagnostic_v2')]:
                folder=out/source_name/f'seed_{seed}'/strategy
                folder.mkdir(parents=True)
                source=ROOT/f'runs/{source_dir}/seed_{seed}/source.weights.h5'
                shutil.copyfile(source,folder/'source.weights.h5')
                write(folder/'splits.json',dict(train_ids=data['target_ids'][train].tolist(),val_ids=data['target_ids'][val].tolist(),
                      test_ids=data['target_ids'][test].tolist(),source_sha256=digest(source)))
                for scope in ('all_selected_including_test_DIAGNOSTIC','train_only_clean'):
                    tf.keras.backend.clear_session()
                    tf.keras.utils.set_random_seed(seed+100)
                    net=model()
                    net.load_weights(source)
                    initial=net.get_weights()
                    variables=variables_for(net,strategy)
                    scaler=StandardScaler().fit(x[selected if scope.startswith('all_') else train])
                    record=scaler_record(scaler)
                    epochs=300 if bias else 150
                    history=fit_local(net,variables,scaler.transform(x[train]).astype('float32'),y[train],epochs,seed+200,bias)
                    scores=net(scaler.transform(x[test]).astype('float32'),training=False).numpy()
                    net.save_weights(folder/(scope+'.weights.h5'))
                    check=model()
                    check.load_weights(folder/(scope+'.weights.h5'))
                    np.testing.assert_allclose(check(apply_transform(x[test],record).astype('float32'),training=False).numpy(),scores,atol=1e-6,rtol=0)
                    allowed={id(v) for v in variables}
                    for variable,original in zip(net.weights,initial):
                        if id(variable) not in allowed:
                            np.testing.assert_array_equal(variable.numpy(),original)
                    row=dict(seed=seed,strategy=strategy,source=source_name,scope=scope,scaler=record,epochs=epochs,
                             accuracy=float(np.mean(scores.argmax(1)==y[test])),test_scores=scores.tolist(),test_labels=y[test].tolist(),history=history)
                    write(folder/(scope+'.json'),row)
                    rows.append(row)
                    print(seed,source_name,strategy,scope,round(100*row['accuracy'],2),flush=True)
        write(out/'rows.json',rows)
    summary=[]
    for source in ('small','overlap'):
        for strategy in ('conv_wb','conv_bias'):
            for scope in ('all_selected_including_test_DIAGNOSTIC','train_only_clean'):
                values=[100*r['accuracy'] for r in rows if (r['source'],r['strategy'],r['scope'])==(source,strategy,scope)]
                summary.append(dict(source=source,strategy=strategy,scope=scope,mean=float(np.mean(values)),sd=float(np.std(values,ddof=1)),runs=len(values)))
    write(out/'summary.json',summary)
    write(out/'verification.json',dict(saved_predictions_reloaded=len(rows),frozen_parameters_checked=True,exact_author_replication=False,
          caution='All-selected scaling uses held-out observations. Do not report it as a clean novelty baseline.'))


if __name__=='__main__':
    main()
