"""Reload every validation-search model; never access target TEST features."""
import json
from pathlib import Path

from accuracy_level_study import ROOT, tf, np, model, write, digest, transform, validation, load_target


def check(row, directory, source_directory, method, target, lookup):
    split=json.loads((source_directory/'target_split.json').read_text())
    vi=np.asarray([lookup[v] for v in split['ids']['val']])
    path=directory/f"{row['candidate']}.weights.h5"
    assert digest(path)==row['weights_sha256']
    net=model();net.load_weights(source_directory/'source.weights.h5');initial=net.get_weights()
    net.load_weights(path)
    old=initial[:4] if method=='dense_wb' else initial[4:]
    new=net.get_weights()[:4] if method=='dense_wb' else net.get_weights()[4:]
    for a,b in zip(old,new):np.testing.assert_array_equal(a,b)
    result=validation(net,transform(target['target_x'][vi],split['scaler']),target['target_y'][vi])
    assert result['accuracy']==row['validation']['accuracy']
    np.testing.assert_allclose(result['loss'],row['validation']['loss'],rtol=0,atol=1e-6)


def main():
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    target=load_target();lookup={v:i for i,v in enumerate(target['target_ids'])}
    dense=ROOT/'runs/accuracy_level_v1';conv=ROOT/'runs/accuracy_level_conv_v1'
    checked=dict(dense=0,conv=0)
    for row in json.loads((dense/'search_rows.json').read_text()):
        directory=dense/'search'/f"seed_{row['seed']}"/f"{row['pool']}_source{row['source_epochs']}"
        check(row,directory,directory,'dense_wb',target,lookup);checked['dense']+=1
    for row in json.loads((conv/'search_rows.json').read_text()):
        directory=conv/'search'/f"seed_{row['seed']}"
        source=dense/'search'/f"seed_{row['seed']}"/'all_loads_source300'
        check(row,directory,source,'conv_wb',target,lookup);checked['conv']+=1
    assert checked==dict(dense=54,conv=18)
    write(conv/'search_verification.json',dict(reloaded_search_models=checked,
        validation_accuracy_and_loss_verified=True,frozen_layers_verified=True,
        target_test_features_not_evaluated=True,all_candidates_retained=True))
    print('Search model reload verification:',checked,flush=True)


if __name__=='__main__':main()
