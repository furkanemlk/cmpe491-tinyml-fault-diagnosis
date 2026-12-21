"""Independent replay and isolation checks for every new-record model."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'novelty'),str(ROOT/'baseline'),str(ROOT/'src')]
import numpy as np
from scipy.io import loadmat
from bearing_tl.features import extract_features,nonoverlap_windows
from tensorflow_audit import tf,model
from bias_reference_components import fit_calibration,calibrated
from bias_reference_study import source_healthy
from structured_reference_study import read,write,digest,metrics


def main():
    run=ROOT/'runs/unused_ball_records_v1';cfg=read(run/'config.json')
    assert digest(ROOT/'novelty/UNUSED_RECORD_DESIGN.md')==cfg['lock']['protocol_sha256']
    assert digest(run/'prepared.npz')==cfg['prepared_sha256']
    for p,h in cfg['raw_hashes'].items():assert digest(p)==h
    d=dict(np.load(run/'prepared.npz',allow_pickle=False))
    rebuilt={}
    for file in ('99.mat','100.mat','124.mat','125.mat','192.mat'):
        raw=ROOT/('data/raw/cwru' if file in ('99.mat','100.mat') else 'data/raw/cwru_ball_holdout_v1')/file
        m=loadmat(raw);key=f'X{raw.stem.zfill(3)}_DE_time'
        rebuilt[file]=extract_features(nonoverlap_windows(m[key],2000))
    h=rebuilt['99.mat'];nc=int(.1*len(h))
    np.testing.assert_array_equal(d['healthy_x'],h[:nc])
    np.testing.assert_array_equal(d['adapt_healthy_x'],h[nc+2:])
    np.testing.assert_array_equal(d['adapt_fault_x'],rebuilt['124.mat'])
    for name,file in [('ball007','125.mat'),('ball014','192.mat')]:
        np.testing.assert_array_equal(d[name+'_x'],np.r_[rebuilt['100.mat'],rebuilt[file]])
        np.testing.assert_array_equal(d[name+'_y'],np.r_[np.zeros(len(rebuilt['100.mat']),int),np.ones(len(rebuilt[file]),int)])
    sd=dict(np.load(ROOT/'data/processed/anrs_controls_v1/severity_de.npz',allow_pickle=False))
    tf.config.threading.set_inter_op_parallelism_threads(1);tf.config.threading.set_intra_op_parallelism_threads(1);tf.get_logger().setLevel('ERROR')
    count=0;panels=0;maxerr=0.
    for path in sorted(run.glob('seed_*/n*/*/result.json')):
        r=read(path);seed=r['seed'];n=r['per_class'];name=r['method'];kind=name.split('_')[0]
        parent=ROOT/f'runs/strong_baseline_novelty_v1/severity_de/seed_{seed}'
        assert digest(parent/'source.weights.h5')==r['source_sha256']==cfg['source_hashes'][str(seed)]
        sp=read(parent/'splits.json');sz,_=source_healthy(sd,'severity_de',sp)
        rng=np.random.default_rng(seed);a=rng.permutation(len(d['adapt_healthy_x']))[:n];f=rng.permutation(len(d['adapt_fault_x']))[:n]
        xx=np.r_[d['adapt_healthy_x'][a],d['adapt_fault_x'][f]];ids=np.r_[d['adapt_healthy_ids'][a],d['adapt_fault_ids'][f]]
        assert ids.tolist()==r['labeled_ids']
        c=fit_calibration(kind,xx,d['healthy_x'],sz)
        for k in ('slope','intercept','target_mean','target_scale'):np.testing.assert_array_equal(c[k],r['transform'][k])
        expected_ids=ids if kind=='target' else np.r_[ids,d['healthy_ids']]
        assert expected_ids.tolist()==r['train_ids']
        source=model();source.load_weights(parent/'source.weights.h5');original=source.get_weights()
        source.load_weights(path.parent/'model.weights.h5');actual=source.get_weights()
        ix=() if name.endswith('frozen') else (0,1,2,3) if name.endswith('_wb') else (1,3)
        assert r['updated_parameters']==sum(actual[i].size for i in ix)
        for i in range(8):
            if i not in ix:np.testing.assert_array_equal(actual[i],original[i])
        trainrecords={i.split('/')[1] for i in expected_ids}
        sourcerecords={i.split('/')[1] for i in sp['source_train_ids']}
        assert not trainrecords&sourcerecords
        for name,t in r['tests'].items():
            ids=d[name+'_ids'];y=d[name+'_y'];x=d[name+'_x']
            assert ids.tolist()==t['ids'] and y.tolist()==t['labels']
            testrecords={i.split('/')[1] for i in ids}
            assert not testrecords&(trainrecords|sourcerecords)
            p=source(calibrated(x,c),training=False).numpy()
            err=float(np.max(np.abs(p-np.asarray(t['scores']))));maxerr=max(maxerr,err)
            np.testing.assert_allclose(p,t['scores'],atol=1e-6,rtol=0)
            assert metrics(p.argmax(1),y)==t['metrics'];panels+=1
        count+=1
    assert count==120 and panels==240,(count,panels)
    write(run/'verification.json',dict(passed=True,models=count,test_panels=panels,maximum_replay_error=maxerr,
        frozen_kernels_and_dense_checked=True,raw_features_reextracted_and_matched=True,
        raw_record_disjointness_checked=True,all_six_methods_retained=True,
        normal_test_record_previously_seen=True,independent_machine=False))
    print('PASS',count,'models',panels,'panels','maxerr',maxerr)


if __name__=='__main__':main()
