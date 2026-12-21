"""Frozen research method v1: robust reference normalization + Conv bias transfer.

The reference is NEVER assigned training labels. Training needs true labeled
healthy/fault examples. NumPy inference does not require TensorFlow. This is a
research release, not certification of independent-machine or device performance.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'novelty'),str(ROOT/'src')]
from bearing_tl.features import FEATURE_NAMES
from reference_robustness_components import robust_calibration
from masked_bias_engine import forward
from scipy.special import softmax

VERSION='robust-reference-bias-v1'
SHAPES=((3,1,32),(32,),(3,32,16),(16,),(48,16),(16,),(16,2),(2,))


def matrix(x, minimum=1):
    x=np.asarray(x,dtype=np.float64)
    if x.ndim!=2 or x.shape[1]!=10 or len(x)<minimum or not np.isfinite(x).all():
        raise ValueError('Expected finite (N,10) features in FEATURE_NAMES order')
    return x


def normalize(x, calibration):
    x=matrix(x)
    a=np.asarray(calibration['slope'],dtype=np.float64)
    b=np.asarray(calibration['intercept'],dtype=np.float64)
    if a.shape!=(10,) or b.shape!=(10,) or not np.isfinite(np.r_[a,b]).all() or (a<=0).any():
        raise ValueError('Invalid fixed calibration')
    with np.errstate(over='ignore',invalid='ignore'):
        z=x*a+b
    if not np.isfinite(z).all() or np.max(np.abs(z))>np.finfo(np.float32).max:
        raise ValueError('Normalized features exceed float32 range; no silent clipping')
    return z.astype(np.float32)


def export_bundle(path,weights,calibration,metadata):
    path=Path(path)
    if path.suffix!='.npz':raise ValueError('Bundle must end in .npz')
    if path.exists():raise FileExistsError(path)
    if len(weights)!=8:raise ValueError('Expected eight weight arrays')
    arrays={}
    for i,(w,shape) in enumerate(zip(weights,SHAPES)):
        a=np.array(w,dtype=np.float32,copy=True)
        if a.shape!=shape or not np.isfinite(a).all():raise ValueError('Invalid CNN weights')
        arrays[f'w{i}']=a
    normalize(np.zeros((1,10)),calibration)
    meta=dict(metadata,version=VERSION,feature_names=FEATURE_NAMES,calibration=calibration,
              reference_used_as_training_labels=False,model_float32_bytes=9992,
              calibration_coefficient_dtype='float64',calibration_coefficient_bytes=160,
              note='Payload counts exclude metadata, file compression, runtime and training memory')
    payload=json.dumps(meta,ensure_ascii=False,allow_nan=False)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('xb') as f:np.savez_compressed(f,metadata=np.array(payload),**arrays)
    return meta


def load_bundle(path):
    with np.load(path,allow_pickle=False) as data:
        meta=json.loads(str(data['metadata']))
        if meta['version']!=VERSION or meta['feature_names']!=FEATURE_NAMES:
            raise ValueError('Wrong model version or feature order')
        weights=[data[f'w{i}'].copy() for i in range(8)]
    for w,shape in zip(weights,SHAPES):
        if w.shape!=shape or w.dtype!=np.float32 or not np.isfinite(w).all():raise ValueError('Invalid weights')
        w.flags.writeable=False
    normalize(np.zeros((1,10)),meta['calibration'])
    return weights,meta


def predict_bundle(path,x,batch_size=128):
    if not isinstance(batch_size,int) or batch_size<1:raise ValueError('Positive integer batch_size required')
    x=matrix(x,minimum=0);weights,meta=load_bundle(path)
    if not len(x):return np.empty((0,2),dtype=np.float32)
    chunks=[]
    for start in range(0,len(x),batch_size):
        z=normalize(x[start:start+batch_size],meta['calibration'])
        with np.errstate(over='ignore',invalid='ignore'):logits,_=forward(z,weights)
        if not np.isfinite(logits).all():raise ValueError('Nonfinite CNN logits; input outside numerical operating range')
        chunks.append(softmax(logits,axis=1))
    return np.concatenate(chunks)


def fit_bundle(source,x,y,reference,path,seed=711):
    """No TEST or reference-label arguments: only true labels update the CNN."""
    x=matrix(x,2);h=matrix(reference,2);y=np.asarray(y)
    if y.shape!=(len(x),) or not np.isin(y,[0,1]).all() or len(np.unique(y))!=2:
        raise ValueError('True binary labels with both classes required')
    y=y.astype(int)
    from bias_reference_study import model,reset,variables_for,fit_updates
    reset(seed+100);net=model();net.load_weights(source);before=net.get_weights()
    c=robust_calibration(x,h)
    history,seen,state=fit_updates(net,variables_for(net,'conv_bias'),normalize(x,c),y,600,seed+200,.1)
    weights=net.get_weights()
    for i in (0,2,4,5,6,7):np.testing.assert_array_equal(weights[i],before[i])
    sha=lambda value:hashlib.sha256(value).hexdigest()
    meta=export_bundle(path,weights,c,dict(seed=seed,source_sha256=sha(Path(source).read_bytes()),
        labeled_features_sha256=sha(x.tobytes()),labeled_labels_sha256=sha(y.tobytes()),
        reference_features_sha256=sha(h.tobytes()),labeled_count=len(x),reference_count=len(h),
        class_counts=np.bincount(y,minlength=2).tolist(),updates=600,learning_rate=.1,
        updated_parameters=48,frozen_kernels_and_dense_checked=True,examples_seen=seen,state=state))
    return net,meta,history


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
    t=sub.add_parser('train');t.add_argument('--source',type=Path,required=True);t.add_argument('--data',type=Path,required=True)
    t.add_argument('--out',type=Path,required=True);t.add_argument('--seed',type=int,default=711)
    q=sub.add_parser('predict');q.add_argument('--model',type=Path,required=True);q.add_argument('--data',type=Path,required=True)
    q.add_argument('--out',type=Path,required=True);q.add_argument('--batch-size',type=int,default=128)
    args=p.parse_args()
    with np.load(args.data,allow_pickle=False) as d:
        if d['feature_names'].tolist()!=FEATURE_NAMES:raise ValueError('Feature order mismatch')
        if args.action=='train':
            from bias_reference_study import tf
            tf.config.threading.set_inter_op_parallelism_threads(1);tf.config.threading.set_intra_op_parallelism_threads(1)
            tf.config.experimental.enable_op_determinism()
            _,meta,_=fit_bundle(args.source,d['labeled_x'],d['labeled_y'],d['reference_x'],args.out,args.seed)
            print(json.dumps({k:meta[k] for k in ('version','updated_parameters','labeled_count','reference_count')},indent=2))
        else:
            scores=predict_bundle(args.model,d['x'],args.batch_size)
            args.out.parent.mkdir(parents=True,exist_ok=True)
            with args.out.open('xb') as f:np.savez_compressed(f,scores=scores,prediction=scores.argmax(1))
            print('Predicted',len(scores),'windows')


if __name__=='__main__':main()
