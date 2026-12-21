"""Meaningful TF gradient/frozen-state check; run with .venv-tensorflow Python."""
import sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'novelty'))
sys.path.insert(0,str(ROOT/'baseline'))
from bias_reference_study import tf, model, reset, variables_for, fit_updates
from accuracy_level_study import fit_snapshots


def main():
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.get_logger().setLevel('ERROR')
    rng=np.random.default_rng(107)
    x=rng.normal(size=(12,10)).astype('float32'); y=np.repeat([0,1],6)
    reset(109); first=model(); original=first.get_weights()
    variables=variables_for(first,'conv_bias')
    assert sum(np.prod(v.shape) for v in variables)==48
    _,history=fit_snapshots(first,variables,x,y,(3,),113,.001)
    expected=first.get_weights()
    reset(109); second=model(); second.set_weights(original)
    actual_history,seen,state=fit_updates(second,variables_for(second,'conv_bias'),x,y,3,113,.001)
    for a,b in zip(second.get_weights(),expected):np.testing.assert_allclose(a,b,rtol=0,atol=1e-7)
    np.testing.assert_allclose(actual_history,history,rtol=0,atol=1e-7)
    assert seen==36 and state['adam_moment_bytes']==384 and state['trainable_float32_bytes']==192
    for index in (0,2,4,5,6,7):np.testing.assert_array_equal(second.get_weights()[index],original[index])
    assert any(not np.array_equal(second.get_weights()[i],original[i]) for i in (1,3))
    print('PASS: native balanced gradient parity; exactly48biases updated; all kernels/Dense frozen; Adam moments384bytes.')


if __name__=='__main__':main()
