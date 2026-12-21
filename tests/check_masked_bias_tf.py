"""Compare actual NumPy gradients and Adam updates against TensorFlow."""
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'novelty'),str(ROOT/'baseline')]
from tensorflow_audit import tf,model
import numpy as np
from masked_bias_engine import loss_grad,MaskedAdam


def main():
    tf.config.threading.set_inter_op_parallelism_threads(1);tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.get_logger().setLevel('ERROR');tf.keras.utils.set_random_seed(9301)
    rng=np.random.default_rng(9302);net=model();weights=net.get_weights();checks=[]
    for wb in (False,True):
        for batch in (1,16,128):
            x=rng.normal(size=(batch,10)).astype(np.float32);y=rng.integers(0,2,batch)
            drop=(rng.random((batch,1,16))>=.2).astype(np.float32)/np.float32(.8)
            sw=rng.uniform(.5,1.5,batch).astype(np.float32)
            variables=[tf.Variable(v) for v in weights];ix=(0,1,2,3) if wb else (1,3)
            optimizer=tf.keras.optimizers.Adam(.001,epsilon=1e-7);engine=MaskedAdam(weights,wb,.001)
            maxg=0.;maxw=0.
            for step in range(5):
                with tf.GradientTape() as tape:
                    a=tf.nn.relu(tf.nn.conv1d(x[:,:,None],variables[0],1,'VALID')+variables[1])
                    a=tf.nn.relu(tf.nn.conv1d(a,variables[2],1,'VALID')+variables[3])
                    a=tf.nn.max_pool1d(a,2,2,'VALID')*drop
                    a=tf.nn.relu(tf.reshape(a,(-1,48))@variables[4]+variables[5])
                    logits=a@variables[6]+variables[7]
                    loss=tf.reduce_mean(tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=tf.one_hot(y,2),logits=logits),axis=1)*sw)
                gradients=tape.gradient(loss,[variables[i] for i in ix])
                nl,ng=loss_grad(x,y,engine.weights,drop,wb,sw)
                np.testing.assert_allclose(nl,loss.numpy(),atol=3e-6,rtol=1e-5)
                for i,g in zip(ix,gradients):
                    maxg=max(maxg,float(np.max(np.abs(g.numpy()-ng[i]))))
                    np.testing.assert_allclose(ng[i],g.numpy(),atol=4e-6,rtol=3e-4)
                optimizer.apply_gradients(zip(gradients,[variables[i] for i in ix]))
                engine.step(x,y,drop,sw)
                for i in range(8):
                    maxw=max(maxw,float(np.max(np.abs(variables[i].numpy()-engine.weights[i]))))
                    np.testing.assert_allclose(engine.weights[i],variables[i].numpy(),atol=3e-6,rtol=1e-4)
                    if i not in ix:np.testing.assert_array_equal(engine.weights[i],weights[i])
            checks.append(dict(wb=wb,batch=batch,steps=5,gradient_max_abs=maxg,weights_max_abs=maxw))
    # Explicit logit loss agrees with the current native Keras BCE metadata path.
    net.set_weights(weights);x=rng.normal(size=(16,10)).astype(np.float32);y=rng.integers(0,2,16)
    out=net(x,training=False)
    a=float(tf.keras.losses.BinaryCrossentropy()(tf.one_hot(y,2),out))
    b=loss_grad(x,y,weights)[0];np.testing.assert_allclose(a,b,atol=1e-6)
    dest=ROOT/'runs/masked_bias_workspace_v1';dest.mkdir(exist_ok=True)
    np.savez(dest/'fixture.npz',**{f'w{i}':w for i,w in enumerate(weights)})
    (dest/'gradient_parity.json').write_text(json.dumps(dict(passed=True,tensorflow=tf.__version__,keras=tf.keras.__version__,checks=checks,native_bce=a,explicit_bce=b),indent=2))
    print('PASS6 gradient/update checks',json.dumps(checks))


if __name__=='__main__':main()
