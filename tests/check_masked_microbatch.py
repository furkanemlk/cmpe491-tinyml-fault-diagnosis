"""Gradient accumulation keeps a logical batch fixed while lowering workspace."""
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'novelty'))
import numpy as np
from masked_bias_engine import MaskedAdam


def main():
    d=ROOT/'runs/masked_bias_workspace_v1';f=np.load(d/'fixture.npz');w=[f[f'w{i}'] for i in range(8)]
    rng=np.random.default_rng(9401);checks=[]
    for wb in (True,False):
        full=MaskedAdam(w,wb,.001);micro=MaskedAdam(w,wb,.001);error=0.
        for step in range(10):
            x=rng.normal(size=(128,10)).astype(np.float32);y=rng.integers(0,2,128)
            drop=(rng.random((128,1,16))>=.2).astype(np.float32)/np.float32(.8)
            sw=rng.uniform(.5,1.5,128).astype(np.float32)
            lf=full.step(x,y,drop,sw);lm=micro.step(x,y,drop,sw,microbatch=16)
            np.testing.assert_allclose(lf,lm,atol=2e-6,rtol=1e-5)
            for a,b in zip(full.weights,micro.weights):
                error=max(error,float(np.max(np.abs(a-b))))
                np.testing.assert_allclose(a,b,atol=3e-6,rtol=1e-4)
            assert full.t==micro.t==step+1
        checks.append(dict(wb=wb,logical_batch=128,microbatch=16,adam_updates=10,max_weight_error=error))
    (d/'microbatch_parity.json').write_text(json.dumps(dict(passed=True,checks=checks),indent=2));print(checks)


if __name__=='__main__':main()
