"""Measured host NumPy allocations, not device RAM or TensorFlow RSS."""
import gc
import json
import sys
import time
import tracemalloc
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
import numpy as np
from masked_bias_engine import MaskedAdam,forward


def main():
    fixture=ROOT/'runs/masked_bias_workspace_v1'
    out=ROOT/'runs/masked_bias_workspace_v2';out.mkdir(exist_ok=False)
    assert json.loads((fixture/'gradient_parity.json').read_text())['passed']
    assert json.loads((fixture/'microbatch_parity.json').read_text())['passed']
    f=np.load(fixture/'fixture.npz');w=[f[f'w{i}'] for i in range(8)];rng=np.random.default_rng(9303)
    # Verify this NumPy build's native array allocations are actually traced.
    tracemalloc.start();base=tracemalloc.get_traced_memory()[0];check=np.empty(1000000,np.float32)
    traced=tracemalloc.get_traced_memory()[0]-base;assert traced>=check.nbytes
    del check;tracemalloc.stop();rows=[]
    for batch in (1,16,128):
        x=rng.normal(size=(batch,10)).astype(np.float32);y=rng.integers(0,2,batch)
        drop=(rng.random((batch,1,16))>=.2).astype(np.float32)/np.float32(.8)
        for wb,micro in [(True,None),(False,None)]+([(True,16),(False,16)] if batch==128 else []):
            # Same frozen weights, same fixed mask, same arrays and optimizer.
            engine=MaskedAdam(w,wb,.001)
            for _ in range(3):engine.step(x,y,drop,microbatch=micro)
            active=batch if micro is None else micro
            _,cache=forward(x[:active],w,drop[:active],wb)
            retained=sum(v.nbytes for v in cache.values());del cache
            for repeat in range(10):
                gc.collect();tracemalloc.start();tracemalloc.reset_peak();start=time.perf_counter()
                loss=engine.step(x,y,drop,microbatch=micro)
                elapsed=time.perf_counter()-start;current,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
                moments=sum(a.nbytes for a in list(engine.m.values())+list(engine.v.values()))
                modelbytes=sum(v.nbytes for v in engine.weights)
                rows.append(dict(batch=batch,microbatch=micro,wb=wb,repeat=repeat,peak_step_traced_bytes=peak,
                    retained_cache_bytes=retained,adam_moments_bytes=moments,model_bytes=modelbytes,
                    model_moments_step_peak_bytes=modelbytes+moments+peak,step_seconds=elapsed,loss=loss))
    summary=[]
    for batch,wb,micro in dict.fromkeys((r['batch'],r['wb'],r['microbatch']) for r in rows):
        g=[r for r in rows if (r['batch'],r['wb'],r['microbatch'])==(batch,wb,micro)];r=dict(batch=batch,wb=wb,microbatch=micro)
        for k in ('peak_step_traced_bytes','retained_cache_bytes','adam_moments_bytes','model_bytes','model_moments_step_peak_bytes','step_seconds'):
            v=[s[k] for s in g];r[k+'_mean']=float(np.mean(v));r[k+'_sd']=float(np.std(v,ddof=1))
        summary.append(r)
    (out/'profile.json').write_text(json.dumps(dict(date='2026-10-22',measurement='Actual host NumPy/Python traced per-step allocations plus separately counted retained weights/moments; input buffers and framework/device runtime excluded',
        physical_device_measurement=False,numpy=np.__version__,traced_array_check_bytes=traced,rows=rows,summary=summary),indent=2))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
