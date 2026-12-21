"""Whole-process memory of bias-only / Conv W+B training without TensorFlow.

runs/edge_memory_v1 profiled the NumPy engine inside a process that had already
imported TensorFlow (about 528 MiB resident), so only the training increment was
TensorFlow-free. Here the worker imports NumPy and SciPy only: the source
weights and the scaled IMS rows are exported once to an .npz payload.

  export  (host, TensorFlow environment)  -> payload.npz, same data as ims300
  run     (ARM64 guest)                   -> fresh process per row, results.json
"""
import argparse
import hashlib
import json
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAYLOAD = ROOT/'runs/edge_numpy_only_v1/payload.npz'
MODES = ('idle', 'numpy_conv_wb', 'numpy_conv_bias', 'numpy_conv_wb_micro16', 'numpy_conv_bias_micro16')
EPOCHS, BATCH = 100, 128
LEARNING_RATE = {'wb': .001, 'bias': .1}


def status(key):
    try:
        lines = Path('/proc/self/status').read_text().splitlines()
    except OSError:
        return None
    for line in lines:
        if line.startswith(key + ':'):
            return int(line.split()[1]) * 1024
    return None


def reset_peak():
    try:
        Path('/proc/self/clear_refs').write_text('5')
        return True
    except OSError:
        return False


def export():
    sys.path.insert(0, str(ROOT/'baseline')); sys.path.insert(0, str(ROOT/'novelty'))
    import numpy as np
    from tensorflow_audit import model
    from edge_memory_profile import load_task
    from fair_reference_components import balanced_weights
    data = load_task('ims300')
    net = model(); net.load_weights(data['source'])
    PAYLOAD.parent.mkdir(parents=True, exist_ok=False)
    np.savez(PAYLOAD, x=data['x'], y=data['y'], test_x=data['test_x'], test_y=data['test_y'],
             sample_weight=balanced_weights(data['y']).astype('float32'),
             **{f'w{i}': w for i, w in enumerate(net.get_weights())})
    print('payload', PAYLOAD, hashlib.sha256(PAYLOAD.read_bytes()).hexdigest())


def worker(args):
    rss_start = status('VmRSS')
    import numpy as np
    sys.path.insert(0, str(ROOT/'novelty'))
    from masked_bias_engine import MaskedAdam
    rss_imported = status('VmRSS')
    d = dict(np.load(args.payload, allow_pickle=False))
    x, y, weights = d['x'], d['y'].astype(int), d['sample_weight']
    source = [d[f'w{i}'] for i in range(8)]
    kind = 'bias' if 'bias' in args.mode else 'wb'
    lr = LEARNING_RATE[kind]
    rng = np.random.default_rng(911)
    engine = MaskedAdam(source, wb=(kind == 'wb'), lr=lr)
    engine.predict(x[:1])
    micro = 16 if args.mode.endswith('micro16') else None

    def train():
        if args.mode == 'idle':
            for _ in range(EPOCHS):
                engine.predict(x[:BATCH])
            return
        for _ in range(EPOCHS):
            order = rng.permutation(len(x))
            for start in range(0, len(order), BATCH):
                pick = order[start:start + BATCH]
                drop = (rng.random((len(pick), 1, 16)) >= .2).astype(np.float32)/np.float32(.8)
                engine.step(x[pick], y[pick], drop, sample_weight=weights[pick], microbatch=micro)

    rss_before = status('VmRSS')
    hwm_reset = reset_peak()
    hwm_before = status('VmHWM')
    t0 = time.perf_counter()
    train()
    seconds = time.perf_counter() - t0
    hwm_after, rss_after = status('VmHWM'), status('VmRSS')
    accuracy = float((engine.predict(d['test_x']).argmax(1) == d['test_y']).mean())
    changed = [i for i, (a, b) in enumerate(zip(engine.weights, source)) if not np.array_equal(a, b)]
    forbidden = sorted(m for m in sys.modules if m.split('.')[0] in ('tensorflow', 'keras', 'torch', 'sklearn'))
    assert not forbidden, forbidden
    factor = 1 if sys.platform == 'darwin' else 1024
    result = dict(mode=args.mode, repeat=args.repeat, kind=kind, learning_rate=lr, epochs=EPOCHS, batch=BATCH,
                  train_rows=int(len(x)), updates=EPOCHS*int(np.ceil(len(x)/BATCH)), train_seconds=seconds,
                  rss_interpreter_bytes=rss_start, rss_after_imports_bytes=rss_imported,
                  rss_before_bytes=rss_before, rss_after_bytes=rss_after, hwm_reset=hwm_reset,
                  hwm_before_bytes=hwm_before, hwm_train_peak_bytes=hwm_after,
                  hwm_increment_bytes=None if hwm_after is None else hwm_after - hwm_before,
                  lifetime_maxrss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*factor,
                  test_accuracy=accuracy, changed_weight_arrays=changed, heavy_modules_loaded=forbidden,
                  numpy=np.__version__, python=platform.python_version(), machine=platform.machine(),
                  platform=platform.platform())
    Path(args.out).write_text(json.dumps(result, indent=2))


def run(args):
    import numpy as np
    if args.out.exists():
        raise SystemExit('Fresh output directory required')
    args.out.mkdir(parents=True)
    rows = []
    for mode in MODES:
        for repeat in range(args.repeats):
            path = args.out/f'{mode}_r{repeat}.json'
            subprocess.run([sys.executable, '-I', str(Path(__file__)), 'worker', '--mode', mode, '--repeat', str(repeat),
                            '--out', str(path), '--payload', str(args.payload)], check=True)
            rows.append(json.loads(path.read_text()))
    summary = []
    for mode in MODES:
        g = [r for r in rows if r['mode'] == mode]
        rec = dict(mode=mode, repeats=len(g), test_accuracy=g[0]['test_accuracy'])
        for k in ('rss_interpreter_bytes', 'rss_after_imports_bytes', 'rss_before_bytes', 'hwm_train_peak_bytes',
                  'hwm_increment_bytes', 'lifetime_maxrss_bytes', 'train_seconds'):
            v = np.array([r[k] for r in g], dtype=float)
            rec[k+'_mean'], rec[k+'_sd'] = float(v.mean()), float(v.std(ddof=1))
        summary.append(rec)
        print(mode, 'process peak MiB', round(rec['lifetime_maxrss_bytes_mean']/2**20, 2), 'train incr MiB',
              round(rec['hwm_increment_bytes_mean']/2**20, 2), 'sec', round(rec['train_seconds_mean'], 2),
              'acc', rec['test_accuracy'], flush=True)
    (args.out/'results.json').write_text(json.dumps(dict(
        date=time.strftime('%Y-%m-%d'), payload_sha256=hashlib.sha256(Path(args.payload).read_bytes()).hexdigest(),
        epochs=EPOCHS, batch=BATCH, learning_rate=LEARNING_RATE, physical_raspberry_pi=False,
        note='Fresh process per row; NumPy and SciPy only, TensorFlow never imported (asserted).',
        rows=rows, summary=summary), indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['export', 'run', 'worker'])
    p.add_argument('--out', type=Path, default=ROOT/'runs/edge_numpy_only_v1/results')
    p.add_argument('--payload', type=Path, default=PAYLOAD)
    p.add_argument('--mode', choices=MODES); p.add_argument('--repeat', type=int, default=0)
    p.add_argument('--repeats', type=int, default=3)
    args = p.parse_args()
    {'export': export, 'run': lambda: run(args), 'worker': lambda: worker(args)}[args.action]()


if __name__ == '__main__':
    main()
