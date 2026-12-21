"""Training-memory profile of the 2498-parameter CNN on an ARM64 Linux guest.

Every configuration runs in a fresh process. Peak resident memory during the
training call is measured three ways: Linux VmHWM after resetting the peak
counter (/proc/self/clear_refs), memory_profiler sampling as in the original
paper's %memit usage, and lifetime ru_maxrss. The guest is an Apple-silicon
virtual machine, not a Raspberry Pi: memory is indicative, time is not comparable.
"""
import argparse
import json
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'novelty'), str(ROOT/'baseline'), str(ROOT/'src')]

TASKS = ('cwru20', 'ims300')
MODES = ('idle', 'keras_fit_conv_wb', 'keras_fit_dense_wb', 'tape_eager_conv_wb', 'tape_eager_conv_bias',
         'tf_function_conv_wb', 'tf_function_conv_bias', 'numpy_conv_wb', 'numpy_conv_bias',
         'numpy_conv_wb_micro16', 'numpy_conv_bias_micro16')
EPOCHS = 100
BATCH = 128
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


def machine():
    info = dict(platform=platform.platform(), machine=platform.machine(), python=platform.python_version(),
                cpus=os.cpu_count())
    try:
        for line in Path('/proc/meminfo').read_text().splitlines():
            if line.startswith('MemTotal'):
                info['mem_total_bytes'] = int(line.split()[1]) * 1024
        cpu = Path('/proc/cpuinfo').read_text()
        info['cpu_lines'] = sorted({l.strip() for l in cpu.splitlines() if l.split(':')[0].strip() in
                                    ('model name', 'CPU implementer', 'CPU part', 'Hardware', 'Model')})
        for p in ('/sys/devices/virtual/dmi/id/product_name', '/sys/devices/virtual/dmi/id/sys_vendor',
                  '/proc/device-tree/model', '/proc/device-tree/compatible'):
            if Path(p).exists():
                info[p] = Path(p).read_bytes().replace(b'\0', b' ').decode(errors='replace').strip()
    except OSError:
        pass
    return info


def load_task(task):
    import numpy as np
    if task == 'cwru20':
        from reference_robustness_components import robust_calibration
        from final_method import normalize
        demo = ROOT/'release/2026-11-03/demo'
        a = dict(np.load(demo/'adaptation.npz', allow_pickle=False))
        t = dict(np.load(demo/'test_features.npz', allow_pickle=False))
        e = dict(np.load(demo/'test_expected.npz', allow_pickle=False))
        c = robust_calibration(a['labeled_x'], a['reference_x'])
        return dict(x=normalize(a['labeled_x'], c), y=a['labeled_y'].astype(int),
                    test_x=normalize(t['x'], c), test_y=e['labels'].astype(int),
                    source=demo/'source.weights.h5', scaler='median/MAD on 24 reference rows')
    from sklearn.preprocessing import StandardScaler
    d = dict(np.load(ROOT/'data/processed/cwru_ims_paper_v2.npz', allow_pickle=False))
    folder = ROOT/'runs/strong_baseline_novelty_v1/ims_strong/seed_711'
    split = json.loads((folder/'splits.json').read_text())
    lookup = {v: i for i, v in enumerate(d['target_ids'])}
    train = np.asarray([lookup[v] for v in split['target_train_ids']])
    test = np.asarray([lookup[v] for v in split['target_test_ids']])
    scaler = StandardScaler().fit(d['target_x'][train])
    return dict(x=scaler.transform(d['target_x'][train]).astype('float32'), y=d['target_y'][train].astype(int),
                test_x=scaler.transform(d['target_x'][test]).astype('float32'), test_y=d['target_y'][test].astype(int),
                source=folder/'source.weights.h5', scaler='StandardScaler on the 300 target training rows')


def worker(args):
    import numpy as np
    t_import = time.perf_counter()
    import tensorflow as tf
    from tensorflow_audit import model, variables_for
    from fair_reference_components import balanced_weights
    import_seconds = time.perf_counter() - t_import
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.keras.utils.set_random_seed(711)
    data = load_task(args.task)
    x, y = data['x'], data['y']
    onehot = np.eye(2, dtype='float32')[y]
    weights = balanced_weights(y).astype('float32')
    net = model()
    net.load_weights(data['source'])
    source_weights = net.get_weights()
    net(x[:1], training=False)  # build graph once, outside the measured region
    kind = 'bias' if args.mode.endswith(('bias', 'bias_micro16')) else 'wb'
    lr = LEARNING_RATE[kind]
    steps_per_epoch = int(np.ceil(len(x)/BATCH))
    updates = EPOCHS*steps_per_epoch
    rng = np.random.default_rng(911)
    engine = None

    def train():
        nonlocal engine
        if args.mode == 'idle':
            for _ in range(EPOCHS):
                net(x[:BATCH], training=False)
            return
        if args.mode.startswith('keras_fit'):
            layers = ('conv1', 'conv2') if 'conv' in args.mode else ('fc1', 'fc2')
            for layer in net.layers:
                layer.trainable = layer.name in layers
            net.compile(optimizer=tf.keras.optimizers.Adam(lr, epsilon=1e-7),
                        loss=tf.keras.losses.BinaryCrossentropy())
            net.fit(x, onehot, sample_weight=weights, epochs=EPOCHS, batch_size=BATCH, shuffle=True, verbose=0)
            return
        if args.mode.startswith('tape_eager'):
            # Original authors' notebook pattern: eager loop over tf.data, tape watches
            # every trainable conv variable, gradient taken only for the chosen subset.
            for layer in net.layers:
                layer.trainable = layer.name in ('conv1', 'conv2')
            selected = variables_for(net, 'conv_' + kind)
            loss_fn = tf.keras.losses.BinaryCrossentropy()
            optimizer = tf.keras.optimizers.Adam(lr, epsilon=1e-7)
            dataset = tf.data.Dataset.from_tensor_slices((x, onehot, weights)).batch(BATCH)
            for _ in range(EPOCHS):
                for bx, by, bw in dataset:
                    with tf.GradientTape() as tape:
                        loss = loss_fn(by, net(bx, training=True), sample_weight=bw)
                    optimizer.apply_gradients(zip(tape.gradient(loss, selected), selected))
            return
        if args.mode.startswith('tf_function'):
            from bias_reference_study import fit_updates
            fit_updates(net, variables_for(net, 'conv_' + kind), x, y, updates, 911, lr)
            return
        from masked_bias_engine import MaskedAdam
        engine = MaskedAdam(source_weights, wb=(kind == 'wb'), lr=lr)
        micro = 16 if args.mode.endswith('micro16') else None
        for _ in range(EPOCHS):
            order = rng.permutation(len(x))
            for start in range(0, len(order), BATCH):
                pick = order[start:start + BATCH]
                drop = (rng.random((len(pick), 1, 16)) >= .2).astype(np.float32)/np.float32(.8)
                engine.step(x[pick], y[pick], drop, sample_weight=weights[pick], microbatch=micro)

    rss_before = status('VmRSS')
    hwm_reset = reset_peak()
    hwm_before = status('VmHWM')
    from memory_profiler import memory_usage
    t0 = time.perf_counter()
    samples = memory_usage((train,), interval=.005, timeout=None, max_iterations=1, include_children=False)
    seconds = time.perf_counter() - t0
    hwm_after = status('VmHWM')
    rss_after = status('VmRSS')
    if engine is not None:
        scores = engine.predict(data['test_x'])
        final = engine.weights
    else:
        scores = net(data['test_x'], training=False).numpy()
        final = net.get_weights()
    changed = [i for i, (a, b) in enumerate(zip(final, source_weights)) if not np.array_equal(a, b)]
    accuracy = float((scores.argmax(1) == data['test_y']).mean())
    factor = 1 if sys.platform == 'darwin' else 1024
    result = dict(task=args.task, mode=args.mode, repeat=args.repeat, kind=kind, learning_rate=lr, epochs=EPOCHS,
                  batch=BATCH, train_rows=int(len(x)), steps_per_epoch=steps_per_epoch, updates=updates,
                  train_seconds=seconds, seconds_per_update=seconds/max(updates, 1), import_seconds=import_seconds,
                  rss_before_bytes=rss_before, rss_after_bytes=rss_after,
                  hwm_reset_supported=hwm_reset, hwm_before_bytes=hwm_before, hwm_train_peak_bytes=hwm_after,
                  hwm_increment_bytes=None if hwm_after is None or rss_before is None else hwm_after - rss_before,
                  memory_profiler_peak_mib=float(max(samples)), memory_profiler_first_mib=float(samples[0]),
                  memory_profiler_increment_mib=float(max(samples) - samples[0]), memory_profiler_samples=len(samples),
                  lifetime_maxrss_bytes=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*factor),
                  test_accuracy=accuracy, test_rows=int(len(data['test_y'])), changed_weight_arrays=changed,
                  scaler=data['scaler'], tensorflow=tf.__version__, keras=tf.keras.__version__,
                  numpy=np.__version__, machine=machine())
    Path(args.out).write_text(json.dumps(result, indent=2))


def summarize(rows):
    import numpy as np
    out = []
    for task, mode in dict.fromkeys((r['task'], r['mode']) for r in rows):
        g = [r for r in rows if (r['task'], r['mode']) == (task, mode)]
        s = dict(task=task, mode=mode, repeats=len(g), kind=g[0]['kind'], train_rows=g[0]['train_rows'],
                 updates=g[0]['updates'], changed_weight_arrays=g[0]['changed_weight_arrays'])
        for k in ('hwm_train_peak_bytes', 'hwm_increment_bytes', 'memory_profiler_peak_mib',
                  'memory_profiler_increment_mib', 'lifetime_maxrss_bytes', 'rss_before_bytes',
                  'train_seconds', 'seconds_per_update', 'test_accuracy'):
            v = [r[k] for r in g if r[k] is not None]
            s[k + '_mean'] = float(np.mean(v)) if v else None
            s[k + '_sd'] = float(np.std(v, ddof=1)) if len(v) > 1 else None
        out.append(s)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=ROOT/'runs/edge_memory_v1')
    p.add_argument('--worker', choices=MODES)
    p.add_argument('--task', choices=TASKS, default='cwru20')
    p.add_argument('--repeat', type=int, default=0)
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--tasks', nargs='*', default=list(TASKS))
    p.add_argument('--modes', nargs='*', default=list(MODES))
    args = p.parse_args()
    if args.worker:
        args.mode = args.worker
        worker(args)
        return
    if args.out.exists():
        p.error('Fresh output directory required; earlier profiles are preserved')
    args.out.mkdir(parents=True)
    rows = []
    for task in args.tasks:
        for mode in args.modes:
            if mode.endswith('micro16') and task == 'cwru20':
                continue  # 20 rows form a single batch; micro-batching needs batch 128
            for repeat in range(args.repeats):
                path = args.out/f'{task}_{mode}_r{repeat}.json'
                with (args.out/f'{task}_{mode}_r{repeat}.log').open('w') as log:
                    subprocess.run([sys.executable, '-I', str(Path(__file__)), '--worker', mode, '--task', task,
                                    '--repeat', str(repeat), '--out', str(path)],
                                   stdout=log, stderr=subprocess.STDOUT, check=True, cwd=ROOT)
                rows.append(json.loads(path.read_text()))
                print('PROFILED', task, mode, repeat, round(rows[-1]['train_seconds'], 2), 's',
                      round((rows[-1]['hwm_train_peak_bytes'] or 0)/2**20, 1), 'MiB peak', flush=True)
    summary = summarize(rows)
    (args.out/'results.json').write_text(json.dumps(dict(
        date=time.strftime('%Y-%m-%d'), epochs=EPOCHS, batch=BATCH, learning_rate=LEARNING_RATE,
        machine=rows[0]['machine'], physical_raspberry_pi=False,
        note='Fresh process per row. Peak during training only (VmHWM reset) plus memory_profiler sampling '
             'comparable to the original paper\'s %memit. Virtual machine on Apple silicon: not device timing.',
        rows=rows, summary=summary), indent=2))
    for s in summary:
        print(s['task'], s['mode'], 'peak', round((s['hwm_train_peak_bytes_mean'] or 0)/2**20, 1), 'MiB',
              'incr', round((s['hwm_increment_bytes_mean'] or 0)/2**20, 2), 'MiB',
              'memit incr', round(s['memory_profiler_increment_mib_mean'] or 0, 2),
              'sec', round(s['train_seconds_mean'], 2), 'acc', round(s['test_accuracy_mean'], 4))


if __name__ == '__main__':
    main()
