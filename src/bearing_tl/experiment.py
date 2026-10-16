"""Reproducible splits, training and local CPU measurements."""
import copy
import json
import os
from pathlib import Path
import random
import threading
import time
import numpy as np
import psutil
import torch
from sklearn.metrics import accuracy_score, f1_score, recall_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from .model import PaperCNN, paper_loss, configure_updates, rank_channels


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def balanced_indices(y, seed, cap=None):
    rng = np.random.default_rng(seed)
    counts = np.bincount(y, minlength=2)
    n = int(min(counts)) if cap is None else min(int(min(counts)), cap)
    if n < 10:
        raise ValueError(f"Too few independent windows per class: {n}")
    return np.concatenate([rng.choice(np.flatnonzero(y == c), n, replace=False) for c in (0, 1)])


def make_splits(y, seed, cap=None):
    selected = balanced_indices(y, seed, cap)
    train, rest = train_test_split(selected, test_size=.5, stratify=y[selected], random_state=seed)
    val, test = train_test_split(rest, test_size=.6, stratify=y[rest], random_state=seed)
    assert not (set(train) & set(val) or set(train) & set(test) or set(val) & set(test))
    return train, val, test


def tensor_pair(x, y):
    return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.long)


class RSSMonitor:
    """Sample total process RSS every 2 ms. Not tensor-only memory or Pi memory."""
    def __enter__(self):
        self.process = psutil.Process(os.getpid())
        self.before = self.peak = self.process.memory_info().rss
        self.stop = threading.Event()
        def sample():
            while not self.stop.wait(.002):
                self.peak = max(self.peak, self.process.memory_info().rss)
        self.thread = threading.Thread(target=sample, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.peak = max(self.peak, self.process.memory_info().rss)
        self.stop.set()
        self.thread.join()


def train(model, x, y, epochs=100, batch_size=128):
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=.001, eps=1e-7)
    history = []
    for _ in range(epochs):
        model.train()
        order = torch.randperm(len(x))
        total = 0.
        for idx in order.split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = paper_loss(model(x[idx]), y[idx])
            if not torch.isfinite(loss):
                raise FloatingPointError("Training loss became non-finite")
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)
        history.append(total / len(x))
    state_bytes = sum(v.numel() * v.element_size() for state in optimizer.state.values()
                      for v in state.values() if isinstance(v, torch.Tensor))
    return history, state_bytes


def metrics(model, x, y):
    model.eval()
    with torch.no_grad():
        probs = model(x).softmax(1).numpy()
    pred = probs.argmax(1)
    yt = y.numpy()
    return {"accuracy": float(accuracy_score(yt, pred)),
            "f1_fault": float(f1_score(yt, pred, zero_division=0)),
            "recall_fault": float(recall_score(yt, pred, zero_division=0)),
            "recall_healthy": float(recall_score(yt, pred, pos_label=0, zero_division=0)),
            "confusion_matrix": confusion_matrix(yt, pred, labels=[0, 1]).tolist()}, probs


def prepare_seed(data_path, out, seed):
    seed_all(seed)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with np.load(data_path, allow_pickle=False) as d:
        sx, sy, tx, ty = (d[k] for k in ['source_x', 'source_y', 'target_x', 'target_y'])
        st, sv, se = make_splits(sy, seed)
        tt, tv, te = make_splits(ty, seed + 1000, cap=300)
        # Fit ON SOURCE TRAIN ONLY, freeze across all methods and target subsets.
        scaler = StandardScaler().fit(sx[st])
        source_x, source_y = tensor_pair(scaler.transform(sx[st]), sy[st])
        model = PaperCNN()
        started = time.perf_counter()
        loss, _ = train(model, source_x, source_y)
        source_seconds = time.perf_counter() - started
        source_val, _ = metrics(model, *tensor_pair(scaler.transform(sx[sv]), sy[sv]))
        source_test, _ = metrics(model, *tensor_pair(scaler.transform(sx[se]), sy[se]))
        torch.save(model.state_dict(), out / 'source.pt')
        np.savez_compressed(out / 'target.npz',
                            train_x=scaler.transform(tx[tt]), train_y=ty[tt],
                            val_x=scaler.transform(tx[tv]), val_y=ty[tv],
                            test_x=scaler.transform(tx[te]), test_y=ty[te],
                            train_ids=d['target_ids'][tt], val_ids=d['target_ids'][tv], test_ids=d['target_ids'][te],
                            scaler_mean=scaler.mean_, scaler_scale=scaler.scale_)
        split_log = {"seed": seed, "source_train_ids": d['source_ids'][st].tolist(),
                     "source_val_ids": d['source_ids'][sv].tolist(), "source_test_ids": d['source_ids'][se].tolist(),
                     "target_train_ids": d['target_ids'][tt].tolist(),
                     "target_val_ids": d['target_ids'][tv].tolist(), "target_test_ids": d['target_ids'][te].tolist(),
                     "split_protocol": "Balanced subsampling without replacement; stratified random 50/20/30 windows.",
                     "source_seconds": source_seconds, "source_val": source_val,
                     "source_test": source_test, "source_loss": loss}
        (out / 'splits.json').write_text(json.dumps(split_log, indent=2))
        print(f"Source seed={seed}: n={len(st)}; test={source_test['accuracy']:.3f}", flush=True)


def run_worker(seed_dir, strategy, seed, samples_per_class, epochs, output):
    seed_all(seed + 100)
    seed_dir = Path(seed_dir)
    with np.load(seed_dir / 'target.npz', allow_pickle=False) as d:
        eligible = d['train_y']
        rng = np.random.default_rng(seed + 500)
        cap = min(int(np.bincount(eligible).min()), samples_per_class) if samples_per_class else int(np.bincount(eligible).min())
        chosen = np.concatenate([rng.permutation(np.flatnonzero(eligible == c))[:cap] for c in (0, 1)])
        x, y = tensor_pair(d['train_x'][chosen], eligible[chosen])
        val_x, val_y = tensor_pair(d['val_x'], d['val_y'])
        test_x, test_y = tensor_pair(d['test_x'], d['test_y'])
        test_ids, train_ids = d['test_ids'].tolist(), d['train_ids'][chosen].tolist()
    model = PaperCNN()
    model.load_state_dict(torch.load(seed_dir / 'source.pt', weights_only=True))
    # Initialize Adam's Python machinery consistently before sampled measurement.
    dummy = torch.nn.Parameter(torch.zeros(1))
    torch.optim.Adam([dummy], lr=.001)
    indices, scores, history = [], [], []
    rank_seconds = train_seconds = 0.
    state_bytes = 0
    started = time.perf_counter()
    with RSSMonitor() as ram:
        if strategy == 'selected':
            t = time.perf_counter()
            indices, scores = rank_channels(model, x, y, k=4)
            rank_seconds = time.perf_counter() - t
        elif strategy == 'random':
            indices = np.random.default_rng(seed + 800).choice(16, 4, replace=False).tolist()
        configure_updates(model, strategy, indices)
        params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        if strategy != 'none':
            # Reset RNG after ranking; all update strategies share shuffle/dropout RNG.
            torch.manual_seed(seed + 200)
            t = time.perf_counter()
            history, state_bytes = train(model, x, y, epochs)
            train_seconds = time.perf_counter() - t
    elapsed = time.perf_counter() - started
    validation, _ = metrics(model, val_x, val_y)
    test, probs = metrics(model, test_x, test_y)
    # Inference measured after warm-up, CPU only, batch 1. Not an ESP32 measurement.
    model.eval()
    with torch.no_grad():
        for _ in range(20): model(test_x[:1])
        t = time.perf_counter()
        for _ in range(200): model(test_x[:1])
        inference_ms = (time.perf_counter() - t) * 1000 / 200
    result = {"strategy": strategy, "seed": seed, "samples_per_class": cap,
              "epochs": epochs if strategy != 'none' else 0, "trainable_parameters": params,
              "selected_channels": sorted(indices), "channel_scores": scores,
              "selection_seconds": rank_seconds, "training_seconds": train_seconds,
              "total_adaptation_seconds": elapsed if strategy != 'none' else 0.,
              "process_rss_before_mib": ram.before / 2**20,
              "process_rss_peak_mib": ram.peak / 2**20,
              "process_rss_delta_mib": (ram.peak - ram.before) / 2**20,
              "adam_state_bytes": state_bytes, "trainable_parameter_bytes": params * 4,
              "cpu_inference_ms_batch1": inference_ms,
              "validation": validation, "test": test, "loss": history,
              "adaptation_train_ids": train_ids, "test_ids": test_ids,
              "test_labels": test_y.tolist(), "test_probabilities": probs.tolist(),
              "memory_note": "2ms-sampled total CPU process RSS, including framework. Isolated worker. Not Pi/ESP32 or paper profiler memory.",
              "selection_note": "Training-label gradient heuristic; not validated novelty. No hard RAM budget enforced."}
    Path(output).write_text(json.dumps(result, indent=2))
    torch.save(model.state_dict(), str(output).replace('.json', '.pt'))
    print(f"{strategy:12s} seed={seed} n/class={cap} acc={test['accuracy']:.3f} F1={test['f1_fault']:.3f} train={train_seconds:.2f}s", flush=True)
