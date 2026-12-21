"""Paired, fixed-schedule loss/optimizer audit. No accuracy-based stopping.

All four predefined variants are reported, including negative results.
Source: H=1797rpm, balanced, 100 epochs. Target: 150/class, W+B100/bias300.
Source and target StandardScalers fit their training partitions only.
"""
import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from bearing_tl.experiment import seed_all, make_splits, tensor_pair, metrics
from bearing_tl.model import PaperCNN, configure_updates
from reproduce import preprocessing, transform, scaler_record, sha256, adaptation_epochs, STRATEGIES, PAPER_WORKSTATION
from keras_compatibility import training_loss, KerasAdam

VARIANTS = (('ce', 'torch'), ('ce', 'keras'), ('keras-bce', 'torch'), ('keras-bce', 'keras'))
SEEDS = (511, 522, 533, 544, 555, 566, 577, 588, 599, 610)


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))


def fit(model, train, val, epochs, loss_mode, optimizer_mode):
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = KerasAdam(parameters) if optimizer_mode == 'keras' else torch.optim.Adam(parameters, lr=.001, eps=1e-7)
    x, y = train
    history = []
    for epoch in range(epochs):
        model.train()
        total = 0.
        for idx in torch.randperm(len(x)).split(128):
            optimizer.zero_grad(set_to_none=True)
            loss = training_loss(model(x[idx]), y[idx], loss_mode)
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite loss')
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(idx)
        model.eval()
        with torch.no_grad():
            vl = float(training_loss(model(val[0]), val[1], loss_mode))
        history.append(dict(epoch=epoch + 1, train_loss=total / len(x), val_loss=vl))
    return history


def export_fixture(out):
    seed_all(123)
    model = PaperCNN().eval()
    x = np.random.default_rng(71).normal(size=(20, 10)).astype('float32')
    y = np.array([0, 1] * 10)
    xt, yt = tensor_pair(x, y)
    weights = [model.conv1.weight.detach().numpy().transpose(2, 1, 0), model.conv1.bias.detach().numpy(),
               model.conv2.weight.detach().numpy().transpose(2, 1, 0), model.conv2.bias.detach().numpy(),
               model.fc1.weight.detach().numpy().T, model.fc1.bias.detach().numpy(),
               model.fc2.weight.detach().numpy().T, model.fc2.bias.detach().numpy()]
    result = dict(x=x, y=y, logits=model(xt).detach().numpy(), **{f'w{i}': w for i, w in enumerate(weights)})
    for mode in ('ce', 'keras-bce'):
        model.zero_grad(set_to_none=True)
        loss = training_loss(model(xt), yt, mode)
        loss.backward()
        result[mode + '_loss'] = np.array(float(loss.detach()))
        result[mode + '_fc2_gradient'] = model.fc2.weight.grad.numpy().T.copy()
    initial = np.array([.1, -.2, .3, -.4], dtype='float32')
    gradients = np.array([[1e-9, -1e-7, .001, -.2], [0., 2e-7, -.002, .1],
                          [-1e-8, -3e-7, .003, -.3]], dtype='float32')
    p = torch.nn.Parameter(torch.tensor(initial))
    opt = KerasAdam([p])
    for g in gradients:
        p.grad = torch.tensor(g)
        opt.step()
    result.update(adam_initial=initial, adam_gradients=gradients, adam_expected=p.detach().numpy())
    np.savez(out / 'parity_fixture.npz', **result)


def run(data, seed, loss_mode, optimizer_mode, directory):
    seed_all(seed)
    sx, sy, tx, ty = (data[k] for k in ('source_x', 'source_y', 'target_x', 'target_y'))
    st, sv, se = make_splits(sy, seed, cap=1600)
    tt, tv, te = make_splits(ty, seed + 1000, cap=300)
    scs, sct = preprocessing('domain-train', sx[st], tx[tt])
    source = PaperCNN()
    history = fit(source, tensor_pair(scs.transform(sx[st]), sy[st]),
                  tensor_pair(scs.transform(sx[sv]), sy[sv]), 100, loss_mode, optimizer_mode)
    state = copy.deepcopy(source.state_dict())
    directory.mkdir(parents=True)
    torch.save(state, directory / 'source.pt')
    splits = {domain + '_' + name + '_ids': data[domain + '_ids'][indices].tolist()
              for domain, groups in [('source', (st, sv, se)), ('target', (tt, tv, te))]
              for name, indices in zip(('train', 'val', 'test'), groups)}
    splits.update(source_scaler=scaler_record(scs), target_scaler=scaler_record(sct),
                  source_history=history, source_train_counts=np.bincount(sy[st]).tolist())
    write(directory / 'splits.json', splits)
    rows = []
    for strategy in STRATEGIES:
        seed_all(seed + 100)
        model = configure_updates(PaperCNN(), strategy)
        model.load_state_dict(state)
        torch.manual_seed(seed + 200)
        epochs = adaptation_epochs(strategy)
        scaler = scs if strategy == 'none' else sct
        train = tensor_pair(scaler.transform(tx[tt]), ty[tt])
        val = tensor_pair(scaler.transform(tx[tv]), ty[tv])
        hist = fit(model, train, val, epochs, loss_mode, optimizer_mode) if epochs else []
        validation, _ = metrics(model, *val)
        test, probabilities = metrics(model, *tensor_pair(scaler.transform(tx[te]), ty[te]))
        for name, value in model.named_parameters():
            if not value.requires_grad and not torch.equal(value, state[name]):
                raise AssertionError(f'Frozen parameter changed: {name}')
        row = dict(seed=seed, loss=loss_mode, optimizer=optimizer_mode, strategy=strategy, epochs=epochs,
                   validation=validation, test=test, test_labels=ty[te].tolist(),
                   test_probabilities=probabilities.tolist(), history=hist)
        write(directory / f'{strategy}.json', row)
        torch.save(model.state_dict(), directory / f'{strategy}.pt')
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data/processed/cwru_ims_paper_v2.npz')
    parser.add_argument('--out', type=Path, default=ROOT / 'runs/framework_audit_v1')
    parser.add_argument('--seeds', default=','.join(map(str, SEEDS)))
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Choose a fresh output path')
    args.out.mkdir(parents=True)
    data = dict(np.load(args.data, allow_pickle=False))
    seeds = [int(s) for s in args.seeds.split(',')]
    if len(set(seeds)) != len(seeds):
        parser.error('Repeated seeds')
    write(args.out / 'config.json', dict(data_path=str(args.data), data_sha256=sha256(args.data), seeds=seeds,
          variants=VARIANTS, selection='None: report every predeclared variant, fixed final epoch',
          h_policy='1797rpm', source_epochs=100, normalization='domain-train, train rows only',
          source_count_limitation='12 healthy windows available, 6 in training; not authors 1600/class',
          torch=torch.__version__, code_sha256={str(p.relative_to(ROOT)): sha256(p) for p in
              (Path(__file__), ROOT / 'baseline/keras_compatibility.py', ROOT / 'src/bearing_tl/model.py')}))
    export_fixture(args.out)
    rows = []
    for seed in seeds:
        for loss, opt in VARIANTS:
            new = run(data, seed, loss, opt, args.out / f'{loss}__{opt}' / f'seed_{seed}')
            rows += new
            print(f'{loss}/{opt} seed={seed}: ' + ', '.join(
                f"{r['strategy']}={100*r['test']['accuracy']:.2f}" for r in new), flush=True)
            write(args.out / 'rows.json', rows)
    summary = []
    for loss, opt in VARIANTS:
        for strategy in STRATEGIES:
            group = [r for r in rows if (r['loss'], r['optimizer'], r['strategy']) == (loss, opt, strategy)]
            values = np.array([r['test']['accuracy'] * 100 for r in group])
            summary.append(dict(loss=loss, optimizer=opt, strategy=strategy, runs=len(group),
                                accuracy_mean=float(values.mean()), accuracy_sd=float(values.std(ddof=1)) if len(group)>1 else 0.,
                                paper_workstation=PAPER_WORKSTATION[strategy]))
    write(args.out / 'summary.json', summary)


if __name__ == '__main__':
    main()
