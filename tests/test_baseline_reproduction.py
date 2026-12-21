import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'baseline'))
sys.path.insert(0, str(ROOT / 'scripts'))
from prepare_data import paper_source_rows
from reproduce import (adaptation_epochs, preprocessing, transform, fit, main,
                       audit_dataset, PAPER_PI, PAPER_WORKSTATION)
from bearing_tl.model import PaperCNN, configure_updates
from bearing_tl.experiment import seed_all, tensor_pair
from bearing_tl.features import FEATURE_NAMES


def test_paper_healthy_class_excludes_other_loads_without_duplicating_rows():
    rows = [dict(id=f'{label}-{load}', y=label, load=load)
            for label in (0, 1) for load in range(4)]
    result = paper_source_rows(rows)
    assert [r['id'] for r in result] == ['0-0', '1-0', '1-1', '1-2', '1-3']
    assert paper_source_rows(rows, 'all-loads') == rows


def test_bias_schedule_is_300_not_the_previous_100_default():
    assert [adaptation_epochs(s) for s in PAPER_PI] == [0, 100, 100, 300, 300]
    assert PAPER_PI['conv_bias'] == 79.44
    assert PAPER_WORKSTATION['conv_bias'] == 82.77


def test_scalers_use_only_the_actual_adaptation_subset():
    source = np.array([[0., 1.], [2., 3.]])
    target_train = np.array([[10., 20.], [30., 40.]])
    source_scaler, target_scaler = preprocessing('domain-train', source, target_train)
    assert np.allclose(source_scaler.mean_, [1., 2.])
    assert np.allclose(target_scaler.mean_, [20., 30.])
    before = target_scaler.mean_.copy()
    transform(target_scaler, np.full((5, 2), 1e9))  # held-out extremes must not refit
    assert np.array_equal(before, target_scaler.mean_)
    a, b = preprocessing('source-train', source, target_train)
    assert a is b
    a, b = preprocessing('none', source, target_train)
    assert a is None and b is None
    assert np.array_equal(transform(a, source), source)


@pytest.mark.parametrize('strategy', ['dense_wb', 'conv_wb', 'dense_bias', 'conv_bias'])
def test_training_updates_only_declared_parameters(strategy):
    seed_all(42)
    model = configure_updates(PaperCNN(), strategy)
    before = copy.deepcopy(model.state_dict())
    x, y = tensor_pair(np.random.default_rng(8).normal(size=(20, 10)), np.array([0, 1] * 10))
    hist, _ = fit(model, x, y, (x, y), epochs=2)
    assert len(hist) == 2 and np.isfinite(hist[-1]['val_loss'])
    changed = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            assert torch.equal(parameter, before[name])
        else:
            changed.append(not torch.equal(parameter, before[name]))
    assert any(changed)


def test_count_gate_prevents_claiming_reproduction_with_twelve_windows(tmp_path):
    features = np.ones((24, 10))
    labels = np.array([0] * 12 + [1] * 12)
    data = dict(source_x=features, source_y=labels,
                source_ids=np.array([f'CWRU/97.mat/DE/{i}' for i in range(24)]),
                target_x=features.copy(), target_y=labels, feature_names=np.array(FEATURE_NAMES),
                target_ids=np.array([f'IMS/test3/time{i}/channel3' for i in range(24)]))
    data['target_x'][:12, 2] = 0.01
    metadata = dict(target='ims', cwru_window=20000, cwru_healthy_policy='1797rpm')
    audit = audit_dataset(data, metadata)
    assert audit['source_selected_per_class'] == 12 and not audit['counts_match_paper']
    path = tmp_path / 'small.npz'
    np.savez(path, **data)
    path.with_suffix('.json').write_text(json.dumps(metadata))
    out = tmp_path / 'output'
    with pytest.raises(SystemExit) as stopped:
        main(['--data', str(path), '--out', str(out), '--require-paper-counts'])
    assert stopped.value.code == 2 and not out.exists()


def test_legacy_all_loads_dataset_cannot_silently_enter_paper_run():
    d = dict(source_x=np.zeros((20, 10)), source_y=np.array([0, 1] * 10),
             source_ids=np.array([str(i) for i in range(20)]),
             target_x=np.zeros((20, 10)), target_y=np.array([0, 1] * 10),
             target_ids=np.array([str(i) for i in range(20)]), feature_names=np.array(FEATURE_NAMES))
    with pytest.raises(ValueError, match='1797rpm'):
        audit_dataset(d, dict(target='ims', cwru_window=20000))
