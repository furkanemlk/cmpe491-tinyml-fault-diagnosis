import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'baseline'))
from search_validation import source_splits, class_weights, select_validation, fit
from bearing_tl.experiment import seed_all
from bearing_tl.model import PaperCNN, configure_updates


def example_data():
    return dict(source_y=np.array([0] * 30 + [0] * 30 + [1] * 100),
                source_ids=np.array([f'CWRU/{file}.mat/DE/{i}'
                                     for file, n in [(97, 30), (98, 30), (135, 100)] for i in range(n)]))


def test_source_pool_selection_and_weighting_do_not_invent_examples():
    data = example_data()
    h0 = source_splits(data, 'h0-balanced', 11)
    weighted = source_splits(data, 'h0-weighted-all', 11)
    all_loads = source_splits(data, 'all-loads-balanced', 11)
    assert len(np.concatenate(h0)) == 60
    assert len(np.concatenate(weighted)) == 130
    assert len(np.concatenate(all_loads)) == 120
    for groups in [h0, weighted, all_loads]:
        joined = np.concatenate(groups)
        assert len(np.unique(joined)) == len(joined)
    for groups in [h0, weighted]:
        healthy = np.concatenate(groups)[data['source_y'][np.concatenate(groups)] == 0]
        assert all(i.startswith('CWRU/97.mat/') for i in data['source_ids'][healthy])


def test_inverse_frequency_weights_balance_total_class_contributions():
    y = torch.tensor([0, 1, 1, 1])
    weights = class_weights(y)
    assert torch.isclose(weights[y][y == 0].sum(), weights[y][y == 1].sum())
    assert torch.isclose(weights[y].mean(), torch.tensor(1.))


def test_candidate_selection_uses_validation_not_test_or_published_accuracy():
    candidates = [dict(config='near-paper', mean_validation_accuracy=.8, mean_validation_loss=.3,
                       test_accuracy=.99, gap_to_paper=.001),
                  dict(config='better-validation', mean_validation_accuracy=.9, mean_validation_loss=.2,
                       test_accuracy=.7, gap_to_paper=.29)]
    assert select_validation(candidates)['config'] == 'better-validation'


def test_checkpoint_states_are_independent_and_frozen_parameters_stay_fixed():
    seed_all(4)
    model = configure_updates(PaperCNN(), 'dense_wb')
    original_conv = model.conv1.weight.detach().clone()
    x = torch.randn(20, 10)
    y = torch.tensor([0, 1] * 10)
    snapshots = fit(model, (x, y), (x, y), (1, 3))
    assert torch.equal(model.conv1.weight, original_conv)
    assert snapshots[1]['state']['fc2.weight'].data_ptr() != snapshots[3]['state']['fc2.weight'].data_ptr()
    assert not torch.equal(snapshots[1]['state']['fc2.weight'], snapshots[3]['state']['fc2.weight'])
    assert all(0 <= r['validation']['accuracy'] <= 1 for r in snapshots.values())
