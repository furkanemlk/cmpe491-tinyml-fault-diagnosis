import copy
import numpy as np
import torch
from bearing_tl.features import extract_features, nonoverlap_windows
from bearing_tl.model import PaperCNN, configure_updates, rank_channels, paper_loss
from bearing_tl.experiment import make_splits, seed_all, train


def test_feature_definitions_match_paper_table_not_library_skew_defaults():
    x = np.array([0., 0., 0., 4.])
    f = extract_features(x)[0]
    assert np.isclose(f[0], 1)
    assert np.isclose(f[1], 0)
    assert np.isclose(f[2], 1.5)
    assert np.isclose(f[3], 3)
    assert np.isclose(f[4], np.sqrt(3))
    assert np.isclose(f[5], 7 / 3)  # Pearson kurtosis, not excess.
    assert np.isclose(f[6], np.sqrt(3))  # Pearson's second skew coefficient.
    assert np.allclose(f[7:], [2, 4, 2])
    assert np.isfinite(extract_features(np.zeros(20))).all()


def test_windows_do_not_overlap_or_pad_last_fragment():
    w = nonoverlap_windows(np.arange(13), 4)
    assert w.shape == (3, 4)
    assert len(np.unique(w)) == w.size
    assert w[-1, -1] == 11


def test_paper_architecture_and_update_counts():
    seed_all(1)
    m = PaperCNN()
    assert sum(p.numel() for p in m.parameters()) == 2498
    assert m(torch.randn(7, 10)).shape == (7, 2)
    for strategy, expected in [('none', 0), ('dense_wb', 818), ('conv_wb', 1680),
                               ('dense_bias', 18), ('conv_bias', 48), ('selected', 432)]:
        candidate = configure_updates(copy.deepcopy(m), strategy, [0, 2, 4, 6])
        assert sum(p.numel() for p in candidate.parameters() if p.requires_grad) == expected
        m.eval()
        candidate.eval()
        x = torch.randn(3, 10)
        assert torch.allclose(m(x), candidate(x), atol=1e-6)


def test_frozen_weights_remain_frozen_and_selected_weights_change():
    seed_all(2)
    model = PaperCNN()
    before = copy.deepcopy(model.state_dict())
    configure_updates(model, 'selected', [0, 2, 4, 6])
    train(model, torch.randn(20, 10), torch.tensor([0, 1] * 10), epochs=3)
    assert torch.equal(model.conv1.weight, before['conv1.weight'])
    assert torch.equal(model.fc1.weight, before['fc1.weight'])
    assert torch.equal(model.fc2.bias, before['fc2.bias'])
    assert torch.equal(model.conv2.base_weight, before['conv2.weight'])
    assert not torch.equal(model.conv2.selected_weight, before['conv2.weight'][[0, 2, 4, 6]])


def test_channel_ranking_is_deterministic_and_does_not_modify_source():
    seed_all(3)
    m = PaperCNN()
    state = copy.deepcopy(m.state_dict())
    x, y = torch.randn(20, 10), torch.tensor([0, 1] * 10)
    a, scores = rank_channels(m, x, y)
    b, _ = rank_channels(m, x, y)
    assert a == b and len(set(a)) == 4
    assert np.isfinite(scores).all()
    assert all(torch.equal(state[k], v) for k, v in m.state_dict().items())


def test_splits_disjoint_balanced_and_reproducible():
    labels = np.array([0] * 100 + [1] * 200)
    splits = make_splits(labels, 11)
    assert [len(s) for s in splits] == [100, 40, 60]
    assert len(set(np.concatenate(splits))) == 200
    for a, b in zip(splits, make_splits(labels, 11)):
        assert np.array_equal(a, b)
        assert np.bincount(labels[a]).tolist() == [len(a) // 2] * 2


def test_two_softmax_bce_matches_used_loss():
    logits = torch.tensor([[2., 1.], [-1., 1.]])
    labels = torch.tensor([0, 1])
    onehot = torch.nn.functional.one_hot(labels, 2).float()
    bce = torch.nn.functional.binary_cross_entropy(logits.softmax(1), onehot)
    assert torch.allclose(bce, paper_loss(logits, labels), atol=1e-6)
