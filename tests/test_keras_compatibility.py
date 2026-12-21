import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'baseline'))
from keras_compatibility import KerasAdam, training_loss
from reproduce import fit
from bearing_tl.model import PaperCNN, configure_updates


def test_cached_softmax_logits_bce_is_not_categorical_ce():
    logits = torch.tensor([[2., 1.], [.5, -.5]], requires_grad=True)
    labels = torch.tensor([0, 1])
    ce = training_loss(logits, labels, 'ce')
    bce = training_loss(logits, labels, 'keras-bce')
    probability_bce = torch.nn.functional.binary_cross_entropy(logits.softmax(1), torch.nn.functional.one_hot(labels, 2).float())
    assert torch.allclose(ce, probability_bce, atol=1e-6)
    assert not torch.allclose(ce, bce)
    gc = torch.autograd.grad(ce, logits, retain_graph=True)[0]
    gb = torch.autograd.grad(bce, logits)[0]
    assert not torch.allclose(gc, gb)


def test_keras_adam_matches_uncorrected_epsilon_formula_for_small_gradients():
    initial = np.array([.1, -.2], dtype=np.float64)
    p = torch.nn.Parameter(torch.tensor(initial))
    opt = KerasAdam([p])
    expected, m, v = initial.copy(), np.zeros(2), np.zeros(2)
    for t, g in enumerate((np.array([1e-9, -1e-7]), np.array([-2e-9, 3e-7])), 1):
        p.grad = torch.tensor(g)
        opt.step()
        m, v = .9*m + .1*g, .999*v + .001*g*g
        expected -= .001*np.sqrt(1-.999**t)/(1-.9**t)*m/(np.sqrt(v)+1e-7)
    assert np.allclose(p.detach().numpy(), expected, rtol=0, atol=1e-14)


def test_primary_fit_supports_keras_loss_and_optimizer_with_frozen_convolution():
    torch.manual_seed(8)
    model=configure_updates(PaperCNN(),'dense_wb')
    before={name:p.detach().clone() for name,p in model.named_parameters()}
    x=torch.randn(20,10)
    y=torch.tensor([0,1]*10)
    history,_=fit(model,x,y,(x,y),epochs=2,loss_mode='keras-bce',optimizer_mode='keras')
    assert len(history)==2 and np.isfinite(history[-1]['val_loss'])
    assert all(torch.equal(parameter,before[name]) for name,parameter in model.named_parameters() if not parameter.requires_grad)
    assert any(not torch.equal(parameter,before[name]) for name,parameter in model.named_parameters() if parameter.requires_grad)
