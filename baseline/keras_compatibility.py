"""Explicit Keras training semantics, kept separate from historical CE runs.

Keras 2.9 caches pre-softmax logits and its binary_crossentropy consumes
those as *sigmoid* logits. Thus plain BCE on probabilities equals CE for
two classes, but this Keras execution path does not. Authors' code/version
is unavailable, so this is a documented compatibility hypothesis.
Sources: keras v2.9.0 keras/backend.py binary_crossentropy; activations.py
softmax; https://keras.io/2/api/optimizers/adam/ (epsilon hat).
"""
import math

import torch
from torch.nn import functional as F


def training_loss(logits, labels, mode):
    if mode == 'ce':
        return F.cross_entropy(logits, labels)
    if mode == 'keras-bce':
        return F.binary_cross_entropy_with_logits(
            logits, F.one_hot(labels, 2).to(logits.dtype))
    raise ValueError(mode)


class KerasAdam(torch.optim.Optimizer):
    """Dense, no-weight-decay Adam with epsilon outside uncorrected sqrt(v).

    No optimizer state is shared between source training and adaptation.
    This is a formula-compatible implementation, not bitwise TF emulation.
    """
    def __init__(self, parameters, lr=.001, betas=(.9, .999), eps=1e-7):
        super().__init__(parameters, dict(lr=lr, betas=betas, eps=eps))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            b1, b2 = group['betas']
            for parameter in group['params']:
                if parameter.grad is None:
                    continue
                gradient = parameter.grad
                if gradient.is_sparse:
                    raise RuntimeError('Dense gradients required')
                state = self.state[parameter]
                if not state:
                    state.update(step=0, m=torch.zeros_like(parameter), v=torch.zeros_like(parameter))
                state['step'] += 1
                state['m'].mul_(b1).add_(gradient, alpha=1 - b1)
                state['v'].mul_(b2).addcmul_(gradient, gradient, value=1 - b2)
                alpha = group['lr'] * math.sqrt(1 - b2 ** state['step']) / (1 - b1 ** state['step'])
                parameter.addcdiv_(state['m'], state['v'].sqrt().add_(group['eps']), value=-alpha)
        return loss
