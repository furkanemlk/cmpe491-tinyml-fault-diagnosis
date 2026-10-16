"""Table 4 model, expressed in PyTorch. Parameters: 128+1552+784+34=2498.

The original uses Keras channels-last Flatten; transpose before flattening
preserves that order. Forward returns logits; softmax is applied for predictions.
"""
import copy
import torch
from torch import nn
from torch.nn import functional as F


class PaperCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(1, 32, kernel_size=3)
        self.conv2 = nn.Conv1d(32, 16, kernel_size=3)
        self.dropout = nn.Dropout1d(0.2)
        self.fc1 = nn.Linear(48, 16)
        self.fc2 = nn.Linear(16, 2)
        # Keras defaults: Glorot uniform kernels and zero biases.
        for layer in (self.conv1, self.conv2, self.fc1, self.fc2):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        x = F.relu(self.conv1(x.unsqueeze(1)))
        x = F.relu(self.conv2(x))
        x = self.dropout(F.max_pool1d(x, 2))
        x = x.transpose(1, 2).flatten(1)
        return self.fc2(F.relu(self.fc1(x)))


def paper_loss(logits, labels):
    # BCE over a 2-class softmax and one-hot labels equals categorical CE.
    return F.cross_entropy(logits, labels)


class SelectedConv(nn.Module):
    """Only selected output-channel weights are optimizer parameters.

    Frozen weights remain buffers. All biases are trainable. index_copy forms
    the complete kernel during forward, so this is parameter-efficient, NOT
    a claim of sparse backward execution or guaranteed peak-RAM savings.
    """
    def __init__(self, source, indices):
        super().__init__()
        indices = torch.as_tensor(sorted(indices), dtype=torch.long)
        self.register_buffer("base_weight", source.weight.detach().clone())
        self.register_buffer("indices", indices)
        self.selected_weight = nn.Parameter(source.weight.detach()[indices].clone())
        self.bias = nn.Parameter(source.bias.detach().clone())

    def forward(self, x):
        weight = self.base_weight.index_copy(0, self.indices, self.selected_weight)
        return F.conv1d(x, weight, self.bias)


def configure_updates(model, strategy, indices=None):
    for p in model.parameters():
        p.requires_grad_(False)
    if strategy in ("selected", "random"):
        if indices is None:
            raise ValueError("Selected channels are required.")
        model.conv2 = SelectedConv(model.conv2, indices)
        model.conv1.bias.requires_grad_(True)
    else:
        names = {
            "none": [],
            "conv_wb": ["conv1.weight", "conv1.bias", "conv2.weight", "conv2.bias"],
            "dense_wb": ["fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias"],
            "conv_bias": ["conv1.bias", "conv2.bias"],
            "dense_bias": ["fc1.bias", "fc2.bias"],
        }
        if strategy not in names:
            raise ValueError(strategy)
        for name, p in model.named_parameters():
            p.requires_grad_(name in names[strategy])
    return model


def rank_channels(source, x_train, y_train, k=4):
    """Mean squared per-class training-loss gradients, grouped by conv2 channel.

    Uses adaptation TRAIN labels only. No validation/test labels, no test tuning.
    This is a heuristic candidate with prior art, not a verified novel algorithm.
    """
    if not 1 <= k <= 16:
        raise ValueError("k must be in [1, 16]")
    model = copy.deepcopy(source).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    model.conv2.weight.requires_grad_(True)
    score = torch.zeros(16)
    for label in (0, 1):
        mask = y_train == label
        if not mask.any():
            raise ValueError("Both classes required for ranking")
        gradient, = torch.autograd.grad(paper_loss(model(x_train[mask]), y_train[mask]),
                                       model.conv2.weight)
        score += gradient.detach().square().flatten(1).mean(1) / 2
    indices = torch.argsort(score, descending=True, stable=True)[:k].tolist()
    return indices, score.tolist()
