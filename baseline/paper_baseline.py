"""CMPE491 — Baseline: Asutkar et al. (2023), ESWA 213, 119016.

"TinyML-enabled edge implementation of transfer learning framework for
domain generalization in machine fault diagnosis"

The paper's CNN and transfer strategies; the newer CLI is reproduce.py:
  1) 10 time-domain features (Table 1)
  2) 2.498 parametreli 1D-CNN (Tablo 4)
  3) Source (CWRU) training, transfer learning to the target (IMS)
  4) The paper's 5 cases: no adaptation, Dense W+B, Conv W+B, Dense bias, Conv bias

New defaults: H=1797 rpm, 100/300 epochs, 150 target samples/class,
10 seeds; StandardScaler (Section 3.1); its fit scope is an explicit implementation assumption.
CLI: Keras cached-logits BCE and epsilon-hat Adam compatibility.
The paper's 1600 source windows per class cannot be produced from the available data,
so the output is not presented as an exact repeat of Table 5.

The model/train/balanced_split API used by novelty v1 is kept.
The old run() only repeats the historical v1 experiment; the new CLI does not use it.

Run (from the project folder):
    .venv/bin/python baseline/paper_baseline.py
    .venv/bin/python baseline/paper_baseline.py --require-paper-counts
"""
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1) FEATURES - Table 1. Raw window -> 10 numbers.
#    (The prepared NPZ files were produced with this function in scripts/prepare_data.py.)
# ---------------------------------------------------------------------------
FEATURE_NAMES = ["mean", "median", "mad", "variance", "std", "kurtosis",
                 "skew", "crest_factor", "impulse_factor", "shape_factor"]


def extract_features(windows):
    """windows: (number of windows, samples per window). Returns: (number of windows, 10)."""
    x = np.asarray(windows, dtype=np.float64)
    mean, median = x.mean(1), np.median(x, axis=1)
    centered = x - mean[:, None]
    mad = np.abs(centered).mean(1)                    # ortalama mutlak sapma
    var = np.square(centered).mean(1)                 # population variance
    std = np.sqrt(var)
    rms = np.sqrt(np.square(x).mean(1))
    abs_mean = np.abs(x).mean(1)
    peak = np.abs(x).max(1)
    kurtosis = np.power(centered / std[:, None], 4).mean(1)   # Pearson (normal = 3)
    skew = 3 * (mean - median) / std                           # Pearson's second skewness coefficient
    return np.column_stack((mean, median, mad, var, std, kurtosis, skew,
                            peak / rms, peak / abs_mean, rms / abs_mean))


# ---------------------------------------------------------------------------
# 2) MODEL — Tablo 4. Conv1D(32,k3) -> Conv1D(16,k3) -> MaxPool(2) ->
#    SpatialDropout(0.2) -> Dense(16) -> Dense(2). Toplam 2.498 parametre.
# ---------------------------------------------------------------------------
class PaperCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(1, 32, kernel_size=3)    # 128 parametre
        self.conv2 = nn.Conv1d(32, 16, kernel_size=3)   # 1.552
        self.dropout = nn.Dropout1d(0.2)
        self.fc1 = nn.Linear(48, 16)                    # 784
        self.fc2 = nn.Linear(16, 2)                     # 34
        for layer in (self.conv1, self.conv2, self.fc1, self.fc2):
            nn.init.xavier_uniform_(layer.weight)       # Keras default
            nn.init.zeros_(layer.bias)

    def forward(self, x):                               # x: (batch, 10)
        x = F.relu(self.conv1(x.unsqueeze(1)))          # (batch, 32, 8)
        x = F.relu(self.conv2(x))                       # (batch, 16, 6)
        x = self.dropout(F.max_pool1d(x, 2))            # (batch, 16, 3)
        x = x.transpose(1, 2).flatten(1)                # Keras channels-last order
        return self.fc2(F.relu(self.fc1(x)))            # logit (softmax tahminde)


# ---------------------------------------------------------------------------
# 3) TRANSFER STRATEGIES - the cases in the paper. Everything else stays frozen.
# ---------------------------------------------------------------------------
STRATEGIES = {
    "No adaptation": [],
    "Dense W+B":    ["fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias"],
    "Conv W+B":     ["conv1.weight", "conv1.bias", "conv2.weight", "conv2.bias"],
    "Dense bias":   ["fc1.bias", "fc2.bias"],
    "Conv bias":    ["conv1.bias", "conv2.bias"],
}


def freeze_except(model, trainable):
    for name, p in model.named_parameters():
        p.requires_grad_(name in trainable)
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Training / evaluation. Adam lr=1e-3, batch 128 (Table 3).
# ---------------------------------------------------------------------------
def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)


def train(model, x, y, epochs=100, batch_size=128):
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=1e-3, eps=1e-7)   # Legacy Torch formula, not Keras epsilon-hat.
    for _ in range(epochs):
        model.train()
        for idx in torch.randperm(len(x)).split(batch_size):
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(model(x[idx]), y[idx]).backward()   # Historical CE; not Keras cached-logits BCE.
            opt.step()


def evaluate(model, x, y):
    model.eval()
    with torch.no_grad():
        pred = model(x).argmax(1).numpy()
    y = y.numpy()
    return {"acc": accuracy_score(y, pred), "f1": f1_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0)}


def to_tensor(x, y):
    return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.long)


def balanced_split(y, seed, cap=None):
    """Balance the classes, then split randomly into 50% train / 20% validation / 30% test."""
    rng = np.random.default_rng(seed)
    n = int(np.bincount(y).min()) if cap is None else min(int(np.bincount(y).min()), cap)
    sel = np.concatenate([rng.choice(np.flatnonzero(y == c), n, replace=False) for c in (0, 1)])
    tr, rest = train_test_split(sel, test_size=.5, stratify=y[sel], random_state=seed)
    va, te = train_test_split(rest, test_size=.6, stratify=y[rest], random_state=seed)
    return tr, va, te


# ---------------------------------------------------------------------------
# DENEY: CWRU (kaynak, H/OR) -> IMS test 3 kanal 3 (hedef, H/OR)
# ---------------------------------------------------------------------------
def run(data, seed, per_class, bias_epochs):
    """Legacy v1 experiment, retained for compatibility; not the corrected CLI."""
    sx, sy, tx, ty = data["source_x"], data["source_y"], data["target_x"], data["target_y"]

    # Source model: trained on CWRU only. The scaler is fitted on the source training data.
    seed_all(seed)
    st, _, se = balanced_split(sy, seed)
    tt, _, te = balanced_split(ty, seed + 1000, cap=300)       # IMS: at most 300 per class
    scaler = StandardScaler().fit(sx[st])
    source = PaperCNN()
    train(source, *to_tensor(scaler.transform(sx[st]), sy[st]))
    src_acc = evaluate(source, *to_tensor(scaler.transform(sx[se]), sy[se]))["acc"]
    source_state = {k: v.clone() for k, v in source.state_dict().items()}

    # Target training samples: `per_class` windows per class (0 = all).
    tr_x, tr_y = scaler.transform(tx[tt]), ty[tt]
    test = to_tensor(scaler.transform(tx[te]), ty[te])
    rows = {}
    for name, trainable in STRATEGIES.items():
        seed_all(seed + 100)
        rng = np.random.default_rng(seed + 500)
        cap = int(np.bincount(tr_y).min()) if not per_class else min(per_class, int(np.bincount(tr_y).min()))
        pick = np.concatenate([rng.permutation(np.flatnonzero(tr_y == c))[:cap] for c in (0, 1)])
        model = PaperCNN()
        model.load_state_dict(source_state)
        n_params = freeze_except(model, trainable)
        if trainable:
            torch.manual_seed(seed + 200)
            epochs = bias_epochs if "bias" in name else 100
            train(model, *to_tensor(tr_x[pick], tr_y[pick]), epochs=epochs)
        rows[name] = {**evaluate(model, *test), "params": n_params}
    return src_acc, rows


def main():
    from reproduce import main as reproduce_main
    reproduce_main()


if __name__ == "__main__":
    main()
