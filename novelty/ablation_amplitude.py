"""Kontrol deneyi: kazanç sadece genlik özelliklerinden (MAD, varyans, std...) mi geliyor?

IMS etiketleri MAD eşiğinden türetildiği için önemli bir soru. Burada ölçeğe bağlı
5 özellik (mean, median, MAD, variance, std) ölçeklemeden sonra sabit 0'a çekilir;
model yalnızca boyutsuz 5 özelliği (kurtosis, skew, crest, impulse, shape) görür.
Kaynak model de aynı şekilde eğitilir. Her şey diğer açılardan healthy_reference.py ile aynıdır.

Çalıştırma: .venv/bin/python novelty/ablation_amplitude.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "baseline"))
sys.path.insert(0, str(ROOT / "novelty"))
import paper_baseline as pb  # noqa: E402
from healthy_reference import scores, target_labels, ims_times  # noqa: E402
from datetime import timedelta  # noqa: E402

AMPLITUDE = [0, 1, 2, 3, 4]


def mask(x):
    x = x.copy(); x[:, AMPLITUDE] = 0.0
    return x


def run(data, seed, label_mode, per_class=10, hours=24):
    sx, sy = data["source_x"], data["source_y"]
    pool, py = target_labels(data, label_mode)
    tx = data["target_x"][pool]
    times = ims_times(data)
    pb.seed_all(seed)
    st, _, _ = pb.balanced_split(sy, seed)
    tt, tv, te = pb.balanced_split(py, seed + 1000, cap=300)
    scaler = StandardScaler().fit(sx[st])
    source = pb.PaperCNN()
    pb.train(source, *pb.to_tensor(mask(scaler.transform(sx[st])), sy[st]))
    state = {k: v.clone() for k, v in source.state_dict().items()}
    held = set(pool[np.concatenate([tv, te])].tolist())
    cal = data["target_x"][[i for i, t in enumerate(times) if t < times[0] + timedelta(hours=hours) and i not in held]]
    srk = StandardScaler().fit(cal)
    out = {}
    for name, f in (("Conv W+B", lambda x: mask(scaler.transform(x))),
                    ("SRK + Conv W+B", lambda x: mask(srk.transform(x)))):
        tr_x, tr_y = f(tx[tt]), py[tt]
        pb.seed_all(seed + 100)
        rng = np.random.default_rng(seed + 500)
        pick = np.concatenate([rng.permutation(np.flatnonzero(tr_y == c))[:per_class] for c in (0, 1)])
        m = pb.PaperCNN(); m.load_state_dict(state)
        pb.freeze_except(m, pb.STRATEGIES["Conv W+B"])
        torch.manual_seed(seed + 200)
        pb.train(m, *pb.to_tensor(tr_x[pick], tr_y[pick]))
        out[name] = scores(m, f(tx[te]), py[te])
    return out


def main():
    data = dict(np.load(ROOT / "data/processed/cwru_ims.npz"))
    seeds = [11, 22, 33, 44, 55, 66, 77, 88, 99, 110]
    result = {}
    for label_mode in ("mad", "time"):
        rows = [run(data, s, label_mode) for s in seeds]
        result[label_mode] = {}
        for name in ("Conv W+B", "SRK + Conv W+B"):
            acc = np.array([r[name]["acc"] for r in rows]) * 100
            result[label_mode][name] = {"acc": acc.mean(), "acc_sd": acc.std(ddof=1),
                                        "detection": np.mean([r[name]["detection"] for r in rows]) * 100,
                                        "false_alarm": np.mean([r[name]["false_alarm"] for r in rows]) * 100}
        d = np.array([r["SRK + Conv W+B"]["acc"] - r["Conv W+B"]["acc"] for r in rows]) * 100
        result[label_mode]["gain_pp"] = d.mean(); result[label_mode]["wins"] = int((d > 0).sum())
    out = ROOT / "reports/novelty_v1/ablation_amplitude.json"
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps(result, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
