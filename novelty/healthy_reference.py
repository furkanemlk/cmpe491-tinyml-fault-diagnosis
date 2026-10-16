"""CMPE491 — Novelty: Sağlam Referans Kalibrasyonu (SRK).

Fikir: Yeni makine kurulduğunda elimizde arızalı örnek yoktur, ama ilk
saatlerdeki çalışmanın sağlam olduğunu varsayabiliriz. Baseline, hedef veriyi
KAYNAK (CWRU) eğitim verisinden öğrenilen ölçekleyiciyle normalize eder.
SRK bunun yerine her özelliği YENİ MAKİNENİN kendi sağlam referansına göre ölçekler:

    z = (x − μ_hedef,sağlam) / σ_hedef,sağlam      (μ, σ: kurulumdan sonraki ilk 24 saat)

Böylece "bu makine için normal" seviye her makinede aynı yere oturur; sensör
kazancı, montaj ve yük farkları arıza sanılmaz. Ardından makalenin
transfer öğrenmesi (Conv W+B vb.) aynen uygulanır.

Hedeften arıza örneği gerekmez; referans kalibrasyondan sonra sabit tutulur
(sürekli güncellenirse yavaş gelişen bozulma referansa karışabilir).
Kalibrasyon verisi doğrulama/test pencerelerinden ayrıdır.

Alternatif varyant (SRK-eşleme): hedefin sağlam dağılımını kaynağın sağlam
dağılımına eşleyip kaynak ölçekleyiciyi korur. Doğrulama setinde daha kötü
çıktığı için ana yöntem seçilmedi; karşılaştırma için raporlanır.

Cihazda maliyet: SRK, ölçekleyicinin 20 sabitini değiştirir; çıkarım maliyeti
baseline ile aynıdır. Kalibrasyon istatistikleri akış halinde (Welford)
hesaplanabilir. Bu, toplam sistem belleği iddiası değildir.

Bu dosya baseline/paper_baseline.py'deki kodu AYNEN kullanır; aynı bölmeler,
aynı seed'ler, aynı kaynak model. Tek fark, hedef girdisine uygulanan SRK.

Çalıştırma (proje klasöründe):
    .venv/bin/python novelty/healthy_reference.py
"""
import argparse
import csv
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch
from scipy.stats import wilcoxon
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "baseline"))
import paper_baseline as pb  # noqa: E402  (makalenin yöntemi, değiştirilmeden)

EPS = 1e-8
FINETUNE = ["Dense W+B", "Conv W+B", "Dense bias", "Conv bias"]


# ---------------------------------------------------------------------------
# NOVELTY: sağlam referans kalibrasyonu
# ---------------------------------------------------------------------------
class HealthyReferenceCalibration:
    """Hedefin sağlam istatistiklerini kaynağın sağlam istatistiklerine eşler."""

    def __init__(self, source_healthy_features):
        self.mu_s = source_healthy_features.mean(0)
        self.sd_s = source_healthy_features.std(0)

    def fit(self, target_healthy_features):
        # Cihazda Welford ile akış halinde hesaplanabilir; pencere saklamaya gerek yok.
        self.mu_t = target_healthy_features.mean(0)
        self.sd_t = target_healthy_features.std(0)
        return self

    def transform(self, x):
        return self.mu_s + self.sd_s / np.maximum(self.sd_t, EPS) * (x - self.mu_t)


# ---------------------------------------------------------------------------
# Yardımcılar
# ---------------------------------------------------------------------------
def scores(model, x, y):
    model.eval()
    with torch.no_grad():
        pred = model(torch.tensor(x, dtype=torch.float32)).argmax(1).numpy()
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"acc": (tp + tn) / len(y),
            "f1": 2 * tp / max(1, 2 * tp + fp + fn),
            "detection": tp / max(1, tp + fn),        # arıza yakalama oranı (recall)
            "false_alarm": fp / max(1, fp + tn)}      # sağlamı arızalı sanma oranı


def target_labels(data, mode):
    """mad: makaledeki MAD > 0,06 etiketi (MAD aynı zamanda girdi).
    time: girdiden bağımsız zaman etiketi — ilk %80 sağlam, son %5 arızalı, arası atılır."""
    n = len(data["target_y"])
    if mode == "mad":
        return np.arange(n), data["target_y"]
    healthy = np.arange(int(.8 * n))
    faulty = np.arange(n - int(.05 * n), n)
    pool = np.concatenate([healthy, faulty])
    return pool, (pool >= n - int(.05 * n)).astype(np.int64)


def ims_times(data):
    return [datetime.strptime(i.split("/")[2], "%Y.%m.%d.%H.%M.%S") for i in data["target_ids"]]


def run_seed(data, seed, label_mode, calib_hours_list, per_class_list):
    """Bir seed için baseline ve SRK sonuçları. Baseline adımları paper_baseline.run ile aynıdır."""
    sx, sy = data["source_x"], data["source_y"]
    pool, py = target_labels(data, label_mode)
    tx = data["target_x"][pool]
    times = ims_times(data)

    # --- Kaynak model: paper_baseline.run ile birebir aynı sıra ---
    pb.seed_all(seed)
    st, _, se = pb.balanced_split(sy, seed)
    tt, tv, te = pb.balanced_split(py, seed + 1000, cap=300)
    scaler = StandardScaler().fit(sx[st])
    source = pb.PaperCNN()
    pb.train(source, *pb.to_tensor(scaler.transform(sx[st]), sy[st]))
    source_state = {k: v.clone() for k, v in source.state_dict().items()}

    # --- Kalibrasyon penceresi: kurulumdan sonraki ilk N saat, doğrulama/testten ayrı ---
    held_out = set(pool[np.concatenate([tv, te])].tolist())
    start = times[0]

    def calibration_windows(hours):
        idx = [i for i, t in enumerate(times) if t < start + timedelta(hours=hours) and i not in held_out]
        assert data["target_y"][idx].sum() == 0, "kalibrasyon döneminde arızalı pencere olmamalı"
        return data["target_x"][idx]

    src_healthy = sx[st][sy[st] == 0]
    rows = []

    def add(setting, method, per_class, hours, model, f):
        val = scores(model, f(tx[tv]), py[tv])
        rows.append({"seed": seed, "labels": label_mode, "setting": setting, "method": method,
                     "per_class": per_class, "calib_hours": hours,
                     **scores(model, f(tx[te]), py[te]), "val_acc": val["acc"]})

    def model_from_source():
        m = pb.PaperCNN()
        m.load_state_dict(source_state)
        return m

    for hours in calib_hours_list:
        cal = calibration_windows(hours)
        # ANA YÖNTEM (SRK): ölçekleyiciyi yeni makinenin ilk N saatlik sağlam verisiyle kur.
        srk_std = StandardScaler().fit(cal)
        # Alternatif varyant: hedefin sağlam dağılımını kaynağın sağlam dağılımına eşle.
        mapping = HealthyReferenceCalibration(src_healthy).fit(cal)
        inputs = {"Baseline": lambda x: scaler.transform(x),
                  "SRK": lambda x: srk_std.transform(x),                       # ANA YÖNTEM
                  "SRK-eşleme": lambda x: scaler.transform(mapping.transform(x))}  # alternatif varyant

        # Ayar A: hedeften HİÇ arıza örneği yok, ince ayar yok.
        for name, f in inputs.items():
            if name == "Baseline" and hours != calib_hours_list[0]:
                continue
            m = model_from_source(); pb.freeze_except(m, [])
            add("A_arizasiz", "Uyarlama yok" if name == "Baseline" else name, 0, hours, m, f)

        # Ayar B: makalenin protokolü — sınıf başına birkaç etiketli hedef penceresi + ince ayar.
        for per_class in per_class_list:
            for name in ("Baseline", "SRK", "SRK-eşleme"):
                if name == "Baseline" and hours != calib_hours_list[0]:
                    continue
                f = inputs[name]
                tr_x, tr_y = f(tx[tt]), py[tt]
                for strategy in FINETUNE:
                    pb.seed_all(seed + 100)
                    rng = np.random.default_rng(seed + 500)
                    cap = min(per_class, int(np.bincount(tr_y).min()))
                    pick = np.concatenate([rng.permutation(np.flatnonzero(tr_y == c))[:cap] for c in (0, 1)])
                    m = pb.PaperCNN(); m.load_state_dict(source_state)
                    pb.freeze_except(m, pb.STRATEGIES[strategy])
                    torch.manual_seed(seed + 200)
                    pb.train(m, *pb.to_tensor(tr_x[pick], tr_y[pick]), epochs=100)
                    label = strategy if name == "Baseline" else f"{name} + {strategy}"
                    add("B_az_etiketli", label, per_class, hours, m, f)
    return rows


def mean_sd(rows, key):
    v = np.array([r[key] for r in rows]) * 100
    return v.mean(), (v.std(ddof=1) if len(v) > 1 else 0.0)


def summarise(rows):
    groups = {}
    for r in rows:
        groups.setdefault((r["labels"], r["setting"], r["method"], r["per_class"], r["calib_hours"]), []).append(r)
    out = []
    for k, g in groups.items():
        rec = dict(zip(["labels", "setting", "method", "per_class", "calib_hours"], k))
        rec["n_seeds"] = len(g)
        for m in ("acc", "f1", "detection", "false_alarm", "val_acc"):
            rec[m], rec[m + "_sd"] = mean_sd(g, m)
        out.append(rec)
    return out


def paired(rows, a, b, setting, per_class, hours, labels="mad"):
    def get(method, h):
        return {r["seed"]: r["acc"] for r in rows if r["method"] == method and r["setting"] == setting
                and r["per_class"] == per_class and r["labels"] == labels and r["calib_hours"] == h}
    base = get(a, MAIN_HOURS_FIRST); new = get(b, hours)
    seeds = sorted(set(base) & set(new))
    d = np.array([new[s] - base[s] for s in seeds]) * 100
    p = wilcoxon(d).pvalue if len(d) >= 6 and np.any(d != 0) else float("nan")
    return {"compare": f"{a} -> {b}", "per_class": per_class, "n_seeds": len(d),
            "mean_gain_pp": float(d.mean()), "sd_pp": float(d.std(ddof=1)),
            "min_gain_pp": float(d.min()), "wins": int((d > 0).sum()), "wilcoxon_p": float(p)}


MAIN_HOURS_FIRST = None


def main():
    global MAIN_HOURS_FIRST
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/processed/cwru_ims.npz"))
    ap.add_argument("--out", default=str(ROOT / "reports/novelty_v1"))
    ap.add_argument("--main-hours", type=float, default=24.0, help="kalibrasyon süresi (saat)")
    a = ap.parse_args()
    data = dict(np.load(a.data))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    MAIN_HOURS_FIRST = a.main_hours
    rows = []

    # 1) Ana karşılaştırma: baseline ile aynı 3 seed, 24 saat kalibrasyon.
    for s in (11, 22, 33):
        rows += run_seed(data, s, "mad", [a.main_hours], [10, 150])
    # 2) Kalibrasyon süresi: 5 saat ... 4 gün (aynı 3 seed).
    for s in (11, 22, 33):
        rows += [r for r in run_seed(data, s, "mad", [a.main_hours, 5, 12, 48, 96], [10])
                 if r["calib_hours"] != a.main_hours]
    # 3) Sağlamlık: 10 seed (eşleştirilmiş karşılaştırma).
    extra = [44, 55, 66, 77, 88, 99, 110]
    for s in extra:
        rows += run_seed(data, s, "mad", [a.main_hours], [10, 150])
    # 4) Girdiden bağımsız zaman etiketleri, 10 seed.
    for s in (11, 22, 33, *extra):
        rows += run_seed(data, s, "time", [a.main_hours], [10, 150])

    with open(out / "observed_results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    main3 = [r for r in rows if r["seed"] in (11, 22, 33)]
    ten = rows
    summary = {
        "main_3_seeds": summarise([r for r in main3 if r["labels"] == "mad"]),
        "ten_seeds_mad": summarise([r for r in ten if r["labels"] == "mad" and r["calib_hours"] == a.main_hours]),
        "ten_seeds_time_labels": summarise([r for r in ten if r["labels"] == "time"]),
        "paired_ten_seeds": [
            paired(rows, "Uyarlama yok", "SRK", "A_arizasiz", 0, a.main_hours),
            paired(rows, "Conv W+B", "SRK + Conv W+B", "B_az_etiketli", 10, a.main_hours),
            paired(rows, "Conv W+B", "SRK + Conv W+B", "B_az_etiketli", 150, a.main_hours),
            paired(rows, "Conv W+B", "SRK-eşleme + Conv W+B", "B_az_etiketli", 10, a.main_hours),
            {**paired(rows, "Uyarlama yok", "SRK", "A_arizasiz", 0, a.main_hours, "time"), "labels": "time"},
            {**paired(rows, "Conv W+B", "SRK + Conv W+B", "B_az_etiketli", 10, a.main_hours, "time"), "labels": "time"},
            {**paired(rows, "Conv W+B", "SRK + Conv W+B", "B_az_etiketli", 150, a.main_hours, "time"), "labels": "time"},
        ],
        "config": {"calibration_hours": a.main_hours, "epochs": 100, "eps": EPS,
                   "time_labels": "ilk %80 sağlam, son %5 arızalı, arası dışarıda",
                   "calibration": "IMS kaydının ilk N saati; doğrulama/test pencereleri hariç; referans sabit"},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary["paired_ten_seeds"], indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
