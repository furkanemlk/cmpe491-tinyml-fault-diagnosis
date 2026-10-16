"""Bağımsız son kontrol. novelty/ altındaki hiçbir kodu kullanmaz.

Yalnızca test edilen modeli (baseline/paper_baseline.py: PaperCNN, train, STRATEGIES)
içe aktarır. Bölmeleri, kalibrasyon penceresini, metrikleri ve özetleri ayrı yazılmış
kodla yeniden hesaplar ve raporlanan sayılarla karşılaştırır.

Kontroller:
  C1  Veri: IMS sırası kronolojik mi, etiketler MAD > 0,06 ile tutarlı mı, sınıf sayıları
  C2  Bölmeler: boyutlar, sınıf dengesi, kesişmezlik, baseline bölmesiyle aynılık
  C3  Kalibrasyon: ilk 24 saat, doğrulama/testle kesişmiyor, hiç arızalı pencere yok
  C4  İnce ayar örnekleri: eğitim bölmesinden, testle kesişmiyor, dengeli
  C5  Grafikteki 12 sayı (normalization_check.json) yeniden hesaplanıyor
  C6  summary.json'daki ana sayılar yeniden hesaplanıyor
  Ek  Uyarlamasız sonuçlar (makalenin %75,55'i ile kıyas) ve zamana göre bölme

Çalıştırma: .venv/bin/python novelty/verify_results.py
"""
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "baseline"))
import paper_baseline as pb  # noqa: E402  yalnızca test edilen model ve eğitim döngüsü

REPORT = ROOT / "reports/novelty_v1"
SEEDS = [11, 22, 33, 44, 55, 66, 77, 88, 99, 110]
DAY_BINS = [0, 30, 35, 38, 40, 45]
checks, failures = [], []


def check(name, ok, detail=""):
    checks.append({"check": name, "ok": bool(ok), "detail": detail})
    if not ok:
        failures.append(name)


def my_split(y, seed, cap=None):
    """Bölme algoritmasının bağımsız yazımı (pb.balanced_split ile aynı olmalı)."""
    rng = np.random.default_rng(seed)
    counts = np.bincount(y, minlength=2)
    n = int(counts.min()) if cap is None else min(int(counts.min()), cap)
    chosen = np.concatenate([rng.choice(np.where(y == c)[0], n, replace=False) for c in (0, 1)])
    a, rest = train_test_split(chosen, test_size=0.5, stratify=y[chosen], random_state=seed)
    b, c = train_test_split(rest, test_size=0.6, stratify=y[rest], random_state=seed)
    return a, b, c


def confusion(model, x, y):
    model.eval()
    with torch.no_grad():
        pred = model(torch.tensor(x, dtype=torch.float32)).argmax(1).numpy()
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    return {"acc": 100 * (tp + tn) / len(y), "detection": 100 * tp / (tp + fn),
            "false_alarm": 100 * fp / (fp + tn), "n_test": len(y)}


def finetune(state, x, y, seed):
    m = pb.PaperCNN(); m.load_state_dict(state)
    pb.freeze_except(m, pb.STRATEGIES["Conv W+B"])
    torch.manual_seed(seed + 200)
    pb.train(m, torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.long), epochs=100)
    return m


def frozen(state):
    m = pb.PaperCNN(); m.load_state_dict(state)
    return m


def main():
    d = dict(np.load(ROOT / "data/processed/cwru_ims.npz"))
    sx, sy, tx, ty = d["source_x"], d["source_y"], d["target_x"], d["target_y"]
    times = [datetime.strptime(s.split("/")[2], "%Y.%m.%d.%H.%M.%S") for s in d["target_ids"]]
    t0 = times[0]

    # C1 veri
    check("C1 IMS pencereleri kronolojik", all(a < b for a, b in zip(times, times[1:])))
    check("C1 IMS etiketi = (MAD > 0,06)", np.array_equal(ty, (tx[:, 2] > 0.06).astype(int)))
    check("C1 sınıf sayıları", np.bincount(ty).tolist() == [5967, 357] and np.bincount(sy).tolist() == [84, 564],
          f"IMS {np.bincount(ty).tolist()}, CWRU {np.bincount(sy).tolist()}")
    first24 = np.array([t < t0 + timedelta(hours=24) for t in times])

    names = ["kaynak", "hedef_veri", "srk"]
    res = {pc: {n: [] for n in names} for pc in (10, 150)}
    notl = {n: [] for n in names}
    temporal = {lm: {pc: {n: [] for n in names} for pc in (10, 150)} for lm in ("mad", "time")}
    day = np.array([(t - t0).total_seconds() / 86400 for t in times])
    fa_by_day = {n: {"alarms": np.zeros(len(DAY_BINS) - 1, int), "windows": np.zeros(len(DAY_BINS) - 1, int)}
                 for n in names}
    cal_sizes = []

    def labels_for(mode):
        """mad: makaledeki etiket. time: ilk %80 sağlam, son %5 arızalı, arası kullanılmaz."""
        n_all = len(ty)
        if mode == "mad":
            return ty, np.ones(n_all, bool)
        lab = np.zeros(n_all, int); lab[n_all - int(.05 * n_all):] = 1
        valid = np.zeros(n_all, bool); valid[:int(.8 * n_all)] = True; valid[n_all - int(.05 * n_all):] = True
        return lab, valid

    for seed in SEEDS:
        pb.seed_all(seed)
        st, sv, se = my_split(sy, seed)
        tt, tv, te = my_split(ty, seed + 1000, cap=300)
        # C2 bölmeler
        ref = pb.balanced_split(ty, seed + 1000, cap=300)
        check(f"C2 seed {seed}: bölme baseline ile aynı",
              all(np.array_equal(a, b) for a, b in zip((tt, tv, te), ref)))
        check(f"C2 seed {seed}: boyut ve denge",
              (len(tt), len(tv), len(te)) == (300, 120, 180) and np.bincount(ty[te]).tolist() == [90, 90])
        check(f"C2 seed {seed}: kesişmezlik",
              not (set(tt) & set(te) or set(tv) & set(te) or set(tt) & set(tv)))

        sc_src = StandardScaler().fit(sx[st])
        model = pb.PaperCNN()
        pb.train(model, torch.tensor(sc_src.transform(sx[st]), dtype=torch.float32),
                 torch.tensor(sy[st], dtype=torch.long))
        state = {k: v.clone() for k, v in model.state_dict().items()}

        # C3 kalibrasyon
        held = np.zeros(len(ty), bool); held[tv] = True; held[te] = True
        cal = np.where(first24 & ~held)[0]
        cal_sizes.append(len(cal))
        check(f"C3 seed {seed}: kalibrasyon temiz",
              ty[cal].sum() == 0 and not held[cal].any() and all(times[i] < t0 + timedelta(hours=24) for i in cal),
              f"{len(cal)} pencere")

        scalers = {"kaynak": sc_src, "hedef_veri": StandardScaler().fit(tx[tt]), "srk": StandardScaler().fit(tx[cal])}
        for n, sc in scalers.items():
            notl[n].append(confusion(frozen(state), sc.transform(tx[te]), ty[te]))

        for pc in (10, 150):
            rng = np.random.default_rng(seed + 500)
            pick = np.concatenate([rng.permutation(np.where(ty[tt] == c)[0])[:pc] for c in (0, 1)])
            pick_global = tt[pick]
            # C4 ince ayar örnekleri
            check(f"C4 seed {seed} n={pc}: örnekler temiz",
                  set(pick_global) <= set(tt) and not set(pick_global) & set(te)
                  and np.bincount(ty[pick_global]).tolist() == [pc, pc])
            for n, sc in scalers.items():
                pb.seed_all(seed + 100)
                m = finetune(state, sc.transform(tx[pick_global]), ty[pick_global], seed)
                res[pc][n].append(confusion(m, sc.transform(tx[te]), ty[te]))

        # Ek: zamana göre bölme. İnce ayar örnekleri erken, test pencereleri geç dönemden.
        for label_mode in ("mad", "time"):
            lab, valid = labels_for(label_mode)
            healthy = np.where((lab == 0) & valid & ~first24)[0]
            faulty = np.where((lab == 1) & valid)[0]
            h_tr, h_te = healthy[: int(.6 * len(healthy))], healthy[int(.6 * len(healthy)):]
            f_tr, f_te = faulty[: len(faulty) // 2], faulty[len(faulty) // 2:]
            rng_t = np.random.default_rng(seed + 1000)
            test_t = np.concatenate([rng_t.choice(h_te, 90, replace=False), rng_t.choice(f_te, 90, replace=False)])
            norm_pool = np.concatenate([rng_t.choice(h_tr, 150, replace=False), rng_t.choice(f_tr, 150, replace=False)])
            sc_t = {"kaynak": sc_src, "hedef_veri": StandardScaler().fit(tx[norm_pool]),
                    "srk": StandardScaler().fit(tx[np.where(first24)[0]])}
            check(f"Ek seed {seed} {label_mode}: zaman bölmesi sıralı",
                  h_tr.max() < h_te.min() and f_tr.max() < f_te.min() and not first24[test_t].any())
            for pc in ((10, 150) if label_mode == "mad" else (10,)):
                rng = np.random.default_rng(seed + 500)
                pick = np.concatenate([rng.choice(h_tr, pc, replace=False), rng.choice(f_tr, pc, replace=False)])
                for n, sc in sc_t.items():
                    pb.seed_all(seed + 100)
                    m = finetune(state, sc.transform(tx[pick]), lab[pick], seed)
                    temporal[label_mode][pc][n].append(confusion(m, sc.transform(tx[test_t]), lab[test_t]))
                    if label_mode == "mad" and pc == 10:
                        m.eval()
                        with torch.no_grad():
                            pred = m(torch.tensor(sc.transform(tx[test_t[:90]]), dtype=torch.float32)).argmax(1).numpy()
                        fa_by_day[n]["alarms"] += np.histogram(day[test_t[:90]][pred == 1], DAY_BINS)[0]
                        fa_by_day[n]["windows"] += np.histogram(day[test_t[:90]], DAY_BINS)[0]

    def agg(rows):
        a = np.array([r["acc"] for r in rows])
        return {"acc": round(a.mean(), 2), "sd": round(a.std(ddof=1), 2),
                "detection": round(np.mean([r["detection"] for r in rows]), 2),
                "false_alarm": round(np.mean([r["false_alarm"] for r in rows]), 2)}

    summary = {"random_split": {pc: {n: agg(res[pc][n]) for n in names} for pc in (10, 150)},
               "no_adaptation": {n: agg(notl[n]) for n in names},
               "temporal_split": {pc: {n: agg(temporal["mad"][pc][n]) for n in names} for pc in (10, 150)},
               "temporal_split_time_labels": {10: {n: agg(temporal["time"][10][n]) for n in names}},
               "temporal_false_alarms_by_day_10pc": {
                   n: [{"days": f"{DAY_BINS[i]}-{DAY_BINS[i + 1]}", "alarms": int(fa_by_day[n]["alarms"][i]),
                        "healthy_windows": int(fa_by_day[n]["windows"][i]),
                        "rate": round(100 * fa_by_day[n]["alarms"][i] / max(1, fa_by_day[n]["windows"][i]), 1)}
                       for i in range(len(DAY_BINS) - 1)] for n in names},
               "first_fault_day": round(float(day[np.where(ty == 1)[0][0]]), 2),
               "calibration_windows_per_seed": cal_sizes}

    # C5 grafikteki sayılar
    chart = json.loads((REPORT / "normalization_check.json").read_text())
    key = {"kaynak": "1 Kaynak ölçekleyici (baseline uygulamamız)",
           "hedef_veri": "2 Hedef eğitim pencereleri (sağlam+arızalı)",
           "srk": "4 SRK: ilk 24 saat, sadece sağlam"}
    worst = 0.0
    for pc in (10, 150):
        for n in names:
            for m_new, m_old in (("acc", "acc"), ("sd", "sd"), ("detection", "detection"), ("false_alarm", "false_alarm")):
                worst = max(worst, abs(summary["random_split"][pc][n][m_new] - chart[str(pc)][key[n]][m_old]))
    check("C5 grafikteki 12 sayı bağımsız hesapla aynı (±0,06)", worst <= 0.06, f"en büyük fark {worst:.3f}")

    # C6 summary.json ana sayılar
    S = json.loads((REPORT / "summary.json").read_text())["ten_seeds_mad"]
    look = {(r["method"], r["per_class"]): r for r in S}
    pairs = [(("Conv W+B", 10), ("kaynak", 10)), (("Conv W+B", 150), ("kaynak", 150)),
             (("SRK + Conv W+B", 10), ("srk", 10)), (("SRK + Conv W+B", 150), ("srk", 150))]
    worst = max(abs(look[a]["acc"] - summary["random_split"][pc][n]["acc"]) for a, (n, pc) in pairs)
    check("C6 summary.json ana sayıları aynı (±0,06)", worst <= 0.06, f"en büyük fark {worst:.3f}")

    out = {"all_passed": not failures, "failures": failures, "n_checks": len(checks),
           "summary": summary, "checks": checks}
    (REPORT / "dogrulama.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"{len(checks)} kontrol, {len(failures)} başarısız: {failures}")
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
