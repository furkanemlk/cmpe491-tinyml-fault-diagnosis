"""Kontrol: %70 -> %98 kazancı nereden geliyor? Normalizasyon seçeneklerinin karşılaştırması.

Makale, ölçekleyicinin (StandardScaler) hangi veriyle fit edildiğini yazmıyor.
Baseline uygulamamız ölçekleyiciyi YALNIZCA kaynak (CWRU) eğitim verisinde fit ediyor.
Burada aynı model ve ince ayarla farklı normalizasyon seçenekleri kıyaslanır:
  1) Kaynak ölçekleyici (baseline uygulamamız)
  2) Hedef eğitim pencereleriyle fit (sağlam + arızalı, etiket gerekmez ama arızalı pencere gerekir)
  3) Hedefin dengeli 600 penceresinin tamamıyla fit (test dahil; makalede olası, sızıntılı)
  4) SRK: hedefin ilk 24 saatlik sağlam verisi (arızalı pencere gerekmez)
"""
import json, sys
from datetime import timedelta
from pathlib import Path
import numpy as np, torch
from sklearn.preprocessing import StandardScaler
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "baseline")); sys.path.insert(0, str(ROOT / "novelty"))
import paper_baseline as pb
from healthy_reference import scores, ims_times

def run(data, seed, per_class):
    sx, sy, tx, ty = data["source_x"], data["source_y"], data["target_x"], data["target_y"]
    times = ims_times(data)
    pb.seed_all(seed)
    st, _, _ = pb.balanced_split(sy, seed)
    tt, tv, te = pb.balanced_split(ty, seed + 1000, cap=300)
    src = StandardScaler().fit(sx[st])
    m0 = pb.PaperCNN(); pb.train(m0, *pb.to_tensor(src.transform(sx[st]), sy[st]))
    state = {k: v.clone() for k, v in m0.state_dict().items()}
    held = set(np.concatenate([tv, te]).tolist())
    cal = tx[[i for i, t in enumerate(times) if t < times[0] + timedelta(hours=24) and i not in held]]
    options = {"1 Kaynak ölçekleyici (baseline uygulamamız)": src,
               "2 Hedef eğitim pencereleri (sağlam+arızalı)": StandardScaler().fit(tx[tt]),
               "3 Hedefin 600 penceresi, test dahil (sızıntılı)": StandardScaler().fit(tx[np.concatenate([tt, tv, te])]),
               "4 SRK: ilk 24 saat, sadece sağlam": StandardScaler().fit(cal)}
    out = {}
    for name, sc in options.items():
        tr_x, tr_y = sc.transform(tx[tt]), ty[tt]
        pb.seed_all(seed + 100); rng = np.random.default_rng(seed + 500)
        pick = np.concatenate([rng.permutation(np.flatnonzero(tr_y == c))[:per_class] for c in (0, 1)])
        m = pb.PaperCNN(); m.load_state_dict(state); pb.freeze_except(m, pb.STRATEGIES["Conv W+B"])
        torch.manual_seed(seed + 200); pb.train(m, *pb.to_tensor(tr_x[pick], tr_y[pick]))
        out[name] = scores(m, sc.transform(tx[te]), ty[te])
    return out

data = dict(np.load(ROOT / "data/processed/cwru_ims.npz"))
res = {}
for pc in (10, 150):
    rows = [run(data, s, pc) for s in (11, 22, 33, 44, 55, 66, 77, 88, 99, 110)]
    res[pc] = {}
    for name in rows[0]:
        a = np.array([r[name]["acc"] for r in rows]) * 100
        res[pc][name] = {"acc": round(a.mean(), 1), "sd": round(a.std(ddof=1), 1),
                         "detection": round(np.mean([r[name]["detection"] for r in rows]) * 100, 1),
                         "false_alarm": round(np.mean([r[name]["false_alarm"] for r in rows]) * 100, 1)}
        print(pc, name, res[pc][name])
(ROOT / "reports/novelty_v1/normalization_check.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
