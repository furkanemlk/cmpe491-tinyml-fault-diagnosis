"""reports/novelty_v1/dogrulama.json -> reports/novelty_v1/comparison.png (sunum grafiği).

Sayılar bağımsız doğrulama betiğinden (novelty/verify_results.py) gelir. Üç ölçekleme seçeneği,
aynı kaynak model ve aynı Conv W+B ince ayarıyla, iki farklı test protokolünde (10 seed):
  - Baseline uygulamamız: ölçekleyici yalnızca kaynak (CWRU) eğitim verisinden
  - Hedef veriyle ölçekleme: ölçekleyici hedefin sağlam + arızalı pencerelerinden
    (makale ölçeklemeyi belirtmiyor; olası yaklaşımlardan biri)
  - SRK: ölçekleyici hedefin ilk 24 saatlik sağlam verisinden (arızalı pencere gerekmez)
Protokoller:
  - Rastgele bölme: makalenin protokolü (pencereler rastgele eğitim/test'e ayrılır)
  - Zamana göre bölme: ince ayar örnekleri erken dönemden, test pencereleri geç dönemden
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/novelty_v1"
V = json.loads((OUT / "dogrulama.json").read_text())["summary"]

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
SERIES = [("kaynak", "Baseline uygulamamız: CWRU ölçekleyici", "#2a78d6"),
          ("hedef_veri", "Hedef veriyle ölçekleme (arızalı pencere gerekir)", "#eb6834"),
          ("srk", "SRK: ilk 24 saatlik sağlam veri (arızalı pencere gerekmez)", "#1baf7a")]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "text.color": INK,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
fig, axes = plt.subplots(2, 2, figsize=(13, 9.6), facecolor=SURFACE)
w = 0.26


def bar_group(ax, getter, sd_getter=None, n=2):
    for i, (key, label, color) in enumerate(SERIES):
        xs = [c + (i - 1) * w for c in range(n)]
        vals = [getter(key, c) for c in range(n)]
        sds = [sd_getter(key, c) for c in range(n)] if sd_getter else [0] * n
        ax.bar(xs, vals, w, color=color, label=label, zorder=3, edgecolor=SURFACE, linewidth=2)
        if any(sds):
            ax.errorbar(xs, vals, yerr=sds, fmt="none", ecolor=INK2, elinewidth=1.1, capsize=3, zorder=4)
        for x, v, s in zip(xs, vals, sds):
            ax.text(x, v + s + 1.2, f"{v:.1f}".replace(".", ","), ha="center", va="bottom",
                    fontsize=9.5, color=INK, fontweight="bold")


SIZES = ["10", "150"]
ACC_TICKS = ["Sınıf başına 10\netiketli hedef örneği", "Sınıf başına 150\netiketli hedef örneği"]
ERR_TICKS = ["Arıza yakalama\n(yüksek iyi)", "Yanlış alarm\n(düşük iyi)"]
for col, proto, title in ((0, "random_split", "A. Makalenin protokolü: rastgele bölme"),
                          (1, "temporal_split", "B. Katı test: eğitim erken, test geç dönemden")):
    ax = axes[0, col]
    bar_group(ax, lambda k, c: V[proto][SIZES[c]][k]["acc"], lambda k, c: V[proto][SIZES[c]][k]["sd"])
    ax.set_xticks([0, 1], ACC_TICKS)
    ax.set_ylabel("Test doğruluğu (%)")
    ax.set_title(title + " — doğruluk", loc="left", fontsize=12, fontweight="bold")
    ax = axes[1, col]
    metric = ["detection", "false_alarm"]
    bar_group(ax, lambda k, c: V[proto]["10"][k][metric[c]])
    ax.set_xticks([0, 1], ERR_TICKS)
    ax.set_ylabel("Oran (%)")
    ax.set_title(("A" if col == 0 else "B") + ". Sınıf başına 10 örnek — hata türleri", loc="left",
                 fontsize=12, fontweight="bold")

ax = axes[0, 0]
ax.plot([1 - 1.6 * w, 1 + 1.6 * w], [99.44, 99.44], color=INK2, ls=":", lw=1.6, zorder=5)
ax.text(1 + 1.65 * w, 99.44, "Makale\n(Tablo 5)\n99,44", va="center", ha="left", fontsize=8.5, color=INK2)

for ax in axes.flat:
    ax.set_facecolor(SURFACE)
    ax.set_ylim(0, 114)
    ax.set_xlim(-0.6, 1.75)
    ax.yaxis.grid(True, color=GRID, lw=1, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(length=0)

h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0), fontsize=10)
fig.text(0.01, 0.012,
         "CWRU → IMS, Conv W+B ince ayarı, 10 seed ortalaması; hata çubukları ±1 std. Her panelde aynı kaynak model ve aynı "
         "ince ayar örnekleri;\nyalnızca ölçekleyicinin hangi veriyle kurulduğu değişiyor. Test: 90 sağlam + 90 arızalı pencere. "
         "B'de sağlam test pencereleri 25,7–42,2. günlerden, ilk arıza 40,7. günde.", fontsize=8.8, color=INK2)
fig.tight_layout(rect=(0, 0.05, 1, 0.95), h_pad=2.5)
fig.savefig(OUT / "comparison.png", dpi=200, facecolor=SURFACE)
print(OUT / "comparison.png")
