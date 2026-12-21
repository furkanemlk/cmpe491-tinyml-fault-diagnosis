"""CMPE491 - Early prototype: healthy-reference calibration (SRK).

Idea: when a new machine is installed there are no fault samples yet, but the first
hours of operation can be assumed healthy. The baseline normalizes the target data
with the scaler learned on the SOURCE (CWRU) training data.
SRK instead scales every feature relative to the NEW MACHINE's own healthy reference:

    z = (x - mu_target,healthy) / sigma_target,healthy      (mu, sigma: first 24 hours after installation)

This puts the 'normal for this machine' level at the same place on every machine, so sensor
gain, mounting and load differences are not mistaken for faults. The paper's
transfer learning (Conv W+B etc.) is then applied unchanged.

No fault samples from the target are needed; the reference is frozen after calibration
(if it were updated continuously, slowly developing damage could leak into the reference).
The calibration data are separate from the validation/test windows.

Alternative variant (SRK-mapping): maps the target's healthy distribution onto the source's healthy
distribution and keeps the source scaler. It was worse on the validation set, so it was not
chosen as the main method; it is reported for comparison.

On-device cost: SRK replaces the scaler's 20 constants; inference cost is the same as the
baseline. The calibration statistics can be computed in streaming form (Welford).
This is not a claim about total system memory.

This file reuses the code in baseline/paper_baseline.py UNCHANGED: same splits,
same seeds, same source model. The only difference is SRK applied to the target input.

Run (from the project folder):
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
import paper_baseline as pb  # noqa: E402  (the paper's method, unchanged)

EPS = 1e-8
FINETUNE = ["Dense W+B", "Conv W+B", "Dense bias", "Conv bias"]


# ---------------------------------------------------------------------------
# NOVELTY: healthy-reference calibration
# ---------------------------------------------------------------------------
class HealthyReferenceCalibration:
    """Maps the target's healthy statistics onto the source's healthy statistics."""

    def __init__(self, source_healthy_features):
        self.mu_s = source_healthy_features.mean(0)
        self.sd_s = source_healthy_features.std(0)

    def fit(self, target_healthy_features):
        # On the device this can be computed in streaming form with Welford; no windows need to be stored.
        self.mu_t = target_healthy_features.mean(0)
        self.sd_t = target_healthy_features.std(0)
        return self

    def transform(self, x):
        return self.mu_s + self.sd_s / np.maximum(self.sd_t, EPS) * (x - self.mu_t)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def scores(model, x, y):
    model.eval()
    with torch.no_grad():
        pred = model(torch.tensor(x, dtype=torch.float32)).argmax(1).numpy()
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"acc": (tp + tn) / len(y),
            "f1": 2 * tp / max(1, 2 * tp + fp + fn),
            "detection": tp / max(1, tp + fn),        # fault detection rate (recall)
            "false_alarm": fp / max(1, fp + tn)}      # rate of healthy windows flagged as faulty


def target_labels(data, mode):
    """mad: the paper's MAD > 0.06 label (MAD is also an input).
    time: time-based label independent of the inputs - first 80% healthy, last 5% faulty, the rest dropped."""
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
    """Baseline and SRK results for one seed. The baseline steps are the same as paper_baseline.run."""
    sx, sy = data["source_x"], data["source_y"]
    pool, py = target_labels(data, label_mode)
    tx = data["target_x"][pool]
    times = ims_times(data)

    # --- Source model: exactly the same order as paper_baseline.run ---
    pb.seed_all(seed)
    st, _, se = pb.balanced_split(sy, seed)
    tt, tv, te = pb.balanced_split(py, seed + 1000, cap=300)
    scaler = StandardScaler().fit(sx[st])
    source = pb.PaperCNN()
    pb.train(source, *pb.to_tensor(scaler.transform(sx[st]), sy[st]))
    source_state = {k: v.clone() for k, v in source.state_dict().items()}

    # --- Calibration window: first N hours after installation, separate from validation/test ---
    held_out = set(pool[np.concatenate([tv, te])].tolist())
    start = times[0]

    def calibration_windows(hours):
        idx = [i for i, t in enumerate(times) if t < start + timedelta(hours=hours) and i not in held_out]
        assert data["target_y"][idx].sum() == 0, "no faulty window may fall in the calibration period"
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
        # MAIN METHOD (SRK): fit the scaler on the new machine's first N hours of healthy data.
        srk_std = StandardScaler().fit(cal)
        # Alternative variant: map the target's healthy distribution onto the source's healthy distribution.
        mapping = HealthyReferenceCalibration(src_healthy).fit(cal)
        inputs = {"Baseline": lambda x: scaler.transform(x),
                  "SRK": lambda x: srk_std.transform(x),                       # MAIN METHOD
                  "SRK-mapping": lambda x: scaler.transform(mapping.transform(x))}  # alternative variant

        # Setting A: NO fault samples from the target, no fine-tuning.
        for name, f in inputs.items():
            if name == "Baseline" and hours != calib_hours_list[0]:
                continue
            m = model_from_source(); pb.freeze_except(m, [])
            add("A_no_fault", "No adaptation" if name == "Baseline" else name, 0, hours, m, f)

        # Setting B: the paper's protocol - a few labeled target windows per class + fine-tuning.
        for per_class in per_class_list:
            for name in ("Baseline", "SRK", "SRK-mapping"):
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
                    add("B_few_labels", label, per_class, hours, m, f)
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
    ap.add_argument("--main-hours", type=float, default=24.0, help="calibration period (hours)")
    a = ap.parse_args()
    data = dict(np.load(a.data))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    MAIN_HOURS_FIRST = a.main_hours
    rows = []

    # 1) Main comparison: the same 3 seeds as the baseline, 24-hour calibration.
    for s in (11, 22, 33):
        rows += run_seed(data, s, "mad", [a.main_hours], [10, 150])
    # 2) Calibration period: 5 hours ... 4 days (same 3 seeds).
    for s in (11, 22, 33):
        rows += [r for r in run_seed(data, s, "mad", [a.main_hours, 5, 12, 48, 96], [10])
                 if r["calib_hours"] != a.main_hours]
    # 3) Robustness: 10 seeds (paired comparison).
    extra = [44, 55, 66, 77, 88, 99, 110]
    for s in extra:
        rows += run_seed(data, s, "mad", [a.main_hours], [10, 150])
    # 4) Input-independent time labels, 10 seeds.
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
            paired(rows, "No adaptation", "SRK", "A_no_fault", 0, a.main_hours),
            paired(rows, "Conv W+B", "SRK + Conv W+B", "B_few_labels", 10, a.main_hours),
            paired(rows, "Conv W+B", "SRK + Conv W+B", "B_few_labels", 150, a.main_hours),
            paired(rows, "Conv W+B", "SRK-mapping + Conv W+B", "B_few_labels", 10, a.main_hours),
            {**paired(rows, "No adaptation", "SRK", "A_no_fault", 0, a.main_hours, "time"), "labels": "time"},
            {**paired(rows, "Conv W+B", "SRK + Conv W+B", "B_few_labels", 10, a.main_hours, "time"), "labels": "time"},
            {**paired(rows, "Conv W+B", "SRK + Conv W+B", "B_few_labels", 150, a.main_hours, "time"), "labels": "time"},
        ],
        "config": {"calibration_hours": a.main_hours, "epochs": 100, "eps": EPS,
                   "time_labels": "first 80% healthy, last 5% faulty, the rest excluded",
                   "calibration": "first N hours of the IMS recording; validation/test windows excluded; reference frozen"},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary["paired_ten_seeds"], indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
