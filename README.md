# Healthy-Reference Calibration for Bias-Only CNN Transfer in Bearing Fault Diagnosis

CMPE 491 project, Department of Computer Engineering, Boğaziçi University.
Student: Furkan Emlik. Advisor: Muhammed Göleç.

## Summary

Asutkar et al. (2023) [1] adapt a 2498-parameter 1D CNN from the CWRU bearing
dataset to the IMS dataset on a Raspberry Pi. Updating only the 48 convolutional
biases needs about one third of the training memory of a full convolutional
(Conv W+B) update, but accuracy drops from about 99% to about 80%.

This project asks whether that loss is a capacity limit of the 48 biases. The
published text does not state which rows the target `StandardScaler` is fitted
on; fitting it on the labeled target rows mixes healthy and faulty windows into
the centering and scale. Fitting the scaler on **healthy target rows only**, and
then updating the 48 biases with the labeled rows, removes most of the loss
without adding any trainable parameter.

| Setting (mean ± SD over 10 seeds) | Conv bias, target scaler | Conv bias, healthy scaler | Conv W+B |
|---|---|---|---|
| Local baseline, published protocol (LR 0.001) | 82.00 ± 7.10 | 98.83 ± 0.55 (random H) / 99.50 ± 0.67 (earliest H) | 98.89 ± 0.79 |
| Task A, 10 labels/class (LR 0.1) | 80.44 ± 6.86 | 99.94 ± 0.18 (H) / 99.22 ± 0.79 (L_h, no extra data) | 94.28 ± 4.66 |

* `H`: 141 extra healthy target windows, used only for scaler statistics.
* `L_h`: the healthy rows already in the labeled set (control without extra data).
* Extra trainable parameters (Dense biases, channel gains) do not replace this
  calibration; only sets with a multiplicative input term recover the loss.
* On a Raspberry Pi 4 the training loop changed the memory increment more than
  the number of updated parameters (eager loop: 10.00 MiB Conv W+B vs. 9.63 MiB
  bias-only; Keras `model.fit`: 25.38 MiB). A NumPy implementation needs about
  1 MiB or less.

**Limitations.** Both benchmarks are easy (a one-feature decision stump reaches
99.89% on IMS because the IMS label is a threshold on an input feature), the test
recordings were seen during development, and no independent machine data were
evaluated. See the final report for details.

## Repository layout

| Path | Contents |
|---|---|
| `src/bearing_tl/` | Feature extraction (10 time-domain statistics), the PyTorch CNN and shared experiment code |
| `baseline/` | Reimplementation and audits of the published baseline (sampling, framework, Keras semantics) |
| `novelty/` | Calibration studies, controls, the NumPy training engine and memory profilers; protocol files (`*.md`) fix the design of each study |
| `scripts/` | Data download, IMS extraction, feature preparation and figure plotting |
| `tests/` | Pytest suite (56 tests) |
| `results/` | Result summaries (JSON) behind the tables and figures of the final report |
| `figures/` | Figures used in the final report and poster |

The raw datasets, trained models and per-run outputs (`data/`, `runs/`) are not
stored in the repository because of their size; the scripts below recreate them.

## Setup

```sh
python -m venv .venv
.venv/bin/pip install -r requirements.txt            # PyTorch pipeline and tests
python -m venv .venv-tensorflow
.venv-tensorflow/bin/pip install -r requirements-tensorflow-audit.lock.txt   # TensorFlow 2.20 / Keras 3.15.1 studies
```

`requirements.lock.txt` pins the exact versions of the main environment.

## Data

```sh
.venv/bin/python scripts/download_cwru.py --out data/raw/cwru
.venv/bin/python scripts/download_ims.py
.venv/bin/python scripts/extract_ims.py --root data/raw/ims
.venv/bin/python scripts/prepare_data.py --target ims --out data/processed/<name>
```

* CWRU Bearing Data Center: https://engineering.case.edu/bearingdatacenter
* IMS Bearing Data Set (NASA Prognostics Data Repository): https://data.nasa.gov/dataset/ims-bearings

## Main experiments

Each study writes to `runs/<name>`; `verify` reloads every saved model and
recomputes the reported metrics.

| Result in the final report | Command |
|---|---|
| Local baseline (published protocol) | `.venv-tensorflow/bin/python baseline/sampling_audit.py` |
| Healthy-reference scaler on the local baseline | `.venv-tensorflow/bin/python novelty/published_protocol_scaler_study.py` (`--verify`) |
| Task A: scalers × trainable sets (640 models) | `.venv-tensorflow/bin/python novelty/bias_capacity_study.py run` / `verify` |
| Task A: labeled-healthy control (`L_h`) | `.venv-tensorflow/bin/python novelty/labeled_healthy_control.py --out <dir>` |
| Task B: reference contamination | `.venv-tensorflow/bin/python novelty/reference_robustness_study.py run` / `verify` |
| Simple controls and learning-rate sweep | `.venv-tensorflow/bin/python novelty/simple_controls_study.py run` / `verify` |
| Training memory (TensorFlow paths) | `.venv-tensorflow/bin/python novelty/edge_memory_profile.py` |
| Training memory (NumPy only) | `python novelty/edge_numpy_only_profile.py export` / `run` |
| Figures | `.venv/bin/python scripts/plot_figures.py <project root> <output dir>` |

Run the tests with `.venv/bin/python -m pytest tests`.

## Reference

[1] S. Asutkar, C. Chalke, K. Shivgan, S. Tallur, "TinyML-enabled edge
implementation of transfer learning framework for domain generalization in
machine fault diagnosis," *Expert Systems with Applications* 213, 119016 (2023).
https://doi.org/10.1016/j.eswa.2022.119016
