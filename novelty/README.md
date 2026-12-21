# Calibration studies, controls and memory profiling

The studies in this folder build on the baseline in `../baseline`. The main studies have protocol files that fix their design (seeds, splits, schedules and arms); every configuration in them is reported, including the weaker ones.

## Studies used in the final report

| Study | Script | Protocol |
|---|---|---|
| Healthy-reference scaler under the published protocol | `published_protocol_scaler_study.py` | `PUBLISHED_PROTOCOL_SCALER.md` |
| Task A: four scalers × four trainable sets, 10 and 150 labels per class | `bias_capacity_study.py` | `BIAS_CAPACITY_PROTOCOL.md` |
| Task A control: scaler fitted on the labeled healthy rows only (`L_h`) | `labeled_healthy_control.py` | – |
| Task B: reference contamination with faulty windows | `reference_robustness_study.py` | `REFERENCE_ROBUSTNESS_DESIGN.md` |
| Simple controls and learning-rate sweep | `simple_controls_study.py` | `SIMPLE_CONTROLS_PROTOCOL.md` |
| Training memory, TensorFlow paths and NumPy engine | `edge_memory_profile.py`, `edge_numpy_only_profile.py`, `masked_bias_engine.py` | – |

## All files

| File | Purpose |
|---|---|
| `adaptive_reference_components.py` | Training-only adaptive reference normalization and weighted analytic heads. |
| `adaptive_reference_study.py` | ANRS exploratory study: TRAIN-only calibration/representation selection. |
| `audit_structured_generalization.py` | Read-only model audit: fit/generalization gap, reuse, raw overlap, label rule. |
| `bias_capacity_study.py` | Bias-only capacity study on the published CWRU->IMS task. See BIAS_CAPACITY_PROTOCOL.md. |
| `bias_reference_components.py` | Twenty-coefficient calibration before the unchanged pretrained CNN. |
| `bias_reference_study.py` | Preserve pretrained CNN transfer; test healthy calibration + Conv-bias-only. |
| `edge_memory_profile.py` | Training-memory profile of the 2498-parameter CNN on an ARM64 Linux guest. |
| `edge_numpy_only_profile.py` | Whole-process memory of bias-only / Conv W+B training without TensorFlow. |
| `fair_reference.py` | Equal healthy-reference access: calibration versus extra training data. |
| `fair_reference_components.py` | Class balancing and weighted analytic Ridge; no test or framework dependency. |
| `final_method.py` | Frozen research method v1: robust reference normalization + Conv bias transfer. |
| `final_release_audit.py` | Reproduce the frozen candidate through its release API and audit controls. |
| `healthy_reference.py` | CMPE491 - Early prototype: healthy-reference calibration (SRK). |
| `labeled_healthy_control.py` | Control arm for the IMS Task A study: scaler fitted on the healthy rows of L only. |
| `learning_rate_sensitivity.py` | Locked follow-up: change only LR, never retune or overwrite final release. |
| `masked_bias_engine.py` | Small NumPy training backend for the public 2498-parameter architecture. |
| `paired_study.py` | Paired novelty v2: native TensorFlow baselines and train-only ridge heads. |
| `prepare_control.py` | Independent-label CWRU load control, explicitly separate from paper20k IMS. |
| `prepare_severity_control.py` | True-label controls: held-out load AND engineered fault diameter. |
| `profile_bias_reference.py` | Fresh-process local RSS/timing; not RaspberryPi or activation-only memory. |
| `profile_masked_workspace.py` | Measured host NumPy allocations, not device RAM or TensorFlow RSS. |
| `published_protocol_scaler_study.py` | Healthy-reference scaler under the published CWRU to IMS protocol. |
| `reference_robustness_components.py` | TRAIN/reference-only stress construction and an explicitly exploratory scaler. |
| `reference_robustness_study.py` | Fixed exploratory stress study. Training completes before test evaluation. |
| `simple_controls_study.py` | Simple controls and learning-rate sweep. See SIMPLE_CONTROLS_PROTOCOL.md. |
| `source_sensitivity.py` | Does the healthy-reference improvement survive a stronger source model? |
| `strong_baseline_study.py` | Paired novelty experiments against the locked 600-epoch baseline. |
| `structured_reference_components.py` | Healthy covariance and anomaly/direction heads with TRAIN-only selection. |
| `structured_reference_study.py` | Bounded exploratory search beyond the locked strong baseline. |
| `study_components.py` | Pure NumPy protocol and head components for the paired novelty study. |
| `unused_record_study.py` | Locked new ball-record evaluation. No tuning after final test is opened. |
| `verify_adaptive_reference.py` | Independent reload, refit and protocol audit of the ANRS study. |
| `verify_bias_reference.py` | Independent saved-model, frozen-source, calibration and metric audit. |
| `verify_strong_baseline.py` | Independent reload/refit and data-budget audit of the strong-baseline study. |
| `verify_structured_reference.py` | Independent selection/refit, input provenance, and prediction replay audit. |
| `verify_study.py` | Recompute every paired result from held-out arrays and saved checkpoints. |
| `verify_unused_records.py` | Independent replay and isolation checks for every new-record model. |

Earlier exploratory studies (adaptive, structured and fair reference variants, the stronger-baseline and new-record studies) are kept for transparency; their results are not part of the final claims.
