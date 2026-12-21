# Result summaries

JSON summaries behind the tables and figures of the final report. Each value is
computed from saved model predictions; the full runs (models, splits and
predictions) are recreated by the scripts listed in the main README.

| File | Study |
|---|---|
| `sampling_audit_v1_summary.json` | Local baseline under the published protocol |
| `published_protocol_scaler_v1_summary.json` | Healthy-reference scaler on the local baseline |
| `ims_bias_capacity_v1_summary.json` | Task A: scalers × trainable sets (640 models) |
| `labeled_healthy_control_v1/rows_*.json` | Task A control with the labeled-healthy scaler (160 models, per run) |
| `reference_robustness_v2_summary.json` | Task B: reference contamination |
| `simple_controls_v1_summary.json` | Simple controls and learning-rate sweep |
| `guest_memory_summary.json`, `guest_numpy_summary.json` | Training memory on the ARM64 virtual machine |
| `reported_pi_memory_summary.json` | Training memory on the Raspberry Pi 4 |
| `audit.json` | Recomputation check of the reported means and standard deviations |
