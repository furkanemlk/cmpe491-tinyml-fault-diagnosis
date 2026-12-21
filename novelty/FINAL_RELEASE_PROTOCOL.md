# Final Research Method Release

2 November 2026. Freeze robust-reference-bias-v1 before the following audit.
This is a completed software research prototype, not an exact author replication,
independent-machine validation, or physical-device certification.

Final method: the existing median/MAD affine input transform, no reference
pseudo-labels, only true labeled TRAIN updates48Conv biases of the existing
2498parameter source CNN. Kernel/Dense arrays remain unchanged.600updates,
AdamLR0.1, existing loss/dropout/seed schedule. No changes based on this audit's
TEST scores. Calibration degeneracy fallback is unchanged from the stress study.
Numerically unrepresentable input is rejected, never silently clipped.

## Package verification

Re-fit all30models (10fixed seeds x clean24/2fault/6fault settings) using the
new fit/save/load interface. Match the old robust/calibration_only weights and
transforms. Compare NumPy exported-model predictions to TensorFlow on every
test window, including batch size1. Record maximum probability errors and label
disagreements. Store all30models, not the best seed. Seed711/clean24 is the
preselected demonstration package. Persist affine coefficients as float64 to
preserve the audited transform (160B payload); CNN weights remainfloat32(9992B).
NPZ file size, metadata, runtime RAM and analytic payload are different measures.

## Source dependence controls

For each of the same30episodes use the same robust transform and true20labeled
examples, no reference augmentation. Compare:
- frozen source CNN with zero updates;
- random-init CNN with only48bias updates,600updates,LR0.1;
- balanced L2 logistic regression,C1,lbfgs,max_iter2000, no tuning.
Final pretrained-bias method is compared with all these. Source weights never
use adaptation/test records; random seeds match the fixed training schedule.
Fit all models before scoring. Save probabilities and recompute metrics from
them; retain all controls including those outperforming the method.

All test records were previously inspected. Controls answer restricted component
questions; they do not make this an independent confirmatory study. Logistic
regression has different capacity/optimization budget and is a diagnostic control,
not a claim of equal FLOPs. No hardware measurements are added.

## Completion boundary

Complete: fixed method, reusable train/predict interface, save/load parity,
controlled contamination evaluation, source/frozen/simple controls, reproducible
evidence, updated Turkish report/manuscript and concise advisor explanation.
Open research: independent dataset/machines, closest-literature novelty judgment,
sensor noise/operating-condition coverage and physical-device totalRAM/energy.
