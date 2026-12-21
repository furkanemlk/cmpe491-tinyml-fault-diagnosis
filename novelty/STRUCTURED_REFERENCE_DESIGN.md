# Structured Healthy Reference: Exploratory Design

22 October 2026. This plan and its finite grids were written before the new full
study. The benchmark's earlier results have already been inspected, so this is
exploratory development, not a fresh confirmatory test.

## Question

Can correlations within known-healthy measurements, and a small combination of
healthy-distance and supervised direction, improve on the locked strong CNN and
the earlier reference-aware controls with few target labels?

## Models and Equal-Data Controls

The primary new candidate is `healthy_direction_radius_logistic`: healthy
StandardScaler, signed-log, Ledoit–Wolf covariance, symmetric whitening, then
two features: a TRAIN-learned healthy-to-fault direction and log Mahalanobis
radius. A balanced logistic classifier learns their combination.

All nine fixed variants are retained:

- Target-only, pooled-reference and healthy-reference RBF SVMs.
- Healthy covariance whitening + RBF SVM.
- Radius-only, direction+radius and full whitened-features+radius logistic heads.
- Diagonal-normalized and whitened linear logistic controls.

All reference-aware methods see the same extra known-healthy rows, both for
training and the relevant statistics. The target-only SVM deliberately sees no
reference. Earlier Conv/Dense, pooled/SRK augmented CNN, raw/frozen/random Ridge
and decision stump results remain visible as comparisons. The healthy reference
is additional health information, not automatically available unlabeled data.

## Selection and Audit

Use the exact prior source-independent target IDs, healthy IDs, and 5/10/150
labeled observations per class from `strong_baseline_novelty_v1`, across all ten
seeds. No new CNN fitting is required; statistical heads do not use a source CNN.

Every candidate uses stratified three-fold CV only within labeled TRAIN.
Every fold refits scaling, covariance, direction and output scaling using only
its training part and the independent healthy reference. H is not partitioned:
it is a disjoint commissioning reference available in full to every fold and
every reference-aware control. Held-out TRAIN labels/rows do not fit anything.
Outer validation and test are reported only after the model is chosen.

C = 0.1/1/10/100; SVM gamma = (0.1/1/10)/feature dimension. Selection uses
balanced CV classification error, then balanced Brier of sigmoid margins, then
fixed grid order. SVM margin sigmoids are not calibrated probabilities. No
threshold optimization, feature-index rules, seed removal or test-time moments.

Tests cover singular/constant features, only two labels/class, serialization,
fold isolation and independent per-observation prediction. Saved heads undergo
independent CV/refitting, ID/data/code-hash checks and prediction replay.

## Design decisions

Shrinkage whitening, a kernel head, a Mahalanobis/Fisher-direction logistic head, a whitened RBF SVM, linear+quadratic-score heads and a diagonal/whitened linear ablation were implemented and checked locally.

The labeled TRAIN set is split into CV folds; the held-out H pool stays the same in every fold. Constant features in H are not removed; a unit-scale fallback is used. The covariance is re-centred after the signed-log transform. Ledoit–Wolf shrinkage and an eigenvalue floor handle singular covariances. These components are established methods; on their own they do not establish scientific novelty or superiority.

## Interpretation Limits

IMS has MAD-derived labels and includes MAD among the inputs. A near-perfect
score there does not establish physical failure prediction. The CWRU controls
use official condition labels but one engineered-fault test rig. TRAIN CV splits
windows inside the training phase, not independent machines. Repeated seed
splits do not produce ten independent datasets. Strong baselines already at
100% cannot be exceeded. Both improvements and regressions must be reported.
No device RAM, latency, or publication claim follows from these experiments.
