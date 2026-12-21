# Simple Controls and Learning-Rate Sweep for the Contamination Study

10 November 2026. Frozen before fitting. Exploratory follow-up on the already
inspected CWRU ball-fault panels of runs/reference_robustness_v2.

## Why

The review of the 3 November manuscript raised three gaps that the contamination
tables cannot answer on their own:

1. The method already uses 10 true-labeled healthy rows. A scaler fitted on only
   those rows cannot be contaminated by the reference. Is the reference needed?
2. Fault windows have roughly double the healthy standard deviation. Does a
   one-feature rule with no labels and no CNN solve the same panels?
3. The 4.49 pp gain over pooled mean/std was shown at learning rate 0.1 only.
   Does it hold at 0.01 and at the published 0.001?

## Fixed design

Same ten seeds, labeled rows, reference rows (24 clean, 2 fault, 6 fault),
source checkpoints, 600 updates, 48 Conv biases, loss and dropout as the
contamination study. New arms:

- L0 scaler: mean/std or median/MAD fitted on the 10 labeled healthy rows,
  no reference. LR 0.1, all three contamination settings share the model
  because the reference is unused.
- Rate sweep: reference mean/std, pooled mean/std and median/MAD at LR 0.001
  and 0.01 for the three contamination settings (LR 0.1 exists already).
- Label-free rule: standardised std feature exceeding 3 after the median/MAD
  transform of the current reference; threshold 3 fixed a priori, no labels,
  no CNN. Reported as a ceiling control, not as a method.
- Labeled-only rule: midpoint between the largest labeled healthy std and the
  smallest labeled fault std; no reference.

110 CNN fits plus rule evaluations. All models fit before scoring. Everything
is reported; nothing is selected on test. Panels remain previously seen.
