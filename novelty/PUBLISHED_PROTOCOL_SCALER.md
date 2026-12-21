# Healthy-Reference Scaler Under the Published CWRU to IMS Protocol

11 November 2026. Frozen before any model in this study is fitted or scored.
Exploratory: the IMS target pool and the replication splits were used in
earlier studies. Not an independent-machine validation.

## Question

The main Task A finding (healthy-reference scaler closes the bias-only gap)
was obtained with 2000-point CWRU windows and a loads-0/1 healthy source.
The published protocol itself was replicated in runs/sampling_audit_v1
(de20k_all, random target policy): 20000-point windows, 1797 rpm healthy
only, 150 labels per class with a 50/20/30 split, W+B 100 epochs and bias
300 epochs at learning rate 0.001, separate train-only StandardScalers.
That replication reproduces the published Conv W+B (98.89 vs 98.88/99.44)
and Conv bias (82.00 vs 79.44/82.77) rows. Does the scaler change recover
bias-only accuracy in that exact setting?

## Fixed choices

- Source checkpoints, target train/val/test ids and the target scaler come
  unchanged from runs/sampling_audit_v1/de20k_all/seed_S/random, seeds 511
  to 610. Nothing is retrained at the source.
- Healthy reference H: 141 IMS healthy windows that are in none of the
  train/val/test splits of that seed. Two selection rules, both reported:
  random141 (uniform draw, generator seed S+3000) and earliest141 (the 141
  earliest healthy windows outside the splits, i.e. commissioning data).
  Reference rows are never given training labels.
- Scalers: target (authors' StandardScaler on the 300 labeled train rows,
  asserted equal to the stored one), healthy (mean/std of H), robust
  (median / 1.4826 MAD of H with the existing fallback chain).
- Training: same loop as the replication (tf.function step, batch 128,
  Keras BinaryCrossentropy on the softmax output, Adam epsilon 1e-7,
  seed S+100 for the model copy and S+200 for batch order). Conv bias: 300
  epochs at learning rate 0.001 (published) and 0.1 (authors' repository
  cell). Conv W+B: 100 epochs at 0.001, with the target scaler (must
  reproduce the stored replication row) and with the healthy random141
  scaler.
- Arms per seed: conv_bias x target x {0.001, 0.1}; conv_bias x {healthy,
  robust} x {random141, earliest141} x {0.001, 0.1}; conv_wb x target x
  0.001; conv_wb x healthy/random141 x 0.001. Twelve models per seed, 120
  in total. A one-feature decision stump fitted on the 300 labeled train
  rows is reported as the ceiling control.

## Reporting

Test accuracy, fault recall and false alarm as mean and sample SD over ten
seeds; paired differences against conv_bias/target/0.001 (the replicated
published row) with better/equal/worse seed counts. No configuration is
selected by test accuracy; every arm is reported.

## Verification

Replay every saved model from its weight file and compare stored test
probabilities (atol 1e-6); confirm frozen arrays equal the source; confirm
reference ids are disjoint from all split ids; confirm the two target-scaler
arms at 0.001 reproduce the stored replication probabilities bit for bit
within 1e-6; record the SHA-256 of this protocol and of the code.
