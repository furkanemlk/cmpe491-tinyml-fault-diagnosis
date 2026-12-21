# Bias-Only Capacity Study on the Published CWRU to IMS Task

10 November 2026. Frozen before any model in this study is fitted or scored.
Exploratory: the IMS target split and test rows were used in earlier studies.
Not an exact author replication, not an independent-machine validation.

## Question

The published bias-only convolutional transfer (Table 5 case (s)) reaches
about 80 percent on CWRU to IMS, while Conv W+B reaches about 99 percent.
Which cheap changes recover accuracy while keeping the trainable set tiny?
Two change families are tested jointly:

1. Input calibration (no trainable cost): source scaler kept frozen; target
   StandardScaler on the labeled rows (author style); mean/std on the healthy
   calibration rows only; median/MAD on the healthy calibration rows only.
   Calibration rows are never given training labels.
2. Trainable set under a bias-only budget: Conv biases (48); Conv + Dense
   biases (66); Conv biases + one gain per Conv channel (96); learned input
   affine (10 scales + 10 shifts) + Conv biases (68). Kernels and Dense
   kernels stay frozen and are checked bit for bit after fitting.

## Fixed choices

Source checkpoints, target train/val/test ids and the 141 healthy
calibration ids come from runs/strong_baseline_novelty_v1/ims_strong seeds
711 to 810. Labeled budgets 10 and 150 per class drawn from target train with
the existing pick_budget rule. 600 Adam updates, batch up to 128, balanced
loss, learning rates 0.001 and 0.1. Existing audited BCE loss and dropout.
10 seeds x 2 budgets x 4 scalers x 4 parameter sets x 2 rates = 640 models.

Selection, if any configuration is called primary, uses mean validation
accuracy over seeds only. All test results are reported, including failures.
The IMS label is derived from the mean-absolute-deviation feature itself, so
a one-feature decision stump is reported alongside as a ceiling control; a
high accuracy here is not evidence of physical fault detection.

## Verification

Replay saved predictions from stored weights, confirm frozen arrays, confirm
calibration ids are disjoint from train/val/test, confirm 600 updates and
trainable parameter counts, recompute all summary statistics.
