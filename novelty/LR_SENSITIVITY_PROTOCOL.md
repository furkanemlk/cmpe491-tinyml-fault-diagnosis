# Learning Rate Sensitivity Review

3 November 2026. Freeze before fitting or evaluating this additional check.
Existing final method, checkpoints and results are not changed.

Compare the final robust-reference calibration-only Conv-bias method at Adam
learning rate 0.001 against its existing 0.1 results. Keep 600 optimizer updates,
the same ten seeds (711 through 810, step 11), source checkpoints, true labeled
10 healthy + 10 fault rows, reference rows and normalization fixed. Use reference
24-clean, 24-with-2-fault and 24-with-6-fault settings. Fit all 30 additional models
before scoring B007 and B014. Retain every model and result, including failures.

This varies only learning rate, not the whole optimization schedule. It is NOT
a reproduction of the original paper's 300-epoch bias experiment. No rate will
be selected from these test results, and the frozen release remains version 1.
All test records were already seen: this is exploratory sensitivity analysis.
Check frozen kernels/Dense arrays, labels/reference separation, source/input/code
hashes, TensorFlow versus NumPy exported-model inference, and saved prediction
replay. Do not tune based on results.
