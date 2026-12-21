# Locked evaluation on new ball fault records

Locked on 2026-10-22 before downloading or extracting ball-fault data.

Purpose: evaluate the healthy-reference Conv-bias candidate on previously unused
fault recordings, keeping pretrained CNN transfer. This is an additional CWRU
condition test, not an independent machine or a reproduction of the author split.
The normal records have been seen in earlier studies, so only the ball records
are genuinely new to this project. Report this distinction prominently.

- Source: existing severity_de source CNN checkpoints, seeds
  711,722,733,744,755,766,777,788,799,810. Source training contains only healthy
  and OR014/021, loads 0/1. Never use the IMS all-load source checkpoints.
- Adaptation: official healthy 99.mat and B007_2 124.mat, drive-end channels.
  Healthy reference H is first 10% of healthy windows; discard two following
  windows as a guard. Labeled healthy training is the remainder. Fault training
  uses 124.mat. Nonoverlap 2000-point windows, the existing ten statistics.
- Test: full healthy100.mat, full B007_3 125.mat and full B014_3 192.mat.
  Report separate B007 and B014 test panels, each sharing the healthy100 record.
  All test raw records are disjoint from source and adaptation. Official
  engineered-condition labels, no MAD-derived threshold. Record windows are
  correlated and seeds do not create independent machines.
- Budgets: 10 and 150 labeled examples per class. If either class has fewer
  windows than 150, report only feasible budgets; never shorten windows to fit.
- Methods, all fixed and all retained:
  target_bias (lr .1), pooled_bias (lr .1), healthy_bias (lr .1),
  target_wb (lr .003), healthy_wb (lr .003), healthy_frozen.
  Pooled and healthy use identical extra H in balanced training. Target sees
  labeled only. Frozen has no training. All use the same checkpoint per seed.
- Updates: 600*ceil(2*budget/128), batch128, class-balanced loss, existing native
  TensorFlow implementation and dropout, same seed per paired method. No
  validation-based selection, early stopping, test-based retuning or seed dropping.
- Save fitted transforms, raw file hashes, source hashes, training IDs, test
  probabilities, loss histories and weights. Independently reload every model
  and verify frozen weights, split disjointness and probabilities.
- Primary contrast: healthy_bias minus pooled_bias, to isolate healthy-only
  normalization under equal H access. Also show healthy_bias vs target_bias
  and healthy_wb. Report failures; this is not a guarantee of improvement.
- Lock this file's SHA256 in the results before any new fault file download.

Official source: https://engineering.case.edu/bearingdatacenter/48k-drive-end-bearing-fault-data
