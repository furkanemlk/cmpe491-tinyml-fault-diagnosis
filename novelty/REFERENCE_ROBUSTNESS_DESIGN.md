# Reference Contamination and Sample-Size Study

27 October 2026. Exploratory extension on previously inspected CWRU records.
This is NOT a new blind external validation, nor a new exact paper reproduction.

## Baseline audit and fixed choices

Keep source CNN checkpoints, architecture, audited TensorFlow loss, and all old
results unchanged. Source checkpoints are severity_de seeds
711,722,733,744,755,766,777,788,799,810. Adaptation records99/124; tests100/125/192.
Use the verified prepared data from unused_ball_records_v1 (hash locked).
Labeled budget10/class,600updates,AdamLR0.1,batch<=128,balanced loss,only48Conv
bias parameters. No hyperparameter search or early stopping on TEST.

## Factorial design

Reference settings:6clean,12clean,24clean,24with2fault replacements (8.33%),
24with6fault replacements (25%). Replacements come from the adaptation-fault
pool EXCLUDING labeled training windows, never TEST. Keep reference length
fixed during contamination and use identical reference IDs for all comparators.
The small clean references are nested subsets of the same24-window pool.
The contamination experiment models incorrectly presumed-healthy commissioning
data; simulator true labels are stored for audit but hidden from fitting.

Modes:
1. calibration_only: TRAIN is the20true-labeled examples only. Reference used
   only for fitting the scaler. Isolates the normalization effect.
2. augmented: same20examples + current reference, all reference labels assumed
   healthy. This additionally introduces label noise under contamination.
   Clean24 condition exactly reproduces prior training protocol.
3. clean_scaler_augmented (only the two contaminated settings): scaler uses
   the clean reference counterpart, augmentation uses the contaminated reference
   assumed healthy. An oracle diagnostic isolating augmentation corruption
   while calibration stays clean; not a deployable method with unknown truth.
   Changing augmentation rows changes both features and label correctness,
   so this is not a pure label-flip experiment.

Within each mode compare mean/std healthy-reference normalization, mean/std
pooled normalization (fit on labeled+reference), and one fixed robust candidate:
median / (1.482602218505602*MAD). A zero MAD falls back to IQR/1.3489795003921634,
reference std, labeled TRAIN std, then1. No tuning or clipping. Log fallback use.
These normalization estimators are established; no originality claim.

10seeds x(5settings x2modes +2diagnostic settings) x3scalers
=360models,720test panels.
Fit and save ALL models before scoring any models in this new study. Record
code/data/source hashes before fitting. Report all variants and seeds, including
failures; do not choose a winner and rewrite the old manuscript based on TEST.
Report accuracy, fault recall,false alarm,mean/sample SD,paired differences.
Seed variability does not measure variation across independent machines.

## Verification and interpretation

Rebuild episodes and scaler statistics; verify source/TRAIN/reference/TEST IDs,
only48bias updates, source hashes, fixed600updates,finite loss, saved prediction
replay, metric recalculation. Compare clean24/augmented old pooled and healthy
models to the saved old models. Test robust transformation for batch invariance,
zero-scale safety, and resistance to synthetic outliers (not benchmark evidence).
No device RAM claims. Retain input calibration at20float32coefficients (80B),
but offline median calculation has unmeasured fit-time cost/storage.

