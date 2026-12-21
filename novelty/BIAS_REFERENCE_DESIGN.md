# Healthy Reference with the Original CNN Transfer Learning

22 October 2026. Bounded exploratory study; the historical benchmark is already
known. All fixed variants will be reported, with no best-test method selection.

## Research Question

Keep the original2498parameter pretrained CNN and source-to-target transfer.
Can reference calibration reduce the accuracy cost of updating only48Conv
biases, while all kernels and Dense parameters remain unchanged?

The prior CNN-free classifier remains an alternative result. It does not replace
this transfer-learning experiment or demonstrate its memory claim.

## Candidate and Controls

The primary candidate `aligned_bias_lr0.001` uses B's disjoint known-healthy
reference to match each feature's mean/std to A's healthy TRAIN features after
the source CNN's original normalization. This is a diagonal affine alignment,
not a new CNN architecture. A full float32 input transform folds to20coefficients
(80bytes). Only the original32+16Conv biases are optimized on target data.

Controls: target-labeled scaler, pooled labeled+healthy scaler, and healthy-only
scaler, each with learning rates0.001/0.1. Aligned calibration uses the same two
rates. The second rate is a fixed author-associated-code diagnostic, not a
test-selected optimizer improvement. The frozen aligned CNN is also retained
to distinguish calibration from actual bias learning.

There are9methods ×4cases ×2budgets(10/150labelsperclass) ×10seeds=720models.
No source models are retrained. The exact strong-baseline checkpoints, labeled
TRAIN, validation, test and healthy-calibration IDs are reused. Source healthy
moments use ONLY source TRAIN healthy rows, never source or target held-out data.

All reference-aware models train on the same labeled+known-healthy pool with
class-balanced loss. The target-only control sees labeled data only. This
information difference is explicit; pooled/healthy/aligned comparisons isolate
normalization under equal target information. Labelled budgets do not include
the extra known-healthy pool.

## Optimization and Checks

Match the locked W+B optimizer-update budget:600updates at10/class;
1800updates at150/class. This is not the original paper's300biasepochs.
All variants use the same deterministic shuffle and batch128; augmented rows
increase total examples/FLOPs, so equal updates do not mean equal computation.

The training tape watches only the48bias variables. Optimizer state is built
only for these biases. The model's2498parameters remain stored. Independent
checks must verify bitwise unchanged kernels AND Dense weights/biases, same
source checkpoint hashes, data IDs and saved predictions. A small native-TF
gradient parity check precedes the study. All finite failures are retained.

## Memory Interpretation

48float32biases =192bytes; two Adam moment tensors =384bytes. ConvW+B has
1680trainable parameters and13440bytes of Adam moments. These exact tensor
payloads do NOT measure total training RAM. Input calibration adds80bytes
of folded float32 coefficients. Kernel weights, activation/backprop buffers,
batch tensors, optimizer scalars and framework overhead still matter.

If process RSS is profiled on this computer, it must be reported as a local
fresh-process measurement including TensorFlow overhead, separately from exact
tensor payloads and the original RaspberryPi Table5 measurements. A large
parameter-state reduction alone does not prove a proportional peakRAM saving.

## Novelty and Limits

Bias-only adaptation and memory-aware residual modules already exist in TinyTL
(Cai etal.,NeurIPS2020), cited by the original bearing paper. Healthy-moment
alignment is an established calibration idea. We therefore test a contribution
candidate, not claim that freezing weights, updating biases or affine alignment
is newly invented. Capacity limitations may remain; a low-parameter adapter
would be a distinct follow-up rather than silently called strict bias-only.

IMS labels are MAD-derived; correlated target recording phases and repeated
benchmark inspection remain limitations. Source preprocessing/checkpoints differ
from the missing author originals, so no exact paper replication is claimed.
