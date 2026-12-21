"""TRAIN/reference-only stress construction and an explicitly exploratory scaler."""
import numpy as np

SCENARIOS = (("h6_clean", 6, 0), ("h12_clean", 12, 0),
             ("h24_clean", 24, 0), ("h24_fault2", 24, 2),
             ("h24_fault6", 24, 6))


def episode(data, seed, reference_size, contaminants):
    """Keep labeled examples fixed; replacements never come from labeled/test rows."""
    rng = np.random.default_rng(seed)
    a = rng.permutation(len(data['adapt_healthy_x']))[:10]
    f = rng.permutation(len(data['adapt_fault_x']))
    x = np.r_[data['adapt_healthy_x'][a], data['adapt_fault_x'][f[:10]]]
    ids = np.r_[data['adapt_healthy_ids'][a], data['adapt_fault_ids'][f[:10]]]
    horder = np.random.default_rng(seed + 300).permutation(len(data['healthy_x']))
    hix = np.arange(24) if reference_size == 24 else horder[:reference_size]
    h = data['healthy_x'][hix].copy()
    # NumPy fixed-width unicode would otherwise truncate longer fault-record IDs.
    id_dtype = np.result_type(data['healthy_ids'].dtype, data['adapt_fault_ids'].dtype)
    hids = data['healthy_ids'][hix].astype(id_dtype, copy=True)
    hy = np.zeros(len(h), dtype=int)
    positions = np.random.default_rng(seed + 400).permutation(reference_size)[:contaminants]
    h[positions] = data['adapt_fault_x'][f[10:10 + contaminants]]
    hids[positions] = data['adapt_fault_ids'][f[10:10 + contaminants]]
    hy[positions] = 1
    assert len(set(ids) & set(hids)) == 0
    assert set(hids) <= (set(data['healthy_ids']) | set(data['adapt_fault_ids']))
    return x, np.repeat([0, 1], 10), ids, h, hids, hy


def robust_calibration(labeled, reference):
    """Median / Gaussian-consistent MAD; no fitted clipping or test statistics.

    Degenerate coordinates fall back to IQR, reference std, labeled TRAIN std,
    then 1. Fallback counts are recorded because they weaken robustness claims.
    """
    x, h = (np.asarray(a, dtype=np.float64) for a in (labeled, reference))
    if any(a.ndim != 2 or len(a) < 2 or not np.isfinite(a).all() for a in (x, h)):
        raise ValueError('Finite 2D TRAIN/reference arrays with >=2 rows required')
    if x.shape[1] != h.shape[1]:
        raise ValueError('Feature dimensions differ')
    center = np.median(h, axis=0)
    candidates = [1.482602218505602 * np.median(np.abs(h - center), axis=0),
                  (np.percentile(h, 75, axis=0) - np.percentile(h, 25, axis=0)) / 1.3489795003921634,
                  h.std(axis=0), x.std(axis=0), np.ones(h.shape[1])]
    scale = np.zeros(h.shape[1]); level = np.full(h.shape[1], -1)
    for i, candidate in enumerate(candidates):
        use = (level < 0) & np.isfinite(candidate) & (candidate > 0)
        scale[use] = candidate[use]; level[use] = i
    slope = 1 / scale; intercept = -center / scale
    if not np.isfinite(np.r_[slope, intercept]).all():
        raise FloatingPointError('Unrepresentable calibration coefficients')
    return dict(kind='robust', slope=slope.tolist(), intercept=intercept.tolist(),
                center=center.tolist(), scale=scale.tolist(), fallback_level=level.tolist(),
                reference_n=len(h), inference_float32_bytes=8 * h.shape[1])
