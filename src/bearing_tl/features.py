"""The ten statistics in Table 1, in the printed order.

Skew is Pearson's second coefficient, NOT scipy.stats.skew. Kurtosis is
Pearson (normal distribution = 3), not excess kurtosis. Population variance.
"""
import numpy as np

FEATURE_NAMES = ["mean", "median", "mad", "variance", "std", "kurtosis",
                 "skew", "crest_factor", "impulse_factor", "shape_factor"]


def extract_features(windows):
    x = np.asarray(windows, dtype=np.float64)
    if x.ndim == 1:
        x = x[None, :]
    if x.ndim != 2 or x.shape[1] < 2 or not np.isfinite(x).all():
        raise ValueError("Expected finite signals with shape (windows, samples).")
    mean, median = x.mean(1), np.median(x, axis=1)
    centered = x - mean[:, None]
    mad = np.abs(centered).mean(1)
    var = np.square(centered).mean(1)
    std = np.sqrt(var)
    rms = np.sqrt(np.square(x).mean(1))
    absolute_mean = np.abs(x).mean(1)
    peak = np.abs(x).max(1)
    safe = lambda v: np.maximum(v, np.finfo(np.float64).eps)
    kurtosis = np.power(centered / safe(std)[:, None], 4).mean(1)
    skew = 3 * (mean - median) / safe(std)
    return np.column_stack((mean, median, mad, var, std, kurtosis, skew,
                            peak / safe(rms), peak / safe(absolute_mean),
                            rms / safe(absolute_mean)))


def nonoverlap_windows(signal, size=20000):
    signal = np.asarray(signal).reshape(-1)
    n = len(signal) // size
    return signal[:n * size].reshape(n, size)
