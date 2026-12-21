"""Twenty-coefficient calibration before the unchanged pretrained CNN."""
import numpy as np
from sklearn.preprocessing import StandardScaler


def fit_calibration(kind, labeled, healthy, source_healthy_z):
    labeled, healthy, source_healthy_z = [np.asarray(a, dtype='float64') for a in (labeled, healthy, source_healthy_z)]
    if any(a.ndim != 2 or not np.isfinite(a).all() or len(a)<2 for a in (labeled, healthy, source_healthy_z)):
        raise ValueError('Finite 2D training/reference matrices with >=2 rows required')
    if len({a.shape[1] for a in (labeled, healthy, source_healthy_z)}) != 1:
        raise ValueError('Matching feature dimensions required')
    if kind not in ('target', 'pooled', 'healthy', 'aligned'):
        raise ValueError(kind)
    scope = labeled if kind=='target' else np.concatenate((labeled, healthy)) if kind=='pooled' else healthy
    target = StandardScaler().fit(scope)
    a = 1/target.scale_
    b = -target.mean_/target.scale_
    record = dict(kind=kind, target_mean=target.mean_.tolist(), target_scale=target.scale_.tolist(),
                  target_n_fit=int(target.n_samples_seen_))
    if kind=='aligned':
        # source_healthy_z is normalized using the source CNN's TRAIN scaler.
        # Match target healthy moments to the actual source-healthy CNN input.
        source = StandardScaler().fit(source_healthy_z)
        a = source.scale_/target.scale_
        b = source.mean_-a*target.mean_
        record.update(source_healthy_mean=source.mean_.tolist(), source_healthy_scale=source.scale_.tolist(),
                      source_healthy_n_fit=int(source.n_samples_seen_))
    record.update(slope=a.tolist(), intercept=b.tolist(),
                  inference_float32_bytes=int(2*labeled.shape[1]*4))
    return record


def calibrated(x, record):
    return (np.asarray(x, dtype='float64')*np.asarray(record['slope'])+np.asarray(record['intercept'])).astype('float32')
