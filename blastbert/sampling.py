"""Explicit quarter-boundary spatial-window selection for the new profile."""
import numpy as np


def spatial_indices(n_windows: int, cap: int = 128) -> np.ndarray:
    if n_windows < 0 or cap <= 0:
        raise ValueError('Window count must be nonnegative and cap positive')
    if n_windows <= cap:
        return np.arange(n_windows, dtype=np.int64)
    boundary = cap // 4
    middle = cap - 2 * boundary
    return np.concatenate((
        np.arange(boundary, dtype=np.int64),
        np.linspace(boundary, n_windows-boundary-1, num=middle, dtype=np.int64),
        np.arange(n_windows-boundary, n_windows, dtype=np.int64),
    ))
