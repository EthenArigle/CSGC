"""Construct candidate bases from uncentered channel statistics."""

import numpy as np


def candidate(gram, energy=0.9, ridge=1e-3, cap=512):
    g = np.asarray(gram, dtype=np.float64)
    if g.ndim != 2 or g.shape[0] != g.shape[1] or not np.isfinite(g).all():
        raise ValueError("Gram matrix must be finite and square")
    if not (0 < energy <= 1 and 0 < ridge <= 0.25 and int(cap) == cap and cap >= 1):
        raise ValueError("Invalid candidate selection parameters")
    e, v = np.linalg.eigh((g + g.T) * 0.5)
    e, v = e[::-1].copy(), v[:, ::-1].copy()
    if e[0] <= 0 or e[-1] < -max(e[0], 1) * 1e-10:
        raise ValueError("Zero-energy or non-PSD feature statistics")
    e = np.maximum(e, 0)
    cumulative = np.cumsum(e) / e.sum()
    ke = min(int(np.searchsorted(cumulative, energy)) + 1, len(e))
    safe = int(np.count_nonzero(e >= 4 * ridge * e[0]))
    k = min(ke, safe, int(cap))
    if k < 1:
        raise ValueError("No candidate direction satisfies the safety threshold")
    return v[:, :k], np.sqrt(e[:k]), cumulative
