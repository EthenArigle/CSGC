"""Bidirectional ridge regression in the selected source coordinates."""

import numpy as np

from .selection import align_and_select
from .subspace import candidate


def estimate_pair(rr, dd, rd, *, energy=0.9, ridge=1e-3, relative=0.1, cap=512):
    """Fit both directions from RGB, depth, and RGB-to-depth Gram products."""
    vr, sr, cr = candidate(rr, energy, ridge, cap)
    vd, sd, cd = candidate(dd, energy, ridge, cap)
    cross = np.asarray(rd, dtype=np.float64)
    if cross.shape != (len(rr), len(dd)) or not np.isfinite(cross).all():
        raise ValueError("Invalid paired cross statistics")
    W, rgb_indices, depth_indices = align_and_select(vr, sr, vd, sd, cross, relative)
    result = dict(
        V_rgb=vr,
        V_depth=vd,
        s_rgb=sr,
        s_depth=sd,
        W=W,
        rgb_active_indices=rgb_indices,
        depth_active_indices=depth_indices,
        cumvar_rgb=cr,
        cumvar_depth=cd,
    )
    info = {}
    for name, src, tgt, s, t, C, idx in [
        ("rgb_to_depth", vr, vd, sr, sd, cross, rgb_indices),
        ("depth_to_rgb", vd, vr, sd, sr, cross.T, depth_indices),
    ]:
        lam = ridge * s[0] ** 2
        # Fit unwhitened responses using the diagonal source Gram matrix.
        K = (src[:, idx].T @ C @ tgt) / (s[idx, None] ** 2 + lam)
        P = src[:, idx] @ K @ tgt.T
        result["P0_" + name] = P.astype(np.float32)
        result["K_" + name] = K
        info[name] = dict(
            source_candidates=len(s),
            source_selected=len(idx),
            target_candidates=len(t),
            lambda_absolute=float(lam),
            norm=float(np.linalg.norm(P, 2)),
            norm_bound=float(2 * t[0] / (5 * np.sqrt(lam))),
            indices=idx.tolist(),
        )
    return result, info
