"""Whitened alignment and source-direction selection."""

import numpy as np


def select_sources(scores, relative=0.1):
    r = np.asarray(scores, dtype=np.float64)
    if r.ndim != 1 or not len(r) or not np.isfinite(r).all() or np.any(r < 0):
        raise ValueError("Invalid alignment scores")
    if not 0 < relative <= 1:
        raise ValueError("relative must lie in (0, 1]")
    order = np.argsort(-r, kind="stable")
    if len(r) == 1 or r[order[0]] == 0:
        return order[:1]
    # The chord joins the first and last points of the cumulative score curve.
    x = np.arange(1, len(r) + 1, dtype=float) / len(r)
    y = np.cumsum(r[order]) / r.sum()
    dx, dy = x[-1] - x[0], y[-1] - y[0]
    distance = np.abs(dy * (x - x[0]) - dx * (y - y[0])) / np.hypot(dx, dy)
    # Choose the smallest retained count when distances tie.
    elbow = (
        np.flatnonzero(np.isclose(distance, distance.max(), atol=1e-12, rtol=0))[0] + 1
    )
    selected = order[:elbow]
    return selected[r[selected] >= relative * r[order[0]]]


def align_and_select(vr, sr, vd, sd, cross, relative):
    """Score RGB directions by row norms and depth directions by column norms."""
    W = (vr.T @ cross @ vd) / sr[:, None] / sd[None, :]
    if np.linalg.norm(W, 2) > 1 + 1e-7:
        raise ValueError("Statistics are not consistent paired Gram matrices")
    rgb_indices = select_sources(np.linalg.norm(W, axis=1), relative)
    depth_indices = select_sources(np.linalg.norm(W, axis=0), relative)
    return W, rgb_indices, depth_indices
