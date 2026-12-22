"""Initialization-sensitive and fixed-reference summaries of band MSE curves."""

from __future__ import annotations

import numpy as np

BASELINE_EPS = 1e-12


def summarize(errors, skip, steps) -> dict[str, float]:
    """Summarize one finite, nonnegative MSE curve on increasing update steps.

    Threshold times use the first of three consecutive recorded observations.
    Suffixes 25/50/75 denote percent reduction. ``stable50`` additionally
    requires every subsequent observation to remain below the threshold.
    Missing crossings and ratios with baseline <= 1e-12 are NaN. AUC is the
    trapezoidal integral divided by the full observed duration. ``final``
    averages up to five final observations. No interpolation or extrapolation
    is used for threshold times, and stability refers only to this window.
    """
    errors = np.asarray(errors, dtype=np.float64)
    steps = np.asarray(steps, dtype=np.float64)
    if errors.ndim != 1 or steps.ndim != 1 or errors.shape != steps.shape:
        raise ValueError("errors and steps must be matching one-dimensional arrays")
    if errors.size == 0:
        raise ValueError("at least one observation is required")
    if not np.isfinite(errors).all() or np.any(errors < 0):
        raise ValueError("errors must be finite and nonnegative")
    if not np.isfinite(steps).all() or np.any(np.diff(steps) <= 0):
        raise ValueError("steps must be finite and strictly increasing")
    if np.ndim(skip) != 0 or not np.isfinite(skip) or skip < 0:
        raise ValueError("skip must be a finite nonnegative scalar")

    def crossing(values, threshold):
        below = values <= threshold
        for i in range(len(values) - 2):
            if below[i : i + 3].all():
                return float(steps[i])
        return float("nan")

    result = dict.fromkeys(
        ("init50", "skip50", "skip75", "skip25", "auc", "final", "stable50"),
        float("nan"),
    )
    if errors[0] > BASELINE_EPS:
        result["init50"] = crossing(errors / errors[0], 0.5)
    if skip <= BASELINE_EPS:
        return result
    ratios = errors / skip
    for reduction in (25, 50, 75):
        result[f"skip{reduction}"] = crossing(ratios, 1 - reduction / 100)
    if len(steps) > 1:
        result["auc"] = float(
            np.sum(np.diff(steps) * (ratios[1:] + ratios[:-1]) * 0.5)
            / (steps[-1] - steps[0])
        )
    result["final"] = float(ratios[-5:].mean())
    suffix_below = np.logical_and.accumulate((ratios <= 0.5)[::-1])[::-1]
    candidates = np.flatnonzero(suffix_below[:-2])
    if candidates.size:
        result["stable50"] = float(steps[candidates[0]])
    return result
