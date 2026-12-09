"""Calibrate and validate full-training-pool nearest-neighbor copy detection."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from scipy.stats import fisher_exact


@torch.no_grad()
def nearest_two(query, reference, device, *, cosine=False, chunk_size=512):
    """Return nearest distances and indices without a full query-by-reference matrix."""
    if len(reference) < 2:
        raise ValueError("The reference pool must contain at least two samples.")
    ref = reference.flatten(1).to(device, dtype=torch.float32)
    if cosine:
        ref = torch.nn.functional.normalize(ref, dim=1)
    distances, indices = [], []
    for batch in query.split(chunk_size):
        x = batch.flatten(1).to(ref)
        if cosine:
            dist = (1 - torch.nn.functional.normalize(x, dim=1) @ ref.T).clamp_min_(0)
        else:
            dist = torch.cdist(x, ref).clamp_min_(0)
        d, idx = dist.topk(2, dim=1, largest=False)
        distances.append(d.cpu())
        indices.append(idx[:, 0].cpu())
    return torch.cat(distances), torch.cat(indices)


def ratios(distances):
    # An exact match with a strictly positive second distance has ratio zero.
    # Ties between duplicate references provide no evidence of unique copying.
    return torch.where(distances[:, 1] > 0, distances[:, 0] / distances[:, 1], 1.0)


@dataclass(frozen=True)
class CopyCalibration:
    threshold: float
    control_flags: int
    control_n: int
    control_median_d1: float
    exact_recall: float
    jittered_recall: float

    @property
    def passed(self):
        return self.exact_recall >= 0.95 and self.jittered_recall >= 0.80


def calibrate_copy_detector(train, val_cal, device, generator, *, cosine=False):
    """Use disjoint calibration and control halves of val_cal."""
    if len(val_cal) < 200:
        raise ValueError("At least 200 val_cal examples are required for 1% FPR calibration.")
    val_distances, _ = nearest_two(val_cal, train, device, cosine=cosine)
    fit, control = val_distances.tensor_split(2)
    threshold = float(torch.quantile(ratios(fit), 0.01))
    median_d1 = float(control[:, 0].median())
    n_plant = min(1024, len(train))
    copies = train[torch.randperm(len(train), generator=generator)[:n_plant]].flatten(1)
    jitter = torch.randn(copies.shape, generator=generator, dtype=copies.dtype)
    if cosine:
        copies = torch.nn.functional.normalize(copies, dim=1)
        jitter -= (jitter * copies).sum(1, keepdim=True) * copies
        # In the tangent plane, rotate so the cosine distance equals the locked radius.
        cos_angle = 1 - 0.25 * median_d1
        perturbed = cos_angle * copies + (1 - cos_angle ** 2) ** 0.5 * torch.nn.functional.normalize(jitter, dim=1)
    else:
        perturbed = copies + 0.25 * median_d1 * torch.nn.functional.normalize(jitter, dim=1)
    exact_d, _ = nearest_two(copies, train, device, cosine=cosine)
    jitter_d, _ = nearest_two(perturbed, train, device, cosine=cosine)
    return CopyCalibration(
        threshold=threshold, control_flags=int((ratios(control) <= threshold).sum()),
        control_n=len(control), control_median_d1=median_d1,
        exact_recall=float((ratios(exact_d) <= threshold).float().mean()),
        jittered_recall=float((ratios(jitter_d) <= threshold).float().mean()),
    )


def evaluate_copy_detector(samples, train, calibration, device, *, cosine=False):
    distances, neighbors = nearest_two(samples, train, device, cosine=cosine)
    flagged = ratios(distances) <= calibration.threshold
    count = int(flagged.sum())
    rate = count / len(flagged)
    control_count, control_n = calibration.control_flags, calibration.control_n
    pvalue = fisher_exact(
        [[count, len(flagged) - count], [control_count, control_n - control_count]],
        alternative="greater",
    ).pvalue
    median = float(distances[flagged, 0].median()) if count else None
    unique = int(neighbors[flagged].unique().numel())
    # Require coverage of at least half of the possible identities among flagged samples.
    unique_fraction = unique / min(count, len(train)) if count else 0.0
    underfit_pass = bool(count and median < calibration.control_median_d1 and unique_fraction >= 0.5)
    return {
        "copy_rate": rate,
        "copy_excess_over_1pct": rate - 0.01,
        "copy_control_rate": control_count / control_n,
        "copy_two_sample_p": float(pvalue),
        "copy_threshold": calibration.threshold,
        "copy_exact_recall": calibration.exact_recall,
        "copy_jittered_recall": calibration.jittered_recall,
        "copy_calibration_pass": calibration.passed,
        "copy_flagged_median_d1": median,
        "copy_control_median_d1": calibration.control_median_d1,
        "copy_unique_fraction": unique_fraction,
        "copy_underfit_pass": underfit_pass,
        "copy_positive": bool(
            calibration.passed and underfit_pass and count * 100 >= 3 * len(samples) and pvalue < 0.001
        ),
    }


def sustained_onset(steps, passed, consecutive=3, cadence=None):
    """Return the first step of the first sustained positive sequence."""
    streak = []
    for step, positive in zip(steps, passed, strict=True):
        if streak and cadence is not None and step - streak[-1] != cadence:
            streak.clear()
        if not positive:
            streak.clear()
            continue
        streak.append(int(step))
        if len(streak) == consecutive:
            return streak[0]
    return None
