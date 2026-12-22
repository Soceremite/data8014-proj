"""Boundary, censoring and reference sensitivity checks for convergence scores."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.analysis.siyi_metrics import summarize


def test_crossing_rebound_and_stable_window():
    result = summarize([1, 0.5, 0.4, 0.3, 0.8, 0.4, 0.3, 0.2], 1, np.arange(8) * 10)
    assert result["skip50"] == 10
    assert result["stable50"] == 50
    assert result["skip25"] == 10
    assert np.isnan(result["skip75"])
    assert result["final"] == pytest.approx(0.4)


def test_reference_changes_crossing_without_changing_curve():
    errors = [2, 0.9, 0.8, 0.7, 0.4, 0.3, 0.2]
    result = summarize(errors, 1, np.arange(7))
    assert result["init50"] == 1
    assert result["skip50"] == 4
    assert result["skip25"] == 3
    assert np.isnan(result["skip75"])


def test_auc_uses_actual_elapsed_time():
    result = summarize([1, 0.5, 0], 1, [0, 1, 10])
    assert result["auc"] == pytest.approx(0.3)
    assert result["final"] == pytest.approx(0.5)


def test_near_zero_baselines_are_not_clamped():
    result = summarize([1, 0.4, 0.3, 0.2], 1e-14, [0, 1, 2, 3])
    assert result["init50"] == 1
    assert all(np.isnan(value) for key, value in result.items() if key != "init50")
    assert np.isnan(summarize([0, 0, 0], 1, [0, 1, 2])["init50"])


def test_short_window_cannot_establish_three_point_crossing():
    result = summarize([0.1], 1, [0])
    assert result["final"] == 0.1
    assert all(np.isnan(value) for key, value in result.items() if key != "final")


@pytest.mark.parametrize(
    "errors,skip,steps",
    [
        ([], 1, []),
        ([1, 2], 1, [0]),
        ([[1]], 1, [0]),
        ([1, -1], 1, [0, 1]),
        ([1, np.nan], 1, [0, 1]),
        ([1, 1], 1, [0, 0]),
        ([1, 1], 1, [1, 0]),
        ([1], np.nan, [0]),
        ([1], -1, [0]),
        ([1], [1], [0]),
    ],
)
def test_reject_invalid_inputs(errors, skip, steps):
    with pytest.raises(ValueError):
        summarize(errors, skip, steps)
