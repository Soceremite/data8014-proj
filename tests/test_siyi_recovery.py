import numpy as np
import pandas as pd
import torch

from scripts.siyi_recovery import decode, objective, schedule
from scripts.siyi_recovery_report import median_including_misses, time_to


def test_decoding():
    g = torch.Generator().manual_seed(56)
    x = torch.randn(6, 64, generator=g, dtype=torch.float64)
    e = torch.randn(6, 64, generator=g, dtype=torch.float64)
    s = torch.logspace(-2, 1.9, 6, dtype=torch.float64)
    t = s[:, None]
    y = x + t * e
    v = (e - t * x) / (1 + t * t).sqrt()
    for arm, f in [
        ("Eps", e),
        ("EpsX", e),
        ("V", v),
        ("VX", v),
        ("Out", -v),
        ("EH", -v),
    ]:
        torch.testing.assert_close(decode(arm, y, s, f), x)
        assert objective(arm, x, e, s, f, y) < 1e-20
    torch.testing.assert_close(
        objective("EH", x, e, s, -v + 0.1, y), objective("V", x, e, s, v - 0.1, y)
    )
    torch.testing.assert_close(
        objective("VX", x, e, s, v - 0.1, y), objective("Out", x, e, s, -v + 0.1, y)
    )


def test_schedules():
    u = torch.linspace(0.00005, 0.99995, 10000, dtype=torch.float64)
    s = 0.01 * 8000**u
    for a in ["Linear", "Cosine", "Low", "High", "LogNormal"]:
        y = schedule(a, s)
        assert (y >= 0.00999).all() and (y <= 80.001).all() and (y.diff() > 0).all()
    for a, f in [("Low", 0.8), ("High", 0.2)]:
        below = schedule(a, s) < 0.01 * 8000**0.5
        assert abs(below.double().mean().item() - f) < 0.001
        weights = torch.where(below, 0.5 / f, 0.5 / (1 - f))
        assert abs(weights.mean().item() - 1) < 1e-5
    linear_u = (s - 0.01) / 79.99
    cos_u = torch.acos(1 - 2 * linear_u) / torch.pi
    torch.testing.assert_close(schedule("Linear", 0.01 * 8000**linear_u), s)
    torch.testing.assert_close(schedule("Cosine", 0.01 * 8000**cos_u), s)


def test_horizons():
    hit = [True, False, True, True, True, False, True, True]
    t = np.arange(8)
    assert time_to(t, hit, "first") == 0
    assert time_to(t, hit, "three") == 2
    assert np.isnan(time_to(t, hit, "sustained"))
    assert median_including_misses(pd.Series([1, 3, np.nan])) == 3
    assert np.isnan(median_including_misses(pd.Series([1, np.nan, np.nan])))
