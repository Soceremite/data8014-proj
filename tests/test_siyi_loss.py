import numpy as np
import pandas as pd

from scripts.siyi_loss import aggregate, check


def curve(windows):
    y = np.ones(100)
    y[-30:] = np.repeat(windows, 10)
    return pd.DataFrame({"step": np.arange(1, 101) * 100, "loss": y})


def test_loss_only():
    flat = curve([1, 1, 1])
    low = curve([1, 0.98, 0.96])
    high = curve([1, 1.02, 1.04])
    assert check(flat, flat)["status"] == "converged"
    assert check(low, flat)["status"] == "declining"
    assert check(flat, low)["status"] == "declining"
    assert check(flat, curve([1, 1.02, 1]))["status"] == "unstable"
    assert check(low, high)["status"] == "overfit_risk"
    assert check(low, high, True)["status"] != "overfit_risk"


def test_native_blocks():
    z = aggregate(np.arange(200))
    assert z.loss.tolist() == [49.5, 149.5]
    assert z.step.tolist() == [100, 200]
