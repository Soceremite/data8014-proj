from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scripts.siyi_strict import assess
from scripts.siyi_strict_report import replay_gate


def trace():
    t = np.arange(0, 20001, 100)
    return t, np.full((len(t), 6), 0.005)


def test_bad_band_blocks_acceptance():
    t, v = trace()
    assert assess(t, v)["stable"]
    v[:, 4] = 0.051
    assert assess(t, v)["stable"] and not assess(t, v)["accuracy"]
    v[:, 4] = 0.0001 * (1.0 - 0.65 * t / t[-1])
    assert assess(t, v)["status"] == "undertraining"


def test_rebound_and_online():
    t, v = trace()
    v[t > 16000, 0] *= 1.15
    v[t > 16000, 5] *= 0.8
    assert assess(t, v)["status"] == "overfit_risk"
    assert assess(t, v, True)["status"] == "unstable"
    v[t > 18000, 0] = 0.005
    assert assess(t, v)["status"] == "unstable"


def test_flat_window_but_trending():
    t, v = trace()
    v[:, 0] *= 1 - 0.115 * t / t[-1]
    result = assess(t, v)
    assert result["drift_risk"] < 0.03 and result["trend_risk"] < -0.03
    assert not result["stable"]


@pytest.mark.parametrize("value,status", [(0.03, "passed"), (0.1, "biased_plateau")])
def test_generation_gate(value, status):
    t, v = trace()
    decision = assess(t, v)
    decision.update(
        step=20000,
        holdout=[0.005] * 5,
        generation=[[value] * 4] * 6,
        status=status,
        accuracy=status == "passed",
    )
    frame = pd.DataFrame(
        v, columns=["risk", "b1", "b2", "b3", "b4", "train_mse"]
    ).assign(step=t)
    row = SimpleNamespace(arm="A0", seed=401, n=5000)
    assert replay_gate(frame, decision, row)["gate"] == status
    decision.update(
        generation=[[0.2] * 4] * 2 + [[0.03] * 4] * 4,
        status="undertraining",
        accuracy=True,
    )
    assert replay_gate(frame, decision, row)["gate"] == "undertraining"
