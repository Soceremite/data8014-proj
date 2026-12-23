"""Cold double-budget repeat of the only RQ2 run outside the 10k gate."""

import numpy as np
import torch

from scripts import siyi_fourier as exp
from scripts.siyi_fourier_eval import audit

if __name__ == "__main__":
    root = exp.ROOT
    exp.ROOT = root / "recheck"
    name = "cnn_reverse_exp_611"
    exp.train(("cnn", "reverse", "exp", 611))
    old = root / name
    new = exp.ROOT / name
    assert audit(new)["stop"] == 20000
    for field in ["loss", "risk", "step"]:
        np.testing.assert_array_equal(
            np.load(old / "risk.npz")[field], np.load(new / "risk.npz")[field]
        )
    for k in [0, 10000, 20000]:
        a, b = [torch.load(f / f"{k}.pt", weights_only=True) for f in [old, new]]
        assert all(torch.equal(a[key], b[key]) for key in a)
    (new / "verified.txt").write_text(
        "Exact loss, step and risk replication. Weights match at 0, 10k, 20k.\n"
    )
