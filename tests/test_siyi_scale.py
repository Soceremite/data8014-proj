"""Checks for the fresh scale protocol, independent of saved trajectories."""

from types import SimpleNamespace

import torch

from scripts.siyi_scale import decision, replay, setup


def test_stopping_requires_both_three_window_ranges():
    assert (
        decision([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]) == "local_plateau"
    )
    assert decision([[1.0, 1.0, 1.0], [1.0, 0.94, 1.0], [1.0, 0.88, 1.0]]) == "extend"
    assert (
        decision([[1.0, 1.0, 1.0], [1.4, 1.0, 0.9], [1.4, 1.0, 0.8]]) == "overfit_risk"
    )


def test_pairing_and_nonrepeating_blocks():
    idx, eps, s, order = replay(401, "A0")
    for arm in ("AH", "AL"):
        a, b, c, p = replay(401, arm)
        assert all(
            torch.equal(x, y)
            for x, y in [(a, idx), (b, eps), (c, s), (p[-12800:], order[-12800:])]
        )
        assert torch.equal((p // 6400).bincount(), torch.full((10,), 6400))
    assert not torch.equal(eps, replay(1401, "A0")[1])


def test_controlled_size_and_width():
    def make(arm, n, width):
        return setup(
            SimpleNamespace(arm=arm, n=n, seed=401, width=width, norm=1, gamma=1.5)
        )

    data, _, m = make("A0", 5000, 256)
    big, _, same = make("N20", 20000, 256)
    _, _, wide = make("Large", 20000, 512)
    assert torch.equal(data["train"], big["train"][:5000])
    assert torch.equal(data["val_target"], big["val_target"])
    assert all(torch.equal(x, y) for x, y in zip(m.parameters(), same.parameters()))
    assert sum(p.numel() for p in wide.parameters()) == 1417792
