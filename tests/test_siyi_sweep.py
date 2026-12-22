import pytest
import torch

from scripts.siyi_sweep import measure, noise, objective
from src.extensions.siyi_models import make_model, predict


@pytest.mark.parametrize("name", ["x0_matched", "eps_matched"])
def test_matched_loss_decoded(name):
    model = make_model("m3")
    s = torch.tensor([0.02, 0.5, 1.0, 7.0, 65.0])
    x, eps = torch.randn(2, 5, 64)
    y = x + s[:, None] * eps
    decoded = predict(model, name.split("_")[0], y, s)
    expected = ((decoded - x).square() / (1 + s[:, None].square())).mean()
    torch.testing.assert_close(objective(model, name, y, x, s, eps), expected)


def test_projection_separates_gain_and_residual():
    ideal = torch.ones(10, 2, 64)
    delta = 0.5 * ideal
    delta[:, 0] += 1
    delta[:, 1] -= 1
    error, residual, skip = measure(delta, ideal)
    torch.testing.assert_close(error, 1.25 * skip)
    torch.testing.assert_close(residual, skip)
    assert skip.shape == (4, 10)


def test_curriculum_is_reversed_and_balanced():
    u = (torch.arange(1000, dtype=torch.float64) + 0.5) / 1000
    a = noise(u, "low_first", 500)
    b = noise(u, "low_first", 501)
    assert (a < 0.8**0.5).sum() == 850
    assert (b < 0.8**0.5).sum() == 150
    torch.testing.assert_close(a, noise(u, "high_first", 501))
    torch.testing.assert_close(b, noise(u, "high_first", 500))
