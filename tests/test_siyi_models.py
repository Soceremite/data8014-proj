import pytest
import torch
from torch import nn

from src.extensions.siyi_models import make_model, predict


@pytest.mark.parametrize(
    "name",
    [
        "m3",
        "zero",
        "half",
        "double",
        "shallow",
        "narrow",
        "no_norm",
        "m4",
        "m1",
        "x0",
        "eps",
        "eps_matched",
        "gated",
    ],
)
def test_finite_predictions_and_gradients(name):
    torch.manual_seed(3)
    model = make_model(name)
    y = torch.randn(3, 64)
    sigma = torch.tensor([0.01, 1.0, 80.0])
    out = predict(model, name, y, sigma)
    assert out.shape == y.shape
    assert torch.isfinite(out).all()
    out.square().mean().backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


@pytest.mark.parametrize("name, factor", [("zero", 0), ("half", 0.5), ("double", 2)])
def test_head_scaling_preserves_other_weights(name, factor):
    torch.manual_seed(7)
    original = make_model("m3").state_dict()
    torch.manual_seed(7)
    changed = make_model(name).state_dict()
    for key in original:
        expected = original[key] * factor if "out_proj" in key else original[key]
        torch.testing.assert_close(changed[key], expected, rtol=0, atol=0)


def test_zero_head_is_skip_baseline():
    y = torch.randn(3, 64)
    sigma = torch.tensor([0.01, 1.0, 80.0])
    torch.testing.assert_close(
        predict(make_model("zero"), "zero", y, sigma), y / (1 + sigma[:, None].square())
    )


def test_decoding_and_architecture_controls():
    model = make_model("m3")
    y, sigma = torch.randn(3, 64), torch.tensor([0.01, 1.0, 80.0])
    f = model.forward_F(y, sigma)
    torch.testing.assert_close(predict(model, "x0", y, sigma), f)
    for name in ["eps", "eps_matched"]:
        torch.testing.assert_close(
            predict(model, name, y, sigma), y - sigma[:, None] * f
        )
    assert len(make_model("shallow").backbone.blocks) == 1
    assert make_model("narrow").width == 128
    assert not any(isinstance(m, nn.LayerNorm) for m in make_model("no_norm").modules())
    count = lambda m: sum(p.numel() for p in m.parameters())
    assert abs(count(make_model("gated")) / count(model) - 1) < 0.01
    with pytest.raises(ValueError):
        make_model("missing")
