import torch

from scripts.siyi_fourier import SEEDS, basis, gen, model, spectrum
from scripts.siyi_fourier_eval import bands


def test_fourier_power():
    U = basis()
    torch.testing.assert_close(U.T @ U, torch.eye(64), atol=5e-7, rtol=1e-6)
    x = torch.randn((48, 64), generator=gen(88))
    z = x @ U
    torch.testing.assert_close(z.square().sum(1), x.square().sum(1))
    torch.testing.assert_close(
        z[:, 1:-1].reshape(48, 31, 2).square().mean(-1),
        torch.fft.rfft(x, norm="ortho")[:, 1:-1].abs().square(),
    )
    for seed in SEEDS:
        ref = spectrum("natural", seed)
        for c in ["natural", "reverse", "flat", "shuffle"]:
            p = spectrum(c, seed)
            torch.testing.assert_close(p.sum(), torch.tensor(64.0))
            assert (p[1:-1:2] == p[2:-1:2]).all()
            if c != "flat":
                torch.testing.assert_close(p.sort().values, ref.sort().values)
            if c == "shuffle":
                g = bands(c, p.numpy())
                assert all(len(g[k]) == 14 for k in g if "_" in k)
            if c == "reverse":
                torch.testing.assert_close(p, ref.flip(0))


def test_local():
    x = torch.randn((8, 64), generator=gen(90))
    s = torch.linspace(0.1, 4, 8)
    net = model("cnn", 611)
    f = net.forward_F(x, s)
    torch.testing.assert_close(net.forward_F(x.roll(5, 1), s), f.roll(5, 1))
    a = x.clone()
    a[:, 8:55] += 1
    torch.testing.assert_close(net.forward_F(a, s)[:, 0], f[:, 0])
    h = torch.nn.functional.conv1d(
        torch.nn.functional.pad(
            (x / (1 + s[:, None] ** 2).sqrt())[:, None], (4, 4), mode="circular"
        ),
        net.conv.weight[:, None],
        net.conv.bias,
    )
    u, v = net.cond(s[:, None].log() / 4).chunk(2, 1)
    out = torch.nn.functional.conv1d(
        torch.nn.functional.silu(h * (1 + u[:, :, None]) + v[:, :, None]),
        net.out.weight[:, :, None],
        net.out.bias,
    )
    torch.testing.assert_close(f, out[:, 0])
