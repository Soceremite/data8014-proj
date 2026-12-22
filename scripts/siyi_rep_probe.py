"""Frozen representation probes for direct-x0 GMM experiments."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from src.extensions.ext_rep_geometry import (
    extract_hidden_features,
    mcr2_rate_reduction,
    sample_gmm_with_labels,
)


def classify(train, target, test, labels):
    """Fixed L2 multinomial logistic probe, train-only standardization."""
    mean, std = train.mean(0), train.std(0).clamp_min(1e-5)
    a, b = (train - mean) / std, (test - mean) / std
    w = torch.zeros(a.shape[1], 8, requires_grad=True)
    bias = torch.zeros(8, requires_grad=True)
    opt = torch.optim.LBFGS(
        [w, bias], max_iter=60, line_search_fn="strong_wolfe", tolerance_grad=1e-6
    )

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(a @ w + bias, target) + 0.01 * w.square().sum() / 2
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        logits = b @ w + bias
        return float((logits.argmax(1) == labels).float().mean()), float(
            F.cross_entropy(logits, labels)
        )


def cka(a, b):
    a, b = a - a.mean(0), b - b.mean(0)
    return float(
        (a.T @ b).square().sum()
        / ((a.T @ a).norm() * (b.T @ b).norm()).clamp_min(1e-20)
    )


def ridge_decode(features, target, train_n=1024):
    """Ridge MSE and variance-weighted R2, train-only centering/scaling."""
    a, b = features[:train_n].double(), features[train_n:].double()
    mean, std = a.mean(0), a.std(0).clamp_min(1e-5)
    a, b = (a - mean) / std, (b - mean) / std
    y, test = target[:train_n].double(), target[train_n:].double()
    ym = y.mean(0)
    coef = torch.linalg.solve(
        a.T @ a / train_n + 0.01 * torch.eye(a.shape[1]), a.T @ (y - ym) / train_n
    )
    mse = ((b @ coef + ym - test) ** 2).mean()
    denominator = ((test - ym) ** 2).mean()
    return float(mse), float(1 - mse / denominator.clamp_min(1e-20))


@torch.no_grad()
def secondary(model, y, sigma):
    from src.models.linear_fixed import _edm_coeffs

    dev = next(model.parameters()).device
    cin, _, _, cn, _ = _edm_coeffs(
        sigma.to(dev), model.sigma_data, y.ndim, dev, y.dtype
    )
    bb = model.backbone
    h = bb.in_proj(cin * y.to(dev))
    time = bb.time_emb(cn)
    result = {}
    for j, block in enumerate(bb.blocks):
        h = block(h, time)
        if j == 0:
            result["shallow"] = h.cpu()
        if j == max(0, len(bb.blocks) // 2 - 1):
            result["middle"] = h.cpu()
    return result


def measure(model, dist, seed, k, out):
    """Write fixed-sample per-noise probes. Call at k=0 before later steps."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    state = torch.random.get_rng_state().clone()
    mode = model.training
    x, c = sample_gmm_with_labels(dist, 1536, seed + 910000)
    eps = torch.randn(x.shape, generator=torch.Generator().manual_seed(seed + 920000))
    train_n = 1024
    _rows, raw = {}, {}
    previous = sorted(
        out.glob("rep_features_*.npz"), key=lambda p: int(p.stem.split("_")[-1])
    )
    previous = [p for p in previous if int(p.stem.split("_")[-1]) < k]
    init = np.load(out / "rep_features_0.npz") if k else None
    last = np.load(previous[-1]) if previous else None
    records = []
    decoding = []
    for i in range(10):
        sigma = 0.01 * 8000 ** ((i + 0.5) / 10)
        y = x + sigma * eps
        s = torch.full((len(x),), sigma)
        with torch.no_grad():
            hidden = extract_hidden_features(model, y, s).cpu().float()
        raw[f"bin{i}"] = hidden[train_n:].numpy()
        layers = [("input", y), ("hidden", hidden)]
        if k in (100, 1000):
            layers.extend(secondary(model, y, s).items())
        for name, z in layers:
            if name in ("shallow", "middle"):
                raw[f"{name}_bin{i}"] = z[train_n:].numpy()
            if out.name.startswith("G0"):
                for target_name, target in [("x0", x), ("epsilon", eps)]:
                    mse, r2 = ridge_decode(z, target, train_n)
                    decoding.append(
                        {
                            "seed": seed,
                            "step": k,
                            "bin": i + 1,
                            "sigma": sigma,
                            "layer": name,
                            "target": target_name,
                            "mse": mse,
                            "r2": r2,
                        }
                    )
            acc, ce = classify(
                z[:train_n].detach(), c[:train_n], z[train_n:].detach(), c[train_n:]
            )
            reduction = mcr2_rate_reduction(z[train_n:], c[train_n:])["Delta_R"]
            records.append(
                {
                    "seed": seed,
                    "step": k,
                    "bin": i + 1,
                    "sigma": sigma,
                    "layer": name,
                    "accuracy": acc,
                    "cross_entropy": ce,
                    "delta_R": reduction,
                    "cka_init": cka(z[train_n:], torch.from_numpy(init[f"bin{i}"]))
                    if init is not None and name == "hidden"
                    else (1.0 if name == "hidden" else np.nan),
                    "cka_previous": cka(z[train_n:], torch.from_numpy(last[f"bin{i}"]))
                    if last is not None and name == "hidden"
                    else np.nan,
                }
            )
    if decoding:
        pd.DataFrame(decoding).to_csv(out / f"decode_{k}.csv", index=False)
    pd.DataFrame(records).to_csv(out / f"rep_{k}.csv", index=False)
    np.savez_compressed(out / f"rep_features_{k}.npz", **raw)
    if init is not None:
        init.close()
    if last is not None:
        last.close()
    model.train(mode)
    assert torch.equal(state, torch.random.get_rng_state()), (
        "Probe changed training RNG"
    )


def report(root):
    """Aggregate six G0/G1 runs and plot actual probe trajectories."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    root = Path(root)
    tables = []
    for path in sorted(root.glob("G[01]_*/rep_*.csv")):
        d = pd.read_csv(path)
        d["arm"] = path.parent.name.split("_")[0]
        tables.append(d)
    if not tables:
        return None
    data = pd.concat(tables, ignore_index=True)
    data.to_csv(root / "representation.csv", index=False)
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), layout="constrained")
    for row, arm in enumerate(["G0", "G1"]):
        d = data.query('arm==@arm and layer=="hidden"')
        for j, metric in enumerate(["accuracy", "cross_entropy", "delta_R"]):
            ax = axes[row, j]
            for k, g in d.groupby("step"):
                mean = g.groupby("bin")[metric].mean()
                ax.plot(mean.index, mean.values, label=str(k), marker=".", lw=1)
            ax.set(title=f"{arm} {metric}", xlabel="Noise bin", ylabel=metric)
            if not d.empty:
                ax.legend(fontsize=7, ncol=2)
    fig.savefig(root / "representation.png", dpi=160)
    plt.close(fig)
    baseline = data.query("step==0")[
        ["arm", "seed", "bin", "layer", "cross_entropy"]
    ].rename(columns={"cross_entropy": "initial_ce"})
    gains = data.merge(
        baseline, on=["arm", "seed", "bin", "layer"], validate="many_to_one", how="left"
    )
    gains["ce_gain"] = gains.initial_ce - gains.cross_entropy
    gains.to_csv(root / "representation_gains.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for arm, d in gains.query('layer=="hidden"').groupby("arm"):
        for metric, ax in zip(["ce_gain", "cka_init"], axes):
            for seed, g in d.groupby("seed"):
                curve = g.groupby("step")[metric].mean()
                ax.plot(curve.index, curve.values, label=f"{arm} {seed}")
            ax.set(xlabel="Training update", ylabel=metric)
            ax.legend(fontsize=7)
    fig.savefig(root / "representation_dynamics.png", dpi=160)
    plt.close(fig)
    decpaths = sorted(root.glob("G0_*/decode_*.csv"))
    if decpaths:
        dec = pd.concat([pd.read_csv(p) for p in decpaths], ignore_index=True)
        dec.to_csv(root / "representation_decoding.csv", index=False)
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
        for target, ax in zip(["x0", "epsilon"], axes):
            for step, g in dec.query('layer=="hidden" and target==@target').groupby(
                "step"
            ):
                line = g.groupby("bin").r2.mean()
                ax.plot(line.index, line.values, label=str(step))
            ax.set(xlabel="Noise bin", ylabel="Held-out R2", title=target)
            ax.legend(fontsize=7, ncol=2)
        fig.savefig(root / "representation_decoding.png", dpi=160)
        plt.close(fig)
    return gains
