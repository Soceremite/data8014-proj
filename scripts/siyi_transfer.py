"""Direct-x0 MSE transfer probes. Positive transfer means reduced target risk."""

import copy
from pathlib import Path

import numpy as np
import torch

from src.utils.seed import derive_seed, make_torch_generator


def probe(model, opt, dist, seed, arm, k, out, train_data=None):
    """Save target-row/source-column matrices; forks at k=800 for A0/AH/AL.

    All computations use clones and private generators. Virtual updates use
    frozen Adam second moments, without momentum, and are not actual Adam steps.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = torch.get_rng_state().clone()
    state = {n: t.detach().clone() for n, t in model.state_dict().items()}
    work, optimizer = copy.deepcopy((model, opt))
    work.eval()
    gen = make_torch_generator(derive_seed(seed, "transfer_validation"))
    x = dist.sample(128, generator=gen)
    eps = torch.randn(x.shape, generator=gen)
    u = torch.rand(128, generator=gen)
    sigmas = [
        torch.exp(np.log(0.01) + np.log(8000.0) * (b + u) / 10) for b in range(10)
    ]
    ys = [x + s[:, None] * eps for s in sigmas]
    targets = [dist.posterior_mean(y, s).float() for y, s in zip(ys, sigmas)]

    def evaluate(net, oracle=True):
        with torch.no_grad():
            return np.array(
                [
                    float((net.forward_F(y, s) - (t if oracle else x)).square().mean())
                    for y, s, t in zip(ys, sigmas, targets)
                ]
            )

    before = evaluate(work)
    before_mse = evaluate(work, False)
    params = list(work.parameters())
    grads = []
    gradient_gen = make_torch_generator(derive_seed(seed, "transfer_fork"))
    gx = (
        dist.sample(64, generator=gradient_gen)
        if train_data is None
        else train_data[torch.randint(len(train_data), (64,), generator=gradient_gen)]
    )
    ge = torch.randn(gx.shape, generator=gradient_gen)
    gu = torch.rand(64, generator=gradient_gen)
    for source in range(10):
        s = torch.exp(np.log(0.01) + np.log(8000.0) * (source + gu) / 10)
        y = gx + s[:, None] * ge
        work.zero_grad(set_to_none=True)
        (work.forward_F(y, s) - gx).square().mean().backward()
        grads.append(
            [
                torch.zeros_like(p) if p.grad is None else p.grad.detach().clone()
                for p in params
            ]
        )
    flat = torch.stack([torch.cat([g.flatten() for g in gs]) for gs in grads])
    normalized = torch.nn.functional.normalize(flat, dim=1)
    cosine = (normalized @ normalized.T).numpy()
    virtual = np.zeros((10, 10))
    virtual_mse = np.zeros((10, 10))
    base = copy.deepcopy(work.state_dict())
    for source in range(10):
        work.load_state_dict(base)
        with torch.no_grad():
            for group in optimizer.param_groups:
                beta2 = group["betas"][1]
                for p in group["params"]:
                    idx = next(i for i, q in enumerate(params) if q is p)
                    st = optimizer.state.get(p, {})
                    step = float(st.get("step", 0))
                    if step and "exp_avg_sq" in st:
                        denom = (st["exp_avg_sq"] / (1 - beta2**step)).sqrt() + group[
                            "eps"
                        ]
                    else:
                        denom = torch.ones_like(p)
                    p.addcdiv_(grads[source][idx], denom, value=-group["lr"])
        virtual[:, source] = before - evaluate(work)
        virtual_mse[:, source] = before_mse - evaluate(work, False)
    results = {
        "before": before,
        "before_mse": before_mse,
        "cosine": cosine,
        "virtual": virtual,
        "virtual_mse": virtual_mse,
        "orientation": "target_rows_source_columns",
        "prediction": "direct_x0_plain_mse",
        "virtual_method": "frozen_second_moment_no_momentum",
    }
    if k == 800 and arm in ("A0", "AH", "AL"):
        actual = np.empty((2, 10, 4))
        actual_mse = np.empty_like(actual)
        for column, source in enumerate((1, 4, 8, -1)):
            fork, fork_opt = copy.deepcopy((model, opt))
            fork.train()
            train_gen = make_torch_generator(derive_seed(seed, "transfer_fork"))
            for step in range(1, 21):
                xb = (
                    dist.sample(64, generator=train_gen)
                    if train_data is None
                    else train_data[
                        torch.randint(len(train_data), (64,), generator=train_gen)
                    ]
                )
                e = torch.randn(xb.shape, generator=train_gen)
                v = torch.rand(64, generator=train_gen)
                s = torch.exp(
                    np.log(0.01)
                    + np.log(8000.0) * ((source + v) / 10 if source >= 0 else v)
                )
                fork_opt.zero_grad(set_to_none=True)
                (fork.forward_F(xb + s[:, None] * e, s) - xb).square().mean().backward()
                fork_opt.step()
                if step in (1, 20):
                    fork.eval()
                    j = 0 if step == 1 else 1
                    actual[j, :, column] = before - evaluate(fork)
                    actual_mse[j, :, column] = before_mse - evaluate(fork, False)
                    fork.train()
        results.update(
            actual=actual,
            actual_mse=actual_mse,
            source_bins=np.array([2, 5, 9, 0]),
            actual_steps=np.array([1, 20]),
        )
    assert torch.equal(rng, torch.get_rng_state())
    assert all(torch.equal(state[n], t) for n, t in model.state_dict().items())
    np.testing.assert_allclose(cosine, cosine.T, atol=1e-6)
    assert all(
        np.isfinite(v).all() for v in results.values() if isinstance(v, np.ndarray)
    )
    np.savez_compressed(out / f"transfer_{k}.npz", **results)
    return results


def plot(root):
    """Write one matrix figure per recorded probe; returns generated paths."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths = []
    for path in Path(root).rglob("transfer_*.npz"):
        with np.load(path) as d:
            fields = ["cosine", "virtual"] + (["actual"] if "actual" in d else [])
            fig, axes = plt.subplots(
                1, len(fields), figsize=(5 * len(fields), 4), layout="constrained"
            )
            for ax, key in zip(axes, fields):
                z = d[key][-1] if key == "actual" else d[key]
                vmax = max(float(np.abs(z).max()), 1e-12)
                im = ax.imshow(
                    z, origin="lower", cmap="RdBu", vmin=-vmax, vmax=vmax, aspect="auto"
                )
                ax.set(title=key, xlabel="Source bin", ylabel="Target bin")
                ax.set_yticks(range(10), range(1, 11))
                ax.set_xticks(
                    range(z.shape[1]),
                    [2, 5, 9, "mix"] if key == "actual" else range(1, 11),
                )
                fig.colorbar(im, ax=ax)
            fig.suptitle(f"{path.parent.name} / {path.stem} / positive = improvement")
            output = path.with_suffix(".png")
            fig.savefig(output, dpi=140)
            plt.close(fig)
            paths.append(output)
    return paths


def report(root):
    """Aggregate seed-level descriptive transfer summaries and mean matrices."""
    import matplotlib
    import pandas as pd

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows, matrices = [], {}
    for path in Path(root).rglob("transfer_*.npz"):
        arm, seed = path.parent.name.rsplit("_", 1)
        k = int(path.stem.split("_")[-1])
        with np.load(path) as d:
            for key in ("virtual", "actual"):
                if key not in d:
                    continue
                z = d[key][-1] if key == "actual" else d[key]
                selected = (
                    ~np.eye(10, dtype=bool)
                    if key == "virtual"
                    else np.ones_like(z, dtype=bool)
                )
                if key == "actual":
                    selected[:, 3] = False
                    selected[[1, 4, 8], [0, 1, 2]] = False
                rows.append(
                    {
                        "arm": arm,
                        "seed": int(seed),
                        "step": k,
                        "method": key,
                        "mean_transfer": z[selected].mean(),
                        "negative_sign_fraction": (z[selected] < 0).mean(),
                        "pairs": selected.sum(),
                    }
                )
                matrices.setdefault((arm, k, key), []).append(z)
    table = pd.DataFrame(rows)
    table.to_csv(Path(root) / "transfer.csv", index=False)
    chosen = [(a, k, m) for (a, k, m) in matrices if m == "actual"]
    if not chosen:
        chosen = list(matrices)
    if chosen:
        fig, axes = plt.subplots(
            1,
            len(chosen),
            figsize=(5 * len(chosen), 4),
            layout="constrained",
            squeeze=False,
        )
        for ax, key in zip(axes.ravel(), chosen):
            z = np.mean(matrices[key], axis=0)
            bound = max(float(np.abs(z).max()), 1e-12)
            im = ax.imshow(
                z, origin="lower", aspect="auto", cmap="RdBu", vmin=-bound, vmax=bound
            )
            ax.set(
                title=f"{key[0]} / step {key[1]} / {key[2]}",
                xlabel="Source",
                ylabel="Target noise bin",
            )
            ax.set_yticks(range(10), range(1, 11))
            ax.set_xticks(
                range(z.shape[1]), [2, 5, 9, "mix"] if z.shape[1] == 4 else range(1, 11)
            )
            fig.colorbar(im, ax=ax)
        fig.suptitle("Seed mean transfer / positive = target risk decrease")
        fig.savefig(Path(root) / "transfer.png", dpi=150)
        plt.close(fig)
    return table
