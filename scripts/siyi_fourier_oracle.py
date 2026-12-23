"""Population loss penalty for a local estimator relative to the full posterior."""

import numpy as np
import pandas as pd
import torch

from scripts.siyi_fourier import ROOT, SEEDS, basis, gen, sigma, spectrum
from src.engine.sampler import heun_ode_sample


def main():
    torch.set_num_threads(1)
    rows = []
    U = basis().double()
    for seed in SEEDS:
        for case in ["natural", "reverse", "flat", "shuffle"]:
            p = spectrum(case, seed).double()
            cov = (U * p) @ U.T
            idx = torch.arange(-4, 5) % 64

            def oracle(y, s, p=p):
                return (
                    ((y.double() @ U) * p / (p + s[:, None].double().square())) @ U.T
                ).float()

            x = heun_ode_sample(oracle, 1024, 64, 0.01, 80.0, generator=gen(seed + 700))
            pw = (
                ((x.double() @ U).var(0)[1:-1] / p[1:-1])
                .reshape(-1, 2)
                .mean(1)
                .log()
                .abs()
            )
            penalty = []
            for s in sigma((torch.arange(10) + 0.5) / 10, "exp").double():
                c = cov[idx, 0]
                local = cov[0, 0] - c @ torch.linalg.solve(
                    cov[idx][:, idx] + s.square() * torch.eye(9, dtype=torch.float64), c
                )
                full = (s.square() * p / (p + s.square())).mean()
                penalty.append((local - full).item())
            assert min(penalty) > -1e-6
            obs = np.load(ROOT / f"cnn_{case}_exp_{seed}" / "risk.npz")
            actual = obs["risk"][obs["step"] == 10000].mean()
            rows.append(
                [
                    seed,
                    case,
                    np.mean(penalty),
                    actual,
                    pw[:14].mean().item(),
                    pw[-14:].mean().item(),
                ]
            )
    df = pd.DataFrame(
        rows,
        columns=[
            "seed",
            "case",
            "local_penalty",
            "cnn_risk",
            "oracle_low",
            "oracle_high",
        ],
    )
    df.to_csv(ROOT / "oracle.csv", index=False)
    print(df.groupby("case").median())


if __name__ == "__main__":
    main()
