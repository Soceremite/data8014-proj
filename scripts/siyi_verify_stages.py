"""Independent post-run checks and descriptive sensitivity tables."""

import json

import numpy as np
import pandas as pd
import torch

from scripts.siyi_execute import PLAN, ROOT, SAVE, replay, setup, sha


def main():
    torch.set_num_threads(1)
    plan = pd.read_csv(PLAN)
    assert plan.status.eq("complete").all() and plan.updates.sum() == 39720
    assert plan.run_id.is_unique
    checks = []
    times = []
    moments = []
    for r in plan.itertuples():
        if r.phase == "P1-fork":
            assert r.parent.endswith("@800")
            f = np.load(ROOT / "P1" / r.parent.split("@")[0] / "transfer_800.npz")
            assert f["actual"].shape == (2, 10, 4)
            continue
        out = ROOT / r.phase / r.run_id
        meta = json.loads((out / "run.json").read_text())
        a = np.load(out / "trajectory.npz")
        idx, e, s, order = replay(r.seed, r.arm)
        assert sha(idx, s, e) == meta["triples"] and sha(order) == meta["sequence"]
        assert np.array_equal(s[order].numpy(), a["sigma"])
        assert np.array_equal(order.numpy(), a["order"])
        assert meta["target"] == r.target
        assert np.isfinite(a["loss"]).all()
        bins = order.numpy() // 6400
        assert np.all(np.bincount(bins) == 6400)
        assert np.all(np.bincount(bins[-12800:]) == 1280)
        for k in SAVE:
            path = out / "ckpts" / f"{k}.pt"
            assert path.stat().st_size > 1000000
        if r.phase == "P1":
            g = np.load(out / "generation.npz")
            if r.arm in ["AH", "AL", "A0"]:
                assert np.array_equal(
                    np.load(ROOT / "P1" / f"A0_{r.seed}" / "trajectory.npz")["order"][
                        -12800:
                    ],
                    order[-12800:].numpy(),
                )
            for name, sl in [("head", slice(4)), ("tail", slice(32, 64))]:
                z = np.abs(np.log(g["variance"][:, sl] / a["lam"][sl])).mean(1)
                for ratio in (1.5, 2):
                    ok = z <= np.log(ratio)
                    first = g["step"][ok]
                    stable = g["step"][np.logical_and.accumulate(ok[::-1])[::-1]]
                    times.append(
                        [
                            r.arm,
                            r.seed,
                            name,
                            ratio,
                            bool(ok[0]),
                            first[0] if len(first) else None,
                            stable[0] if len(stable) >= 2 else None,
                            z[-1],
                        ]
                    )
        if r.arm in ("AN", "A0"):
            data, d, _, _ = setup(r)
            x = data["train"].double()
            moments.append(
                [
                    r.arm,
                    r.seed,
                    x.mean(0).norm().item(),
                    ((x.T.cov() - d.Sigma).norm() / d.Sigma.norm()).item(),
                ]
            )
        checks.append(
            [
                r.run_id,
                meta["target"],
                len(a["step"]),
                len(SAVE),
                meta["train_seconds"],
                json.loads((out / "done.json").read_text())["probe_seconds"],
                meta["script"],
            ]
        )
    pd.DataFrame(
        checks,
        columns=[
            "run",
            "target",
            "eval_points",
            "snapshots",
            "train_seconds",
            "probe_seconds",
            "script_sha256",
        ],
    ).to_csv(ROOT / "validation.csv", index=False)
    pd.DataFrame(moments, columns=["arm", "seed", "mean_norm", "cov_rel_error"]).to_csv(
        ROOT / "P2/moments.csv", index=False
    )
    t = pd.DataFrame(
        times,
        columns=[
            "arm",
            "seed",
            "band",
            "factor",
            "initially_inside",
            "first",
            "sustained_final_two_or_more",
            "end_error",
        ],
    )
    t.to_csv(ROOT / "P1/generation_times.csv", index=False)
    print(
        t.query("factor==2")
        .groupby(["arm", "band"])
        .agg(
            {
                "first": ["median", "count"],
                "sustained_final_two_or_more": "count",
                "initially_inside": "sum",
            }
        )
    )
    for phase in ["P1", "P2", "P3"]:
        table = pd.read_csv(ROOT / phase / "curves.csv")
        table["epochs"] = table.step * 64 / 5000
        table.to_csv(ROOT / phase / "curves.csv", index=False)
        if phase == "P2":
            table = pd.concat(
                [table, pd.read_csv(ROOT / "P1/curves.csv").query('arm=="A0"')]
            )
        arms = {
            "P1": [
                ("IE", "I"),
                ("ME", "M"),
                ("A0E", "A0"),
                ("SE", "S"),
                ("AH", "AL"),
                ("AH", "A0"),
                ("AL", "A0"),
            ],
            "P2": [("AN", "A0")],
            "P3": [("G0", "G1")],
        }[phase]
        out = []
        for a, b in arms:
            delta = table[table.arm == a].set_index(["seed", "step"]).drop(
                columns=["arm", "epochs"]
            ) - table[table.arm == b].set_index(["seed", "step"]).drop(
                columns=["arm", "epochs"]
            )
            assert delta.notna().all().all()
            out.append(delta.reset_index().assign(contrast=a + " minus " + b))
        pd.concat(out).to_csv(ROOT / phase / "paired.csv", index=False)


if __name__ == "__main__":
    main()
