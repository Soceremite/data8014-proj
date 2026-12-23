"""Recompute all native gates and count each condition and seed once."""

import json
from pathlib import Path

import pandas as pd

from scripts.siyi_fourier_eval import audit
from scripts.siyi_loss import check

ROOT = Path("results")


def main():
    rows = []
    for path in sorted((ROOT / "siyi_fourier").glob("*/done.json")):
        r = audit(path.parent)
        rows.append(
            [
                "RQ2",
                path.parent.name.rsplit("_", 1)[0],
                r["seed"],
                r["stop"],
                r["score"],
                r["status"],
                str(path),
            ]
        )
    for group, folder, pattern, val in [
        ("RQ1", "siyi_axis", "*/result.json", "curves.csv"),
        ("RQ3", "siyi_nl2", "*/*/check.json", "validation.csv"),
        ("RQ3", "siyi_nl2_long", "*/*/check.json", "validation.csv"),
    ]:
        for path in sorted((ROOT / folder).glob(pattern)):
            r = json.loads(path.read_text())
            a = check(
                pd.read_csv(path.parent / "train.csv"), pd.read_csv(path.parent / val)
            )
            assert abs(a["score"] - r["score"]) < 1e-8
            rows.append(
                [
                    group,
                    r["arm"],
                    r["seed"],
                    r["budget"],
                    a["score"],
                    a["status"],
                    str(path),
                ]
            )
    df = pd.DataFrame(
        rows, columns=["rq", "arm", "seed", "step", "score", "status", "record"]
    )
    v = (
        df.sort_values("step")
        .groupby(["rq", "arm", "seed"])
        .tail(1)
        .sort_values(["rq", "arm", "seed"])
    )
    assert len(v) == 108 and v.status.eq("converged").all()
    v.to_csv(ROOT / "siyi_features" / "certified.csv", index=False)
    print(
        v.groupby("rq").agg(
            {"step": ["count", "sum"], "score": ["max", lambda x: (x < 0.005).sum()]}
        )
    )
    print(
        "Total updates including replacements and cold replication",
        df.step.sum() + 20000,
    )


if __name__ == "__main__":
    main()
