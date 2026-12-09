"""Summarize held-out Exp 2 influence and optimizer alignment in archived A probes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis.exp1_analysis import audit_exp2_probes


def audit_trajectory(pilot_root: Path, output: Path) -> pd.DataFrame:
    rows = []
    for summary_path in sorted(pilot_root.glob("*/run_summary.json")):
        run = summary_path.parent
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        audit_path = run / "exp2_probe_audit.json"
        if audit_path.is_file():
            audit = json.loads(audit_path.read_text(encoding="utf-8"))
        else:
            audit = audit_exp2_probes(run, m4_mode="_m4_" in run.name, write_summary=False)
        diagnostics = pd.read_csv(run / "probe_summary.csv").set_index("step")
        for point in audit["per_ckpt"]:
            step = point["step"]
            diagnostic = diagnostics.loc[step]
            alignment = diagnostic.get("cos_precond_vs_live_adam", np.nan)
            frozen = diagnostic.get("overfit_inner_wtrain", np.nan)
            live = diagnostic.get("overfit_inner_wtrain_live_adam", np.nan)
            rows.append({
                "run": run.name, "seed": summary["seed"], "optimizer": summary["opt_type"], **point,
                "cos_frozen_vs_live_adam": alignment,
                "wtrain_sign_agreement": (
                    float(np.sign(frozen) == np.sign(live)) if np.isfinite(frozen) and np.isfinite(live)
                    else np.nan
                ),
            })
    if not rows:
        raise ValueError(f"No archived pilot runs in {pilot_root}")

    data = pd.DataFrame(rows).sort_values(["run", "step"])
    output.mkdir(parents=True, exist_ok=True)
    data.to_csv(output / "exp2_probe_trajectory.csv", index=False)
    steady = data.loc[data.step >= 1000]
    groups = steady.groupby(["run", "optimizer"], sort=True)
    result = groups.agg(
        checkpoints=("step", "size"),
        train_val_cos_first=("train_vs_val_I_cos", "first"),
        train_val_cos_last=("train_vs_val_I_cos", "last"),
        empirical_jvp_corr_mean=("emp_vs_jvp_I_corr", "mean"),
        frozen_live_adam_cos_mean=("cos_frozen_vs_live_adam", "mean"),
        frozen_live_adam_sign_agreement=("wtrain_sign_agreement", "mean"),
        finite=("all_finite", "all"),
    ).reset_index()
    result.to_csv(output / "exp2_probe_run_summary.csv", index=False)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit_trajectory(args.pilot_root, args.output)
    print(f"Audited {len(result)} archived Exp 1 pilot runs.")
    print(result.groupby("optimizer")[[
        "train_val_cos_first", "train_val_cos_last", "empirical_jvp_corr_mean",
        "frozen_live_adam_cos_mean", "frozen_live_adam_sign_agreement",
    ]].median().to_string())


if __name__ == "__main__":
    main()
