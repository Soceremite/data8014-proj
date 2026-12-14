"""Score Shift B prospective forecasts using pilot validation and pre-locked baselines."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from scipy.stats import rankdata, spearmanr

from src.probes.exp4_memorization import sustained_onset
from src.utils.noise import bin_expected_wf, q_bin_probs, weight_f


def canonical_history(metrics):
    return metrics.loc[(metrics.is_canonical_grid == 1) & (metrics.step % 500 == 0)].set_index("step")


def three_point_log_slope(history, step, floor):
    points = [step - 1000, step - 500, step]
    if any(point not in history for point in points):
        return None
    values = np.stack([history[point] for point in points])
    if not np.isfinite(values).all():
        return None
    logs = np.log(values + floor)
    # Equal spacing makes the middle point's coefficient in the OLS slope zero.
    return (logs[2] - logs[0]) / 1000


def qw_scale(noise, adam):
    q_type = noise["q_type"]
    q_probs = noise.get("q_probs")
    n_bins = noise.get("num_bins", 10)
    q = q_bin_probs(q_type, n_bins, q_probs=q_probs).numpy()
    args = {key: noise[key] for key in ("w_type", "q_type", "sigma_min", "sigma_max",
                                       "sigma_data", "qw_target_q", "q_probs",
                                       "qw_target_probs", "num_bins") if key in noise}
    scale = q * bin_expected_wf(**args).numpy()
    if adam:
        lo, hi = np.log(noise["sigma_min"]), np.log(noise["sigma_max"])
        edges = np.linspace(lo, hi, n_bins + 1)
        split = math.log(noise.get("sigma_data", 1.0) / math.sqrt(5))
        nodes, weights = np.polynomial.legendre.leggauss(32)
        second_moment = 0.0
        for left, right, p_bin in zip(edges[:-1], edges[1:], q, strict=True):
            intervals = [(left, split), (split, right)] if left < split < right else [(left, right)]
            for a, b in intervals:
                sigma = torch.tensor(np.exp((b + a) / 2 + (b - a) * nodes / 2))
                wf = weight_f(sigma=sigma, **args).numpy()
                second_moment += p_bin * (b - a) / (right - left) * np.dot(weights / 2, wf ** 2)
        scale /= math.sqrt(second_moment)
    return scale


def load_run(run):
    cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
    metrics = canonical_history(pd.read_csv(run / "metrics.csv"))
    with np.load(run / "mode_curves.npz", allow_pickle=False) as data:
        vt = dict(zip(data["steps"], data["val_target_E_vb"], strict=True))
        vp = dict(zip(data["steps"], data["val_probe_E_vb"], strict=True))
        modes = data["mode_names"].tolist()
    return cfg, metrics, vt, vp, modes


def _forecast_rows(module, run, parent=None, *, heldout=None):
    cfg, metrics, vt, vp, modes = load_run(run)
    image = cfg["data"]["domain"] == "cifar10" if "domain" in cfg["data"] else False
    common = {"seed": cfg["experiment"]["seed"], "module": module, "run": run.name}
    if parent is None:
        task = "1a"
        probes = sorted((run / "probes").glob("probe_step_*.npz"))
        horizons = (5000,) if image else (1000, 2000, 4000)
        source_cfg, source_metrics, source_vt, source_vp = cfg, metrics, vt, vp
        prefix = ""
        scale = 1
    else:
        task = "1b"
        fork_step = int(Path(cfg["experiment"]["fork_from"]).stem.rsplit("_", 1)[1])
        probes = [parent / "probes" / f"probe_step_{fork_step:07d}.npz"]
        horizons = (5000,) if image else (1000, 2000, 4000)
        source_cfg, source_metrics, source_vt, source_vp, parent_modes = load_run(parent)
        if parent_modes != modes:
            raise ValueError(f"Mode ordering differs between {parent} and {run}.")
        prefix = f'iv_{cfg["experiment"]["intervention"]}_'
        adam = cfg["optim"]["type"] in ("adam", "adamw")
        # Use the canonical bounds populated by the launcher for CIFAR-10.
        scale = qw_scale(cfg["noise"], adam) / qw_scale(source_cfg["noise"], adam)

    # Override scoring targets only. Probe history, floors, and all predictions
    # still come exclusively from the original validation/training records.
    risk = metrics.R_star.to_dict()
    if heldout is not None:
        vt, risk = heldout(run, modes)
        source_vt = vt if parent is None else heldout(parent, modes)[0]
    vp_history = {step: source_vp[step] for step in source_metrics.index if step in source_vp}
    floor = np.maximum(1e-4 * source_vp[0], 1e-15)
    train = source_metrics["train_loss"].to_dict()
    train_floor = 1e-4 * next((value for value in train.values() if np.isfinite(value) and value > 0), 1e-12)
    probe_metrics = pd.read_csv((run if parent is None else parent) / "probe_summary.csv").set_index("step")
    for probe_path in probes:
        step = int(probe_path.stem.rsplit("_", 1)[1])
        if step < 1000 or step not in vp_history or step not in source_vt:
            continue
        with np.load(probe_path, allow_pickle=False) as probe:
            if probe["mode_names"].tolist() != modes:
                raise ValueError(f"Unexpected probe mode ordering in {probe_path}.")
            q = probe["q_probs"]
            v_emp = probe[prefix + "v_hat_val_emp"]
            v_jvp = probe[prefix + "v_hat_val_jvp"]
            baseline3 = three_point_log_slope(vp_history, step, floor)
            baseline1 = three_point_log_slope(train, step, train_floor)
            audit_row = probe_metrics.loc[step]
            for horizon in horizons:
                future = step + horizon
                if future not in vt or future not in metrics.index:
                    continue
                denom = source_vp[step] + floor
                actual = np.log((vt[future] + floor) / (source_vt[step] + floor))
                baseline2 = (audit_row.baseline2_scalar_train_vel /
                             (audit_row.baseline2_train_loss + train_floor))
                predictions = {"emp": horizon * v_emp / denom, "jvp": horizon * v_jvp / denom,
                               "baseline2": np.broadcast_to(horizon * baseline2, actual.shape)}
                if baseline1 is not None:
                    predictions["baseline1"] = np.broadcast_to(horizon * baseline1, actual.shape)
                if baseline3 is not None:
                    predictions["baseline3b" if prefix else "baseline3"] = horizon * baseline3 * scale
                for model, pred in predictions.items():
                    for mi, mode in enumerate(modes):
                        for bi in range(actual.shape[1]):
                            yield dict(common, task=task, step=step, horizon=horizon, predictor=model,
                                       mode=mode, bin=bi, actual=actual[mi, bi], predicted=pred[mi, bi])
                if parent is None and cfg["data"]["n_train"] not in ("inf", None):
                    baseline3risk = three_point_log_slope(
                        source_metrics.val_probe_R_star.to_dict(), step,
                        1e-4 * source_metrics.val_probe_R_star.loc[0],
                    )
                    risk_delta = risk[future] - risk[step]
                    scores = {
                        key: horizon * float((probe[f"delta_L_val_eval_{key}"] @ q).mean())
                        for key in ("jvp", "emp")
                    }
                    scores["baseline2"] = -audit_row.baseline2_mean_offdiag_cos
                    if baseline1 is not None:
                        scores["baseline1"] = -baseline1
                    if baseline3risk is not None:
                        scores["baseline3"] = baseline3risk
                    for model, pred in scores.items():
                        yield dict(common, task="2", step=step, horizon=horizon, predictor=model,
                                   mode="risk", bin=-1, actual=float(risk_delta > 0), predicted=pred)


def phase_summary(run):
    cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
    metrics = canonical_history(pd.read_csv(run / "metrics.csv"))
    image = cfg["data"].get("domain") == "cifar10"
    tau_gen = sustained_onset(metrics.index, metrics.R_star <= (0.25 if image else 0.15) * metrics.R_star.loc[0],
                              cadence=500)
    candidate = tau_over = None
    if "train_loss_wtrain_fixed" in metrics:
        consecutive = metrics.index.to_series().diff() == 500
        deterioration = (metrics.val_loss_wtrain.diff() > 0) & (metrics.train_loss_wtrain_fixed.diff() < 0)
        candidate = sustained_onset(metrics.index, consecutive & deterioration, cadence=500)
        probe_path = run / "probe_summary.csv"
        if candidate is not None and probe_path.is_file():
            probes = pd.read_csv(probe_path).set_index("step")
            for step in range(candidate, candidate + 1001, 500):
                if step in probes.index and probes.overfit_inner_wtrain.loc[step] > 0:
                    tau_over = candidate
                    break
    offline_path = run / "offline_eval_summary.json"
    offline = json.loads(offline_path.read_text(encoding="utf-8")) if offline_path.exists() else {}
    out = {"run": run.name, "seed": cfg["experiment"]["seed"], "dist": cfg["data"].get("dist", "cifar10"),
           "n": cfg["data"]["n_train"], "width": cfg["model"].get("width"), "tau_gen": tau_gen,
           "tau_over_candidate": candidate, "tau_over": tau_over, "tau_mem": offline.get("tau_mem"),
           "offline_complete": bool(offline)}
    n = cfg["data"]["n_train"]
    if isinstance(n, int):
        for key in ("tau_gen", "tau_over", "tau_mem"):
            if isinstance(out[key], int):
                out[key + "_epochs"] = out[key] * cfg["optim"]["batch_size"] / n
    return out


def save_phase_plot(phase, path):
    """Plot the validation onset times for the complete NonGauss-4thPair pilot grid."""
    cells = [cell for cell in phase if cell["dist"] == "NonGauss-4thPair"]
    if len(cells) != 24 or not all(cell["offline_complete"] for cell in cells):
        return
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    ns = sorted({float(cell["n"]) for cell in cells})
    ws = sorted({int(cell["width"]) for cell in cells})
    if len(ns) != 6 or len(ws) != 4:
        raise ValueError("Expected a complete 6 by 4 NonGauss-4thPair phase grid.")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), constrained_layout=True)
    norm = Normalize(vmin=0, vmax=30000)
    cmap = plt.colormaps["viridis"].with_extremes(bad="#eceff3")
    for ax, key, title in zip(axes, ("tau_gen", "tau_over", "tau_mem"),
                             ("Generalization", "Overfitting", "Copying"), strict=True):
        grid = np.full((len(ws), len(ns)), np.nan)
        for cell in cells:
            value = cell[key]
            if value is not None and np.isfinite(value):
                grid[ws.index(int(cell["width"])), ns.index(float(cell["n"]))] = value
        plotted = ax.imshow(grid, origin="lower", norm=norm, cmap=cmap, aspect="auto")
        ax.set(title=title, xlabel="Training-set size N")
        ax.set_xticks(range(len(ns)), ["∞" if np.isinf(n) else f"{n:g}" for n in ns])
        ax.set_yticks(range(len(ws)), [str(w) for w in ws])
        for (row, col), value in np.ndenumerate(grid):
            if np.isfinite(value):
                shade = cmap(norm(value))
                color = "black" if sum(shade[:3]) / 3 > 0.55 else "white"
                ax.text(col, row, f"{value / 1000:g}k", ha="center", va="center", color=color, fontsize=9)
    axes[0].set_ylabel("Model width W")
    fig.colorbar(plotted, ax=axes, label="Onset update")
    fig.suptitle("NonGauss-4thPair · Pilot seed 0 · Gray cells have no verified onset")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _auc(labels, scores):
    npos = int(labels.sum())
    nneg = len(labels) - npos
    if not npos or not nneg:
        return np.nan
    return (rankdata(scores)[labels == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg)


def summarize(rows):
    key = ["seed", "module", "run", "task", "horizon", "predictor"]
    out = []
    for values, group in rows.groupby(key, sort=True):
        actual, pred = group.actual.to_numpy(), group.predicted.to_numpy()
        entry = dict(zip(key, values, strict=True), n=len(group))
        if entry["task"] == "2":
            entry["auroc"] = _auc(actual, pred)
        else:
            entry["rmse"] = np.sqrt(np.mean((pred - actual) ** 2))
            entry["spearman"] = spearmanr(actual, pred).statistic if np.ptp(pred) and np.ptp(actual) else np.nan
            centered_ss = np.square(actual - actual.mean()).sum()
            entry["r2"] = 1 - np.square(actual - pred).sum() / centered_ss if centered_ss else np.nan
        out.append(entry)
    return pd.DataFrame(out)


def primary_scores(scores):
    return scores[(scores.seed == 0) & (scores.module == "exp3") &
                  scores.task.isin(["1a", "1b"]) & (scores.horizon == 2000) &
                  scores.predictor.isin(["emp", "jvp"])]


def freeze_pilot(primary, phase, root):
    from scripts.run_shift_b import synthetic_jobs

    expected_runs = {
        ("1b" if "fork_from" in cfg.get("experiment", {}) else "1a", name, method)
        for name, cfg in synthetic_jobs("exp3", root, 0, None)
        for method in ("emp", "jvp")
    }
    observed_runs = set(map(tuple, primary[["task", "run", "predictor"]].to_numpy()))
    if observed_runs != expected_runs or len(primary) != len(expected_runs) or not np.isfinite(primary.rmse).all():
        raise SystemExit("Freeze requires finite paired H=2000 scores for all 54 Exp 3 pilot runs.")

    synthetic_phase = [cell for cell in phase if cell["dist"] != "cifar10"]
    expected_cells = {name for name, _ in synthetic_jobs("exp4", root, 0, None)}
    if (len(synthetic_phase) != len(expected_cells)
            or {cell["run"] for cell in synthetic_phase} != expected_cells
            or not all(cell["seed"] == 0 and cell["offline_complete"] for cell in synthetic_phase)):
        raise SystemExit("Freeze requires completed offline results for all 30 Exp 4 pilot cells.")

    averages = primary.groupby(["task", "predictor"]).rmse.mean()
    velocity = str(averages.groupby("predictor").mean().sort_index().idxmin())
    payload = {"pilot_seed": 0, "velocity": velocity, "primary_horizon": 2000,
               "mean_rmse_by_task": {f"{t}:{v}": float(r) for (t, v), r in averages.items()},
               "phase_cells": pick_phase_cells(synthetic_phase)}
    with (root / "pilot_freeze.json").open("x", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    print(f"Pilot frozen with {velocity} velocity.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=[0], default=0)
    parser.add_argument("--phase-file", type=Path, help="Import the seed-0 phase summary from a separate GPU host.")
    parser.add_argument("--forecast-file", type=Path, help="Import paired Exp 3 pilot scores from a separate GPU host.")
    parser.add_argument("--freeze", action="store_true", help="Lock the pilot-selected velocity and 12 phase cells.")
    args = parser.parse_args()
    root = args.root.resolve()
    seed_dir = f"seed{args.seed}"
    rows, phase = [], []
    for module in ("exp3", "exp4", "cifar"):
        folder = root / module / seed_dir
        for status in sorted(folder.glob("*/run_summary.json")):
            run = status.parent
            cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
            parent = cfg["experiment"].get("parent_run")
            parent_run = run.parent / Path(parent.replace("\\", "/")).name if parent else None
            if not (module == "exp3" and args.forecast_file):
                rows.extend(_forecast_rows(module, run, parent_run))
            if module == "exp4" or (module == "cifar" and not parent):
                phase.append(phase_summary(run))
    if args.phase_file:
        imported = pd.read_csv(args.phase_file)
        imported = imported.astype(object).where(pd.notna(imported), None)
        phase = imported.to_dict(orient="records")
        if any(cell["seed"] != 0 for cell in phase):
            raise ValueError("The imported phase summary must contain only seed 0.")
    if phase:
        pd.DataFrame(phase).to_csv(root / "pilot_phase.csv", index=False)
        save_phase_plot(phase, root / "pilot_phase.png")
    if not rows and not args.forecast_file:
        if phase and not args.freeze:
            print(f"Saved {len(phase)} phase rows.")
            return
        raise SystemExit("Waiting for completed pilot runs with prospective targets.")

    tables = [summarize(pd.DataFrame(rows))] if rows else []
    if args.forecast_file:
        imported = pd.read_csv(args.forecast_file)
        if not (imported.module.eq("exp3") & imported.seed.eq(0)).all():
            raise ValueError("Imported forecasts must be from Exp 3 seed 0.")
        tables.append(imported)
    scores = pd.concat(tables, ignore_index=True)
    scores.to_csv(root / "pilot_forecasts.csv", index=False)
    primary = primary_scores(scores)
    print(primary.groupby(["task", "predictor"]).rmse.mean().to_string())
    if args.freeze:
        freeze_pilot(primary, phase, root)


def pick_phase_cells(rows):
    """Keep both neighbors of observed phase transitions, then fill with grid anchors."""
    def key(row):
        dist = {"Gauss-Spec": "gauss", "NonGauss-4thPair": "nongauss"}[row["dist"]]
        n = row["n"]
        return dist, "inf" if float(n) == math.inf else int(n), int(row["width"])
    scores = {key(row): 0 for row in rows}
    for factor in ("n", "width"):
        group_key = ("dist", "width") if factor == "n" else ("dist", "n")
        groups = {}
        for row in rows:
            groups.setdefault(tuple(row[k] for k in group_key), []).append(row)
        for group in groups.values():
            group.sort(key=lambda row: float(row[factor]))
            for a, b in zip(group, group[1:]):
                changes = sum((a[k] is None) != (b[k] is None) for k in ("tau_gen", "tau_over", "tau_mem"))
                scores[key(a)] += changes
                scores[key(b)] += changes
    return sorted(scores, key=lambda k: (-scores[k], k[0] != "nongauss", float(k[1]), k[2]))[:12]


if __name__ == "__main__":
    main()
