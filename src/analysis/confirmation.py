"""Seed-first scoring of archived confirmation predictions. No training or test-set access."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from scripts.confirm_inventory import read
from src.analysis.prospective_eval import _forecast_rows, phase_summary, summarize


def target_reader(root, out):
    def targets(run, modes):
        data = read(out / "test" / run.relative_to(root) / "targets.json")
        values = {r["step"]: np.array([r["modes"][k] for k in modes]) for r in data}
        risks = {r["step"]: r["risk"] for r in data}
        if len(values) != len(data) or not np.isfinite(list(values.values())).all():
            raise ValueError(f"Invalid test target in {run}")
        return values, risks
    return targets


def comparisons(rows):
    """Re-score JVP for each comparator on exactly the same available observations."""
    index = ["seed", "module", "run", "task", "step", "horizon", "mode", "bin"]
    wide = rows.pivot(index=index + ["actual"], columns="predictor", values="predicted").reset_index()
    if not np.isfinite(wide.jvp).all() or not np.isfinite(wide.actual).all():
        raise ValueError("Invalid target or JVP")
    pairs = []
    for other in ["baseline1", "baseline2", "baseline3", "baseline3b", "emp"]:
        if other not in wide:
            continue
        shared = wide.dropna(subset=[other, "jvp"])
        if shared.empty:
            continue
        joined = shared.melt(id_vars=index + ["actual"], value_vars=["jvp", other],
                             var_name="predictor", value_name="predicted")
        stats = summarize(joined)
        keys = ["seed", "module", "run", "task", "horizon", "n"]
        if not {"rmse", "auroc"}.issubset(stats):
            for col in ("rmse", "auroc"):
                if col not in stats:
                    stats[col] = np.nan
        stats["value"] = stats.rmse.where(stats.task != "2", stats.auroc)
        scores = stats.pivot(index=keys, columns="predictor", values="value").reset_index()
        scores = scores.rename(columns={other: "reference"})
        scores["comparator"] = other
        scores["delta"] = scores.jvp - scores.reference
        pairs.append(scores)
    return pd.concat(pairs, ignore_index=True)


def paired_tables(pairs):
    keys = ["module", "task", "horizon", "comparator"]
    valid = pairs.jvp.notna() & pairs.reference.notna()
    df = pairs.assign(jvp=pairs.jvp.where(valid), reference=pairs.reference.where(valid),
                      delta=pairs.delta.where(valid), n_used=pairs.n.where(valid, 0))
    seed = df.groupby(keys + ["seed"], as_index=False).agg(
        eligible=("delta", "count"), total=("run", "size"), n=("n_used", "sum"),
        jvp=("jvp", "mean"), reference=("reference", "mean"), delta=("delta", "mean"))
    overall = seed.groupby(keys, as_index=False).agg(
        seeds=("delta", "count"), eligible=("eligible", "sum"), total=("total", "sum"),
        jvp=("jvp", "mean"), jvp_sd=("jvp", "std"), reference=("reference", "mean"),
        reference_sd=("reference", "std"), delta=("delta", "mean"), delta_sd=("delta", "std"))
    return seed, overall


def architecture_gaps(frames):
    """Compare architecture-specific forecasts of the log-change difference on paired examples."""
    index = ["seed", "module", "step", "horizon", "mode", "bin", "predictor"]
    result = []
    for (module, seed, name), frame in frames.items():
        match = name.replace("_m3_", "_m4_").replace("m5a_", "m5b_")
        if match == name or (module, seed, match) not in frames:
            continue
        right = frames[module, seed, match]
        joined = frame.merge(right, on=index, suffixes=("_left", "_right"), validate="one_to_one")
        for key in ("actual", "predicted"):
            joined[key] = joined[key + "_right"] - joined[key + "_left"]
        joined["run"] = name + "__" + match
        joined["task"] = "gap"
        result.append(summarize(joined))
    return pd.concat(result, ignore_index=True) if result else pd.DataFrame()


def score(root, out, split, modules):
    heldout = target_reader(root, out) if split == "test" else None
    scores, contrasts, runs, sample, leads, arches = [], [], [], [], [], {}
    manifest = read(out / "manifest.json")["rows"]
    selected = [row for row in manifest if row["module"] in modules]
    for i, row in enumerate(selected):
        run, module = root / row["key"], row["module"]
        cfg = yaml.safe_load((run / "config.yaml").read_text())
        parent = cfg["experiment"].get("parent_run")
        parent = run.parent / Path(parent).name if parent else None
        rows = pd.DataFrame(_forecast_rows(module, run, parent, heldout=heldout))
        if rows.empty:
            raise ValueError(f"No forecasts for {run}")
        scores.append(summarize(rows))
        contrasts.append(comparisons(rows))
        if (i + 1) % 20 == 0:
            print("Scored", i + 1, "of", len(selected), flush=True)
        if parent:
            continue
        if module in ("exp3", "cifar"):
            arches[module, row["seed"], run.name] = rows[rows.task == "1a"]
        base = dict(module=module, seed=row["seed"], run=run.name)
        status = read(run / "run_summary.json")
        phase = phase_summary(run)
        if isinstance(phase["tau_mem"], dict):
            phase.update({"tau_mem_" + k: v for k, v in phase.pop("tau_mem").items()})
        record = {**base, **phase, "R_val": status["final_metrics"]["R_star"]}
        if heldout:
            record["R_test"] = read(out / "test" / row["key"] / "targets.json")[-1]["risk"]
        for name, values in status["acquisition_times"].items():
            record["tau50_" + name] = values.get("0.5")
            record["tau20_" + name] = values.get("0.2")
        runs.append(record)
        if module in ("exp4", "cifar"):
            folder = out / "test" / row["key"] if heldout else run
            off = read(folder / "offline_eval_summary.json")
            if off["ref_split"] != ("test" if heldout else "val_cal"):
                raise ValueError(f"Incorrect sample split for {folder}")
            tbl = pd.read_csv(folder / "offline_eval.csv")
            for metric in tbl[tbl.step == row["steps"][-1]].to_dict("records"):
                sample.append({**base, "n": phase["n"], "ref": off["ref_split"], **metric})
        if phase["tau_over"] is not None:
            for h, record in rows[(rows.task == "2") & (rows.predictor == "jvp")].groupby("horizon"):
                onset = phase["tau_over"]
                warning = record[(record.predicted > 0) & (record.step < onset)].step.min()
                leads.append({**base, "horizon": h, "onset_val": onset, "first_warning": warning,
                              "absolute_error": abs(warning + h - onset)})
    if len(scores) != len(selected):
        raise ValueError("Incomplete results")
    pairs = pd.concat(contrasts, ignore_index=True)
    seed, overall = paired_tables(pairs)
    return dict(per_run=pd.concat(scores, ignore_index=True), contrasts=pairs, per_seed=seed,
                overall=overall, outcomes=pd.DataFrame(runs), samples=pd.DataFrame(sample),
                gaps=architecture_gaps(arches), warnings=pd.DataFrame(leads))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split", choices=["val_target", "test"], required=True)
    p.add_argument("--modules", nargs="+", default=["exp3", "exp4", "cifar"])
    args = p.parse_args()
    dest = args.out / "tables" / args.split
    frames = score(args.root, args.out, args.split, args.modules)
    dest.mkdir(parents=True, exist_ok=True)
    for name, df in frames.items():
        df.to_csv(dest / (name + ".csv"), index=False, float_format="%.10g")
    print(frames["overall"].query("horizon in (2000,5000) and comparator in ('baseline3','baseline3b')").to_string(index=False))


if __name__ == "__main__":
    main()
