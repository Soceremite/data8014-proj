"""Run Shift B pilot and confirmation matrices with resumable, isolated outputs."""
from __future__ import annotations

import argparse
import json
import os
import sys
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml
from filelock import FileLock

from scripts.run_exp import run_experiment_from_config
from scripts.eval_offline import evaluate_run_offline

DISTS = ("gauss", "nongauss", "gmm")
INTERVENTIONS = {
    "min_snr_5": ("log_uniform", "min_snr_5", None),
    "q_low_edm": ("q_low", "edm", None),
    "qw_control_edm": ("q_low", "edm", "log_uniform"),
}
SYNTHETIC_FORKS = (1000, 2000, 4000, 8000)
IMAGE_FORKS = (2000, 10000, 20000)
NS = (128, 256, 512, 1000, 5000, "inf")
WIDTHS = (64, 128, 256, 512)


def synthetic(dist, model="m3"):
    suffix = "" if model == "m3" and dist != "gmm" else f"_{model}_edm"
    if model == "m1":
        suffix = "_m1_gd"
    with (ROOT / "configs" / f"pilot_exp1_{dist}{suffix}.yaml").open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def intervene(cfg, name):
    q, w, target = INTERVENTIONS[name]
    cfg["noise"].update(q_type=q, w_type=w, qw_target_q=target)


def image(model, n, data_root):
    return {
        "data": {"domain": "cifar10", "root": str(data_root), "n_train": n},
        "model": {"id": model},
        "noise": {"q_type": "log_uniform", "w_type": "edm", "sigma_min": 0.004, "sigma_max": 160.0},
        "optim": {"type": "adam", "lr": 2e-4, "batch_size": 128,
                  "total_steps": 50000, "mixed_precision": "bf16"},
        "logging": {"log_every": 500, "early_log_phases": [[2000, 100]],
                    "probe_steps": [0, 500, 1000, 2000, 4000, 6000, 10000, 15000,
                                    20000, 25000, 30000, 35000, 40000, 45000, 50000]},
        "probe": {"probe_batch_size": 256, "probe_micro_bs": 16, "eval_batch_size": 256,
                  "eval_micro_bs": 16,
                  "preregistered_interventions": [
                      {"name": "min_snr_5", "q_type": "log_uniform", "w_type": "min_snr_5"},
                  ]},
        "eval": {"eval_batch_size": 256, "micro_batch_size": 16, "track_train_loss": True},
    }


def fork(cfg, parent, step, horizon, intervention):
    child = deepcopy(cfg)
    intervene(child, intervention)
    child["experiment"] = {"fork_from": str(parent / "ckpts" / f"fork_step_{step:07d}.pt"),
                           "parent_run": str(parent), "intervention": intervention}
    child["optim"]["total_steps"] = step + horizon
    child["logging"].update(probe_steps=[step + horizon], early_log_phases=[],
                            fork_steps=[])
    child["probe"]["enabled"] = False
    child["eval"]["run_nonlinear_residual"] = False
    return child


def run_one(cfg, dest, seed, device):
    cfg.setdefault("experiment", {}).update(name=dest.name, seed=seed, results_dir=str(dest))
    summary = dest / "run_summary.json"
    stored_cfg = dest / "config.yaml"
    if stored_cfg.exists():
        if yaml.safe_load(stored_cfg.read_text(encoding="utf-8")) != cfg:
            raise ValueError(f"Configuration changed for {dest}. Use a separate output directory.")
        if summary.exists():
            return
    dest.mkdir(parents=True, exist_ok=True)
    temporary = stored_cfg.with_suffix(".tmp")
    temporary.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    temporary.replace(stored_cfg)
    print(f"Training {dest.name} (seed {seed})", flush=True)
    run_experiment_from_config(cfg, device=device, resume=True)


def offline_complete(path):
    try:
        output = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return False
    return output["ref_split"] == "val_cal" and bool(output["final_row"])


def synthetic_jobs(module, root, seed, args):
    if module == "exp2":
        for dist in DISTS[:2]:
            for treatment in ("original", "mixed"):
                cfg = synthetic(dist, "m1")
                if treatment == "mixed":
                    cfg["model"]["basis_adjacent_mix"] = 0.5
                yield f"{dist}_m1_{treatment}", cfg
        return
    if module == "exp3":
        for dist in DISTS:
            for model in ("m3", "m4"):
                parent = synthetic(dist, model)
                name = f"{dist}_{model}_edm"
                if model == "m3":
                    parent["logging"]["fork_steps"] = list(SYNTHETIC_FORKS)
                yield name, parent
                for intervention in ("min_snr_5",) if model == "m4" else INTERVENTIONS:
                    cfg = synthetic(dist, model)
                    intervene(cfg, intervention)
                    yield f"{dist}_{model}_{intervention}", cfg
                if model == "m3":
                    for step in SYNTHETIC_FORKS:
                        for intervention in INTERVENTIONS:
                            cfg = fork(parent, root / name, step, 4000, intervention)
                            yield f"{dist}_fork_{step}_{intervention}", cfg
        return
    if module == "exp4-slice":
        for intervention in INTERVENTIONS:
            cfg = synthetic("nongauss")
            cfg["data"]["n_train"] = 1000
            cfg["eval"].update(copy_detection=True, track_train_loss=True)
            intervene(cfg, intervention)
            yield f"nongauss_n1000_w256_{intervention}", cfg
        return
    pilot = [(dist, n, width) for dist in DISTS[:2] for n in NS
             for width in (WIDTHS if dist == "nongauss" else (256,))]
    if seed != 0:
        cells = args.freeze["phase_cells"]
        selected = {tuple(cell) for cell in cells}
        if len(selected) != 12 or not selected.issubset(pilot):
            raise ValueError("Expected 12 distinct [dist, N, width] cells from the pilot grid.")
        pilot = [cell for cell in pilot if cell in selected]
    for dist, n, width in pilot:
        cfg = synthetic(dist)
        cfg["data"]["n_train"] = n
        cfg["model"]["width"] = width
        cfg["eval"].update(copy_detection=True, track_train_loss=True)
        yield f"{dist}_n{n}_w{width}", cfg


def cifar_jobs(root, seed, args):
    for model in ("m5a", "m5b"):
        cfg = image(model, 5000, args.cifar_root)
        cfg["logging"]["fork_steps"] = list(IMAGE_FORKS)
        name = f"{model}_n5000_edm"
        yield name, cfg
        for intervention in ("min_snr_5", "q_low_edm"):
            other = image(model, 5000, args.cifar_root)
            intervene(other, intervention)
            yield f"{model}_n5000_{intervention}", other
        for n in (1000, 10000, 40000):
            yield f"{model}_n{n}_edm", image(model, n, args.cifar_root)
        for step in IMAGE_FORKS:
            yield f"{model}_fork_{step}_min_snr_5", fork(cfg, root / name, step, 5000, "min_snr_5")
    control = image("m5a", 5000, args.cifar_root)
    intervene(control, "qw_control_edm")
    yield "m5a_n5000_qw_control_edm", control
    wide = image("m5a", 5000, args.cifar_root)
    wide["model"]["base_ch"] = 128
    yield "m5a_n5000_ch128_edm", wide


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("module", choices=("exp2", "exp3", "exp4", "exp4-slice", "cifar"))
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--match", help="Only run jobs containing this string.")
    p.add_argument("--list", action="store_true", help="Print job names without training.")
    p.add_argument("--offline", action="store_true", help="Evaluate completed full runs on val_cal.")
    p.add_argument("--compare-sde", action="store_true", help="Pair image offline evaluations with EDM SDE.")
    p.add_argument("--inception-weights")
    p.add_argument("--cifar-root", type=Path, default=Path("data/cifar10"))
    args = p.parse_args()
    allowed_seeds = {0, 101, 102, 103} if args.module == "cifar" else {0, 101, 102, 103, 104, 105}
    if args.module == "exp4-slice":
        allowed_seeds = {0}
    if not set(args.seeds) <= allowed_seeds:
        p.error(f"Seeds for {args.module} must be in {sorted(allowed_seeds)}.")
    if any(seed != 0 for seed in args.seeds) and (not args.list or args.module == "exp4"):
        lock = args.root / "pilot_freeze.json"
        if not lock.is_file():
            p.error("Freeze the primary predictor using the seed-0 audit before confirmation.")
        args.freeze = json.loads(lock.read_text(encoding="utf-8"))
        if args.freeze.get("pilot_seed") != 0 or args.freeze.get("velocity") not in ("emp", "jvp"):
            p.error("Invalid Pilot Freeze record.")
    for seed in args.seeds:
        root = args.root.resolve() / args.module / f"seed{seed}"
        jobs = (cifar_jobs(root, seed, args) if args.module == "cifar"
                else synthetic_jobs(args.module, root, seed, args))
        for name, cfg in jobs:
            if not args.match or args.match in name:
                if args.list:
                    print(f"seed{seed}/{name}")
                else:
                    dest = root / name
                    dest.mkdir(parents=True, exist_ok=True)
                    with FileLock(dest / ".run.lock", timeout=0):
                        run_one(cfg, dest, seed, args.device)
                        offline_summary = dest / "offline_eval_summary.json"
                        if args.offline and "fork_from" not in cfg["experiment"] and not offline_complete(offline_summary):
                            evaluate_run_offline(dest, device=args.device, compare_sde=args.compare_sde,
                                                 inception_weights=args.inception_weights)


if __name__ == "__main__":
    main()
