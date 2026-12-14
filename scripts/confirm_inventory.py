"""Check the B matrix without opening test files. Recover missing fork snapshots."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from tempfile import TemporaryDirectory

import torch
import yaml
from filelock import FileLock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.run_exp import run_experiment_from_config
from scripts.run_shift_b import cifar_jobs, synthetic_jobs

FREEZE = "371026d4421c8acf849ac63319b93d87e8e24c8b7b407aea5cbf8c103eb32a20"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def atomic(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(obj, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inventory(root, out):
    freeze = root / "pilot_freeze.json"
    if digest(freeze) != FREEZE:
        raise ValueError("Unexpected pilot lock")
    args = SimpleNamespace(freeze=read(freeze), cifar_root=Path("data/cifar10"))
    rows = []
    for module in ("exp3", "exp4", "cifar"):
        for seed in range(101, 104 if module == "cifar" else 106):
            folder = root / module / f"seed{seed}"
            jobs = dict(cifar_jobs(folder, seed, args) if module == "cifar"
                        else synthetic_jobs(module, folder, seed, args))
            if {x.parent.name for x in folder.glob("*/run_summary.json")} != set(jobs):
                raise ValueError(f"Unexpected matrix for {folder}")
            for name, plan in jobs.items():
                run = folder / name
                summary = read(run / "run_summary.json")
                cfg = yaml.safe_load((run / "config.yaml").read_text())
                exp = cfg["experiment"]
                expected = plan["optim"]["total_steps"]
                fork = "fork_from" in exp
                if (summary["seed"], summary["final_step"], exp["name"], exp["seed"]) != (seed, expected, name, seed):
                    raise ValueError(f"Unexpected identity {run}")
                for key in ("optim", "noise", "model", "logging", "probe"):
                    if cfg[key] != plan[key]:
                        raise ValueError(f"Configuration mismatch {key} for {run}")
                if cfg["data"]["n_train"] != plan["data"]["n_train"]:
                    raise ValueError(f"Training size mismatch {run}")
                shots = sorted(int(x.stem.split("_")[-1]) for x in (run / "ckpts").glob("ckpt_step_*.pt"))
                if shots != cfg["logging"]["probe_steps"] or shots[-1] != expected:
                    raise ValueError(f"Missing snapshot {run}")
                if fork:
                    parent = folder / Path(exp["parent_run"]).name
                    if (parent.name != Path(plan["experiment"]["parent_run"]).name or
                            exp["intervention"] != plan["experiment"]["intervention"] or
                            Path(exp["fork_from"]).name != Path(plan["experiment"]["fork_from"]).name or
                            read(parent / "run_summary.json")["split_checksums"] != summary["split_checksums"]):
                        raise ValueError(f"Parent mismatch {run}")
                else:
                    if any(not (run / "probes" / f"probe_step_{s:07d}.npz").is_file() for s in shots):
                        raise ValueError(f"Missing probe {run}")
                    if module != "exp3":
                        val = read(run / "offline_eval_summary.json")
                        if val["ref_split"] != "val_cal" or val["final_row"]["step"] != expected:
                            raise ValueError(f"Missing validation {run}")
                rows.append(dict(key=run.relative_to(root).as_posix(), seed=seed, module=module,
                                 fork=fork, steps=shots, config=digest(run / "config.yaml"),
                                 summary=digest(run / "run_summary.json")))
            print("Verified", module, seed, len(jobs), flush=True)
    if len(rows) != 390:
        raise ValueError("Incomplete manifest")
    manifest = out / "manifest.json"
    data = dict(freeze=FREEZE, rows=rows)
    if manifest.exists() and read(manifest) != data:
        raise ValueError("Manifest changed")
    atomic(manifest, data)
    print("Verified", len(rows), "manifest", digest(manifest))


def replay(run, dest, device):
    """Reconstruct 1k/2k training snapshots with the original training RNG and Adam moments."""
    dest.mkdir(parents=True, exist_ok=True)
    final = dest / "verified.json"
    if final.is_file():
        return
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    exp = cfg["experiment"]
    parent = run.parent / Path(exp["parent_run"]).name
    exp["fork_from"] = str(parent / "ckpts" / Path(exp["fork_from"]).name)
    end = cfg["optim"]["total_steps"]
    needed = [end - 3000, end - 2000, end]
    cfg["logging"].update(probe_steps=needed, save_resume_state=False)
    cfg["probe"]["enabled"] = False
    with TemporaryDirectory() as tmp:
        run_experiment_from_config(cfg, device=device, results_dir=tmp)
        def weights(p):
            return torch.load(p / "ckpts" / f"ckpt_step_{end:07d}.pt",
                              weights_only=True, map_location="cpu")["model_state_dict"]
        original, repeat = weights(run), weights(Path(tmp))
        if set(original) != set(repeat) or not all(torch.equal(original[k], repeat[k]) for k in original):
            raise RuntimeError(f"Replay is not bit-exact for {run}. No substitute targets accepted.")
        for step in needed[:-1]:
            path = Path(tmp) / "ckpts" / f"ckpt_step_{step:07d}.pt"
            (dest / path.name).write_bytes(path.read_bytes())
        atomic(final, dict(steps=needed, exact=True, endpoint=end))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["audit", "replay"])
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    args = p.parse_args()
    root, out = args.root.resolve(), args.out.resolve()
    if args.action == "audit":
        return inventory(root, out)
    rows = [r for r in read(out / "manifest.json")["rows"] if r["fork"] and r["module"] == "exp3"]
    for row in rows[args.part::args.parts]:
        dest = out / "replay" / row["key"]
        dest.mkdir(parents=True, exist_ok=True)
        with FileLock(dest / ".replay.lock", timeout=0):
            replay(root / row["key"], dest, args.device)
            print("Exact", row["key"], flush=True)


if __name__ == "__main__":
    main()
