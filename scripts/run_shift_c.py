"""One immutable test release, with separately resumable checkpoint and sampling passes."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import torch
from filelock import FileLock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.confirm_inventory import FREEZE, atomic, digest, read
from scripts.eval_offline import evaluate_run_offline
from scripts.run_exp import _instantiate_model_from_cfg, load_data
from src.data.cifar10 import radial_dct_modes
from src.probes.exp1_modes import evaluate_mode_risks
from src.utils.noise import get_noise_bins, sample_sigma_in_bin
from src.utils.seed import derive_seed, make_torch_generator


def policy(out):
    plan = read(out / "manifest.json")
    if plan["freeze"] != FREEZE or len(plan["rows"]) != 390:
        raise ValueError("Invalid confirmation matrix")
    return dict(freeze=FREEZE, manifest=digest(out / "manifest.json"),
                rows=390, target_n=10000, sampler_n=5000, velocity="jvp",
                target_grid="all saved pairs, plus bit-exact synthetic fork reconstructions",
                gen_grid="last checkpoint, exp4 and cifar, paired SDE on both N5000 EDM anchors",
                code={p.name: digest(p) for p in [Path(__file__), Path(__file__).parents[1] /
                                                   "src/analysis/prospective_eval.py"]})


def release(out, confirm):
    if not confirm:
        raise PermissionError("Explicit --allow-test-unlock required")
    payload = dict(policy(out), utc=datetime.now(timezone.utc).isoformat())
    with (out / "test_release.json").open("x", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print("Locked release", payload)


def check_release(out):
    saved = read(out / "test_release.json")
    saved.pop("utc")
    if saved != policy(out):
        raise ValueError("Release has changed")


def test_batch(pool, seed, noise, device):
    """One seeded permutation. Each test example appears once, with 1,000 per bin."""
    if len(pool) != 10000:
        raise ValueError("Unexpected test size")
    gen = make_torch_generator(derive_seed(seed, "shift_c_fixed_test"), "cpu")
    x = pool[torch.randperm(len(pool), generator=gen)].to(device)
    sigma = torch.cat([sample_sigma_in_bin(b, 1000, noise["sigma_min"], noise["sigma_max"],
                                          generator=gen, device=device) for b in range(10)])
    eps = torch.randn(x.shape, generator=gen).to(device)
    return x, sigma, eps


def test_modes(run, row, dest, out, args):
    if (dest / "targets.json").exists():
        return
    paths = sorted((run / "ckpts").glob("ckpt_step_*.pt"))
    if row["module"] == "exp3" and row["fork"]:
        replay = out / "replay" / row["key"]
        evidence = read(replay / "verified.json")
        if not evidence["exact"] or evidence["endpoint"] != row["steps"][-1]:
            raise ValueError("Unverified replay")
        paths = [replay / f"ckpt_step_{s:07d}.pt" for s in evidence["steps"][:-1]] + paths
    first = torch.load(paths[0], weights_only=True, map_location="cpu")
    cfg, seed = first["cfg"], row["seed"]
    img = row["module"] == "cifar"
    data = dict(cfg["data"])
    if img:
        data["root"] = str(args.cifar_root)
    dev = torch.device(args.device)
    splits, dist = load_data(data, seed, include_test=True)
    noise = cfg["noise"]
    model = _instantiate_model_from_cfg(cfg, splits, dist).to(dev).eval()
    modes = radial_dct_modes(dev) if img else dist.grouped_modes(device=dev, dtype=torch.float32)
    edges, _ = get_noise_bins(noise["sigma_min"], noise["sigma_max"], num_bins=10, device=dev)
    x, s, eps = test_batch(splits["test"], seed, noise, dev)
    truth = None if img else dist.posterior_mean(x + eps * s[:, None], s).float()
    results = []
    for path in paths:
        ckpt = torch.load(path, weights_only=True, map_location="cpu")
        step = int(ckpt["step"])
        if (ckpt["split_checksums"] != splits["checksums"] or ckpt["seed"] != seed or
                step != int(path.stem.split("_")[-1])):
            raise ValueError(f"Snapshot provenance mismatch {path}")
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        metrics = evaluate_mode_risks(model, x, s, eps, truth, modes, sigma_edges=edges,
                                      micro_batch_size=128 if img else None)
        results.append(dict(step=step, risk=metrics["R_star"], modes=metrics["E_vb"]))
    atomic(dest / "targets.json", results)


def test_samples(run, row, dest, args):
    if row["fork"] or row["module"] == "exp3":
        return
    if (dest / "offline_eval_summary.json").is_file():
        if read(dest / "offline_eval_summary.json")["ref_split"] != "test":
            raise ValueError("Conflicting output")
        return
    dest.mkdir(parents=True, exist_ok=True)
    link = dest / "ckpts"
    if not link.exists():
        link.symlink_to(run / "ckpts", target_is_directory=True)
    if link.resolve() != (run / "ckpts").resolve():
        raise ValueError("Unexpected checkpoint link")
    evaluate_run_offline(dest, device=args.device, n_samples=5000, ref_split="test",
                         allow_test_unlock=True, checkpoints=[row["steps"][-1]],
                         compare_sde=run.name in {"m5a_n5000_edm", "m5b_n5000_edm"},
                         inception_weights=args.inception_weights, cifar_root=str(args.cifar_root))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["release", "evaluate"])
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--allow-test-unlock", action="store_true")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--cifar-root", type=Path)
    p.add_argument("--inception-weights")
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--cohort", choices=["cifar", "synthetic", "forks"], default="synthetic")
    args = p.parse_args()
    root, out = args.root.resolve(), args.out.resolve()
    if digest(root / "pilot_freeze.json") != FREEZE:
        raise ValueError("Pilot freeze differs")
    if args.action == "release":
        return release(out, args.allow_test_unlock)
    check_release(out)
    if not 0 <= args.part < args.parts:
        p.error("Part must be between zero and parts-1")
    if args.cohort == "cifar" and not (args.cifar_root and args.inception_weights):
        p.error("CIFAR data and pretrained Inception weights required")
    rows = [r for r in read(out / "manifest.json")["rows"] if
            ("cifar" if r["module"] == "cifar" else "forks" if r["fork"] else "synthetic") == args.cohort]
    if torch.cuda.is_available():
        print(torch.cuda.get_device_name(0), torch.__version__)
    for row in rows[args.part::args.parts]:
        run, dest = root / row["key"], out / "test" / row["key"]
        if digest(run / "config.yaml") != row["config"] or digest(run / "run_summary.json") != row["summary"]:
            raise ValueError(f"Changed training record for {run}")
        dest.mkdir(parents=True, exist_ok=True)
        with FileLock(dest / ".eval.lock", timeout=0):
            test_modes(run, row, dest, out, args)
            test_samples(run, row, dest, args)
            print("Complete", row["key"], flush=True)


if __name__ == "__main__":
    main()
