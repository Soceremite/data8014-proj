"""Regression checks for the exact fork and held-out copy calibration."""
import copy
import json

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from scripts.run_exp import run_experiment_from_config
from scripts.run_shift_b import synthetic_jobs
from src.probes.exp4_memorization import calibrate_copy_detector, evaluate_copy_detector, sustained_onset
from src.analysis.prospective_eval import freeze_pilot, three_point_log_slope


def test_identity_fork_replays_parent(tmp_path):
    with open("configs/smoke_test.yaml", encoding="utf-8") as config:
        cfg = yaml.safe_load(config)
    cfg["optim"].update(total_steps=6, batch_size=8)
    cfg["logging"].update(log_every=1, probe_steps=[0, 3, 6], fork_steps=[3])
    cfg["probe"]["enabled"] = False
    cfg["eval"].update(run_nonlinear_residual=False, sample_after_train=False)
    base_dir = tmp_path / "parent"
    run_experiment_from_config(cfg, "cpu", results_dir=base_dir)
    child = copy.deepcopy(cfg)
    child["experiment"]["fork_from"] = str(base_dir / "ckpts/fork_step_0000003.pt")
    child["logging"].update(probe_steps=[6], fork_steps=[])
    child_dir = tmp_path / "child"
    run_experiment_from_config(child, "cpu", results_dir=child_dir, resume=True)
    for name in ("model_state_dict", "optimizer_state_dict", "gen_state"):
        base = torch.load(base_dir / "ckpts/resume_latest.pt", weights_only=True)[name]
        fork = torch.load(child_dir / "ckpts/resume_latest.pt", weights_only=True)[name]
        torch.testing.assert_close(base, fork, rtol=0, atol=0)
    with np.load(child_dir / "mode_curves.npz", allow_pickle=False) as child_curves:
        np.testing.assert_array_equal(child_curves["steps"], [3, 4, 5, 6])


def test_copy_gate_and_canonical_history():
    gen = torch.Generator().manual_seed(7)
    train = torch.randn(128, 64, generator=gen)
    val_cal = torch.randn(2000, 64, generator=gen)
    calibration = calibrate_copy_detector(train, val_cal, "cpu", gen)
    copy_stats = evaluate_copy_detector(train, train, calibration, "cpu")
    collapse = evaluate_copy_detector(train[:1].expand(128, -1), train, calibration, "cpu")
    assert json.loads(json.dumps(copy_stats))["copy_positive"]
    assert collapse["copy_rate"] == 1
    assert not collapse["copy_positive"]
    assert sustained_onset([0, 500, 1500, 2000, 2500], [1, 1, 1, 1, 1], cadence=500) == 1500
    assert three_point_log_slope({0: 4., 100: 1., 500: 2., 1000: 1.}, 1000, 0) == -np.log(4) / 1000
    assert three_point_log_slope({0: 4., 100: 1., 1000: 1.}, 1000, 0) is None


def test_cross_host_freeze_requires_complete_matching_pilots(tmp_path):
    primary = pd.DataFrame([
        {"task": "1b" if "fork_from" in cfg["experiment"] else "1a",
         "run": name, "predictor": method, "rmse": 2.0 if method == "emp" else 1.0}
        for name, cfg in synthetic_jobs("exp3", tmp_path, 0, None)
        for method in ("jvp", "emp")
    ])
    phase = [
        {"run": name, "seed": 0, "dist": cfg["data"]["dist"], "n": cfg["data"]["n_train"],
         "width": cfg["model"]["width"], "offline_complete": True,
         "tau_gen": 500, "tau_over": None, "tau_mem": None}
        for name, cfg in synthetic_jobs("exp4", tmp_path, 0, None)
    ]

    with pytest.raises(SystemExit, match="all 54"):
        freeze_pilot(primary.iloc[:-1], phase, tmp_path)
    with pytest.raises(SystemExit, match="all 30"):
        freeze_pilot(primary, phase[:-1], tmp_path)
    assert not (tmp_path / "pilot_freeze.json").exists()

    freeze_pilot(primary, phase, tmp_path)
    lock = json.loads((tmp_path / "pilot_freeze.json").read_text(encoding="utf-8"))
    assert lock["velocity"] == "jvp"
    assert len(lock["phase_cells"]) == 12
