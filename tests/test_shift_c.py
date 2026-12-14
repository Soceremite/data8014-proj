import json
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.confirm_inventory import FREEZE
from scripts.run_shift_c import check_release, release, test_batch as fixed_batch
from src.analysis import prospective_eval as pe


def test_no_repeat_release(tmp_path):
    db = tmp_path / "manifest.json"
    db.write_text(json.dumps(dict(freeze=FREEZE, rows=[{}] * 390)))
    with pytest.raises(PermissionError):
        release(tmp_path, False)
    release(tmp_path, True)
    check_release(tmp_path)
    with pytest.raises(FileExistsError):
        release(tmp_path, True)
    db.write_text(json.dumps(dict(freeze=FREEZE, rows=[{"changed": 1}] * 390)))
    with pytest.raises(ValueError):
        check_release(tmp_path)


def test_stratified_sample_without_replacement():
    x = torch.arange(10000).float()[:, None]
    opts = dict(sigma_min=.01, sigma_max=80)
    batch = fixed_batch(x, 103, opts, "cpu")
    assert torch.equal(batch[0].sort(dim=0).values, x)
    assert all(torch.equal(a, b) for a, b in zip(batch, fixed_batch(x, 103, opts, "cpu")))
    bins = torch.histc(batch[1].log(), bins=10, min=np.log(.01), max=np.log(80))
    assert torch.all(bins == 1000)


def test_target_swap_has_no_predictor_effect(tmp_path, monkeypatch):
    import pandas as pd
    metrics = pd.DataFrame(dict(train_loss=[1., 2., 3., 4.], val_probe_R_star=[3., 2., 1., .5],
                                R_star=[3., 2., 1., .5]), index=[0, 500, 1000, 3000])
    data = {s: np.full((1, 10), 1.0) for s in metrics.index}
    cfg = {"experiment": {"seed": 101}, "data": {"n_train": 5000}}
    monkeypatch.setattr(pe, "load_run", lambda _: (cfg, metrics, data, data, ["mode"]))
    (tmp_path / "probes").mkdir()
    (tmp_path / "probe_summary.csv").write_text(
        "step,baseline2_scalar_train_vel,baseline2_train_loss,baseline2_mean_offdiag_cos\n1000,1,1,1\n")
    np.savez(tmp_path / "probes/probe_step_0001000.npz", mode_names=["mode"],
             q_probs=np.ones(10) / 10, v_hat_val_emp=data[0], v_hat_val_jvp=data[0],
             delta_L_val_eval_emp=np.eye(10), delta_L_val_eval_jvp=np.eye(10))
    before = list(pe._forecast_rows("exp3", tmp_path))
    targets = {1000: data[0], 3000: data[0] * 5}
    after = list(pe._forecast_rows("exp3", tmp_path, heldout=lambda *_: (targets, {1000: 1., 3000: 10.})))
    assert len(after) == len(before) == 55
    assert all(a["predicted"] == b["predicted"] and a["actual"] != b["actual"]
               for a, b in zip(before, after))


def test_paired_comparisons_align_origins_and_drop_one_class_auc():
    import pandas as pd
    from src.analysis.confirmation import comparisons
    rows = []
    for task in ("1a", "2"):
        for step, jvp, target in [(1000, 5., 0.), (2000, 3., 1.)]:
            scores = {"jvp": jvp, "baseline3": target}
            if step > 1000:
                scores["baseline1"] = 4.
            for method, pred in scores.items():
                rows.append(dict(seed=101, module="exp3", run="r", task=task, step=step,
                                 horizon=2000, mode="x", bin=0, actual=target,
                                 predictor=method, predicted=pred))
    table = comparisons(pd.DataFrame(rows)).set_index(["task", "comparator"])
    assert table.loc[("1a", "baseline1"), "n"] == 1
    assert table.loc[("1a", "baseline1"), "jvp"] == 2
    assert table.loc[("1a", "baseline3"), "jvp"] == pytest.approx(np.sqrt(14.5))
    assert np.isnan(table.loc[("2", "baseline1"), "delta"])
    assert table.loc[("2", "baseline3"), "delta"] == -1


def test_seed_weights_independent_of_run_counts():
    import pandas as pd
    from src.analysis.confirmation import paired_tables
    pairs = pd.DataFrame(dict(seed=[101, 101, 102, 102], run=["a", "b", "a", "b"],
                              jvp=[1., 0., 1., np.nan], reference=[0., 0., 0., .5],
                              delta=[1., 0., 1., np.nan], n=[10, 20, 5, 7]))
    pairs = pairs.assign(module="exp3", task="2", horizon=2000, comparator="baseline3")
    seeds, results = paired_tables(pairs)
    assert list(seeds.n) == [30, 5]
    row = results.iloc[0]
    assert (row.eligible, row.total, row.seeds) == (3, 4, 2)
    assert row.jvp == row.delta == .75 and row.reference == 0
    assert row.delta_sd == pytest.approx(np.std([.5, 1.], ddof=1))

