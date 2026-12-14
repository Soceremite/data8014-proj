"""Verify the small published tables without accessing checkpoints or test examples."""
import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from src.analysis.confirmation import paired_tables


ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results/confirmation"


def test_release_sources():
    output = TABLES / "test"
    lock = json.loads((output / "test_release.json").read_text())
    for file, expected in [
        (output / "manifest.json", lock["manifest"]),
        (ROOT / "docs/PILOT_FREEZE.json", lock["freeze"]),
        (ROOT / "scripts/run_shift_c.py", lock["code"]["run_shift_c.py"]),
        (ROOT / "src/analysis/prospective_eval.py", lock["code"]["prospective_eval.py"]),
    ]:
        assert hashlib.sha256(file.read_bytes()).hexdigest() == expected
    assert lock["rows"] == 390
    assert lock["target_n"] == 10000 and lock["sampler_n"] == 5000


@pytest.mark.parametrize("split", ["val_target", "test"])
def test_published_results(split):
    def read(name):
        return pd.read_csv(TABLES / split / (name + ".csv"))
    manifest = json.loads((TABLES / split / "manifest.json").read_text())
    runs = {(row["module"], row["seed"], Path(row["key"]).name): row["fork"]
            for row in manifest["rows"]}
    assert len(runs) == len(manifest["rows"]) == 390
    ids = ["module", "seed", "run"]
    scores = read("per_run")
    assert set(scores.groupby(ids).groups) == set(runs)
    outcomes = read("outcomes")
    assert len(outcomes) == 192
    assert set(outcomes.groupby(ids).groups) == {k for k, fork in runs.items() if not fork}
    assert ("R_test" in outcomes) == (split == "test")
    samples = read("samples")
    assert set(samples.ref) == ({"test"} if split == "test" else {"val_cal"})
    assert not samples.duplicated(ids + ["sampler"]).any()
    assert len(samples.query("module=='exp4' and step==30000")) == 60
    assert len(samples.query("module=='cifar' and step==50000 and sampler=='heun'")) == 42
    if split == "test":
        assert outcomes.R_test.notna().all()
        assert len(samples) == 108
        assert len(samples.query("sampler=='edm_sde' and nfe==69")) == 6
    contrasts = read("contrasts")
    assert not contrasts.duplicated(ids + ["task", "horizon", "comparator"]).any()
    seed, overall = paired_tables(contrasts)
    for frame, name in [(seed, "per_seed"), (overall, "overall")]:
        pd.testing.assert_frame_equal(frame, read(name), check_dtype=False, atol=1e-7, rtol=1e-7)
