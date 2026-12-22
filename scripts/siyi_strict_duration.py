"""Fresh longer time-horizon diagnostic of the original baseline."""

from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

import pandas as pd

from scripts.siyi_strict import ROOT
from scripts.siyi_strict_train import run
from scripts.siyi_strict_verify import verify


def duration(row):
    path = ROOT / "duration" / run(row)
    verify(row, path)


if __name__ == "__main__":
    jobs = pd.read_csv(ROOT / "audit.csv")
    jobs = jobs[(jobs.arm == "A0") & (jobs.seed <= 403)]
    assert len(jobs) == 3
    with ProcessPoolExecutor(3) as pool:
        list(
            pool.map(
                duration,
                [
                    SimpleNamespace(**row, collection="duration")
                    for row in jobs.to_dict("records")
                ],
            )
        )
