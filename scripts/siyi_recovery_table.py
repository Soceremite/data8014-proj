"""Build a human-readable index and check report coverage."""

import pandas as pd

from scripts.siyi_recovery import ARMS, ROOT
from scripts.siyi_recovery_plots import PAGES


def main():
    z = pd.read_csv(ROOT / "by_seed.csv")
    q = pd.read_csv(ROOT / "curves.csv")
    g = pd.read_csv(ROOT / "groups.csv").query("cohort=='main'").set_index("arm")
    assert len(z) == 78 + 3 * len(ARMS)
    assert not q.duplicated(["arm", "seed", "step"]).any()
    assert q[q.step <= 10000].groupby(["arm", "seed"]).size().eq(10).all()
    assert q.oracle_spec.max() < 0.1 and q.oracle_cov.max() < 0.3
    assert set(z.arm) == {a for rows in PAGES.values() for _, aa in rows for a in aa}
    assert set(g.index) == set(z.arm) - set(z[~z.eligible].arm)
    lines = [
        "# 第一部分 · 主表",
        "",
        "每行 401–403，末点为共同一万步。损失时间指接近自身短期平台。恢复时间为连续三个观测点达标的起点，中括号内是完成的种子数。横杠表示不足两条，未达标者保留在分母。谱用 0.20、协方差用 0.30。时间是训练步数，阈值均为项目设定。末点 MSE 统一为 x₀ 且除以数据缩放倍数的平方。",
        "",
        "[逐种子](by_seed.csv) · [敏感性](groups.csv) · [配对](paired.csv) · [采样复核](control_medians.csv) · [长程](long_times.csv)",
    ]
    for name, rows in PAGES.items():
        lines += [
            "",
            f"## [{name}](plots/{name}.png)",
            "",
            "|条件|Loss 时间|谱恢复|协方差恢复|末点 MSE|末点谱误差|末点协方差误差|",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for a in dict.fromkeys(a for _, aa in rows for a in aa):
            if a not in g.index:
                lines.append(f"|{a}|未通过|—|—|—|—|—|")
                continue
            r = g.loc[a]

            def num(v):
                return "—" if pd.isna(v) else str(int(v))

            def tm(key, r=r, num=num):
                return num(r[key + "_three"]) + f" [{int(r['n_' + key + '_three'])}/3]"

            lines.append(
                f"|{a}|{num(r.t1)}|{tm('spec')}|{tm('cov')}|{r.mse:.4f}|{r.spec:.4f}|{r['cov']:.4f}|"
            )
    (ROOT / "tables.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
