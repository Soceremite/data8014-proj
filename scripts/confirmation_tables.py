"""Regenerate typeset tables from the released test results."""
from pathlib import Path
import pandas as pd

root = Path(__file__).resolve().parents[1]
paper = root / "paper"
data = root / "results/confirmation"
labels = {"exp3": "Exp. 3", "exp4": "Exp. 4", "cifar": "CIFAR"}
def fmt(x, digits=3):
    return f"{x:.{digits}f}" if pd.notna(x) else "--"


def tex(name, lines):
    (paper / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf8")


def main():
    def frame(name):
        return pd.read_csv(data / "test" / (name + ".csv"))

    primary = lambda df: df[(df.horizon.isin([2000,5000])) & (df.comparator != "emp")]
    overall = primary(frame("overall"))
    seeds = primary(frame("per_seed"))
    assert len(frame("outcomes")) == 192 and len(frame("samples")) == 108
    assert len(frame("per_run").groupby(["module","seed","run"])) == 390
    assert set(frame("samples").ref) == {"test"}
    methods = {"baseline1":"1","baseline2":"2","baseline3":"3","baseline3b":"3b"}
    block = [r"\begin{table}[t]\centering\small",
             r"\caption{Test scores at 2k updates for synthetic data and 5k for images. Each entry gives the seed mean and sample SD. The reference is local trend 3 or 3b. Lower RMSE and higher AUROC are better. Eligible counts refer to runs.}",
             r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{llrrr}\toprule Cohort & Task & Eligible & JVP & Local trend \\\midrule"]
    for module in labels:
        for r in overall[(overall.module==module) & overall.comparator.isin(["baseline3","baseline3b"])].itertuples():
            measure = "AUROC" if r.task=="2" else "RMSE"
            digits = 3 if r.task=="2" else 2
            v = lambda a,b: f"\u0024{fmt(a,digits)}\\pm {fmt(b,digits)}\u0024"
            block.append(f"{labels[module]} & {r.task} {measure} & {r.eligible}/{r.total} & {v(r.jvp,r.jvp_sd)} & {v(r.reference,r.reference_sd)} " + r"\\")
    tex("forecast_table", block + [r"\bottomrule\end{tabular}\end{table}"])

    rows = [r"Each row compares JVP against the indicated baseline (B) on common observations. $n$ counts eligible runs, and $\Delta$ is JVP minus the baseline. Tasks 1a and 1b report RMSE, Task 2 reports AUROC. Rows with no evaluable pair are undefined. The last row in each block gives the mean paired difference and its sample SD. The companion CSVs also give per-run Spearman correlation, $R^2$, and secondary horizons."]
    for page, which in enumerate([("exp3",), ("exp4",), ("cifar",)]):
        rows.append(r"\clearpage")
        m = which[0]
        rows += [r"\subsection*{" + labels[m] + r" at " + ("5,000" if m=="cifar" else "2,000") +
                 r" updates}",r"\begin{center}\footnotesize\setlength{\tabcolsep}{5pt}",
                 r"\begin{tabular}{llrrrrr}\toprule Task & B & Seed & $n$ & JVP & Baseline & $\Delta$ \\\midrule"]
        for (task,b), part in seeds[seeds.module==m].groupby(["task","comparator"]):
            digits = 3 if task=="2" else 2
            for r in part.itertuples():
                rows.append(f"{task} & {methods[b]} & {r.seed} & {r.eligible}/{r.total} & {fmt(r.jvp,digits)} & {fmt(r.reference,digits)} & {fmt(r.delta,digits)} "+r"\\")
            v=part.delta
            rows.append(r"\multicolumn{5}{r}{Mean paired difference and SD} & \multicolumn{2}{r}{$" +
                        fmt(v.mean(),digits) + r"\pm " + fmt(v.std(),digits) + r"$}\\\midrule")
        rows.append(r"\end{tabular}\end{center}")
    tex("paired_tables", rows)

    gaps = frame("gaps")
    gaps = gaps[gaps.horizon.isin([2000, 5000]) & gaps.predictor.isin(["jvp", "baseline3"])]
    gap_rows = [r"\subsection*{Predicting the gap between architectures}",
                r"Subtract the log change of M3 from M4 or that of the U-Net from DiT. Match training conditions, seed, origin, mode and noise bin. Each entry averages per-pair test RMSE over six matched settings per seed. We compare fixed training trajectories at the primary horizon. These pairs do not switch architecture during training.",
                r"\begin{center}\small\begin{tabular}{llrrr}\toprule",
                r"Cohort & Seed & JVP & Local trend & $\Delta$\\\midrule"]
    for (mod, seed), g in gaps.groupby(["module", "seed"]):
        assert len(g) == 12
        means = g.groupby("predictor").rmse.mean()
        gap_rows.append(" & ".join([labels[mod], str(seed), fmt(means.jvp), fmt(means.baseline3),
                                    fmt(means.jvp - means.baseline3)]) + r"\\")
    gap_rows += [r"\bottomrule\end{tabular}\end{center}"]
    tex("gap_table", gap_rows)
    sample = frame("samples").query("module=='cifar'").copy()
    keys=["kid","coverage_k5","train_affinity","pixel_realized_test_fpr","inception_realized_test_fpr"]
    assert sample[keys].notna().all().all()
    heun = sample.query("sampler=='heun'").groupby('run')
    avg=heun[keys].mean()
    image_lines = [r"\begin{table}[t]\centering\small",
                   r"\caption{CIFAR-10 at 50k training steps and $N=5{,}000$. Each entry averages three seeds. Heun and stochastic EDM use the same 5,000 initial latents per seed and 69 function evaluations. Lower KID and higher coverage are better.}",
                   r"\setlength{\tabcolsep}{5pt}\begin{tabular}{lllrrr}\toprule Model & Loss & Sampler & KID & Coverage & Affinity \\\midrule"]
    for net,title in [("m5a","U-Net"),("m5b","DiT")]:
        for iv,method in [("edm","heun"),("min_snr_5","heun"),("edm","edm_sde")]:
            group=sample[(sample.run==net+"_n5000_"+iv) & (sample.sampler==method)]
            assert len(group)==3
            k=group[keys[:3]].mean()
            image_lines.append(" & ".join([title,"EDM" if iv=="edm" else "Min-SNR",
                                            "Heun" if method=="heun" else "Stochastic",
                                            fmt(k.kid,4),fmt(k.coverage_k5),fmt(k.train_affinity)])+r"\\")
    tex("image_results", image_lines + [r"\bottomrule\end{tabular}\end{table}",r"\input{image_commentary}"])
    more = [r"\subsection*{Image scale and calibration}",r"Means over three seeds at 50k updates with Heun. The last two columns report the realized false positive rates for pixel and Inception distances in percent. The $qw$ control compensates for the sampling bias and the wide U-Net uses base width 128.",
            r"\begin{center}\small\setlength{\tabcolsep}{4pt}\begin{tabular}{llrrrrr}\toprule",
            r"Model & Setting & $N$ & KID & Coverage & Pixel & Feature\\\midrule"]
    for key,row in avg.iterrows():
        model,n,iv=key.split("_",2)
        title="U-Net" if model=="m5a" else "DiT"
        treat={"edm":"EDM","min_snr_5":"Min-SNR","q_low_edm":"Low noise",
               "qw_control_edm":"Matched $qw$","ch128_edm":"Wide"}[iv]
        more.append(" & ".join([title,treat,n[1:],fmt(row.kid,4),fmt(row.coverage_k5),
                         fmt(100*row.pixel_realized_test_fpr,2),fmt(100*row.inception_realized_test_fpr,2)])+r"\\")
    tex("image_appendix",more+[r"\bottomrule\end{tabular}\end{center}"])


if __name__=="__main__":
    main()
