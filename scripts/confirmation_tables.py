"""Regenerate typeset tables from the released test results."""
from pathlib import Path
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1]
paper = root / "paper"
data = root / "results/confirmation"
labels = {"exp3": "Exp. 3", "exp4": "Exp. 4", "cifar": "CIFAR"}


def fmt(x, digits=3):
    return f"{x:.{digits}f}" if pd.notna(x) else "--"


def fmt_signed(x, digits=3):
    if pd.isna(x):
        return "--"
    sign = "+" if x > 0 else ""
    return f"{sign}{x:.{digits}f}"


def tex(name, lines):
    (paper / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf8")


def main():
    def frame(name):
        return pd.read_csv(data / "test" / (name + ".csv"))

    primary = lambda df: df[(df.horizon.isin([2000, 5000])) & (df.comparator != "emp")]
    overall = primary(frame("overall"))
    seeds = primary(frame("per_seed"))
    outcomes = frame("outcomes")
    samples = frame("samples")
    per_run = frame("per_run")
    assert len(outcomes) == 192 and len(samples) == 108
    assert len(per_run.groupby(["module", "seed", "run"])) == 390
    assert set(samples.ref) == {"test"}

    methods = {"baseline1": "1", "baseline2": "2", "baseline3": "3", "baseline3b": "3b"}

    # 1. Main-text Table 1: pre-registered primary test scores (RMSE & AUROC)
    block = [
        r"\begin{table}[t]\centering\small",
        r"\caption{Pre-registered primary test scores at 2k updates (synthetic) and 5k updates (CIFAR-10). Entries report paired seed means and sample SDs across 5 synthetic or 3 image seeds. Local trend is baseline 3 on paths and 3b on forks. Lower RMSE and higher AUROC are better; eligible counts refer to runs.}",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{llrrr}\toprule Cohort & Task & Eligible & JVP & Local trend \\\midrule",
    ]
    for module in labels:
        for r in overall[(overall.module == module) & overall.comparator.isin(["baseline3", "baseline3b"])].itertuples():
            measure = "AUROC" if r.task == "2" else "RMSE"
            digits = 3 if r.task == "2" else 2
            v = lambda a, b: f"${fmt(a, digits)}\\pm {fmt(b, digits)}$"
            block.append(f"{labels[module]} & {r.task} {measure} & {r.eligible}/{r.total} & {v(r.jvp, r.jvp_sd)} & {v(r.reference, r.reference_sd)} " + r"\\")
    tex("forecast_table", block + [r"\bottomrule\end{tabular}\end{table}"])

    # 2. Appendix D: full per-seed paired tables (Baselines 1, 2, 3/3b)
    rows = [
        r"\paragraph{Per-seed paired comparisons.} The following three pages report each seed individually against Baselines 1, 2, and 3/3b on common observations. $n$ counts eligible runs, and $\Delta$ is JVP minus the baseline. Tasks 1a and 1b report RMSE, Task 2 reports AUROC. Rows with no evaluable pair are undefined. The last row in each block gives the mean paired difference and its sample SD."
    ]
    for m in ("exp3", "exp4", "cifar"):
        rows.append(r"\clearpage")
        rows += [
            r"\subsection*{" + labels[m] + r" at " + ("5,000" if m == "cifar" else "2,000") + r" updates}",
            r"\begin{center}\footnotesize\setlength{\tabcolsep}{5pt}",
            r"\begin{tabular}{llrrrrr}\toprule Task & B & Seed & $n$ & JVP & Baseline & $\Delta$ \\\midrule",
        ]
        for (task, b), part in seeds[seeds.module == m].groupby(["task", "comparator"]):
            digits = 3 if task == "2" else 2
            for r in part.itertuples():
                rows.append(f"{task} & {methods[b]} & {r.seed} & {r.eligible}/{r.total} & {fmt(r.jvp, digits)} & {fmt(r.reference, digits)} & {fmt(r.delta, digits)} " + r"\\")
            v = part.delta
            rows.append(
                r"\multicolumn{5}{r}{Mean paired difference and SD} & \multicolumn{2}{r}{$"
                + fmt(v.mean(), digits)
                + r"\pm "
                + fmt(v.std(), digits)
                + r"$}\\\midrule"
            )
        rows.append(r"\end{tabular}\end{center}")
    tex("paired_tables", rows)

    # 3. Appendix D: secondary Spearman ordering & target dispersion table (from test/per_run.csv)
    spearman_lines = [
        r"\subsection*{Secondary rank-ordering and target-dispersion audit}",
        r"To separate uncalibrated amplitude blow-up from directional mode--bin ordering, we aggregate the per-run test Spearman rank correlation $\rho$ already logged in \texttt{results/confirmation/test/per\_run.csv} using the same seed-first paired protocol (equal weight per run within seed, then equal weight across seeds). $\mathrm{SD}(y)$ denotes the implied within-run standard deviation of the test log-change targets recovered from $(1-R^2)^{-1/2}\,\mathrm{RMSE}$ (equivalent to a constant-mean predictor RMSE).",
        r"\begin{table}[h!]\centering\footnotesize\setlength{\tabcolsep}{4pt}",
        r"\caption{Secondary test rank correlation (Spearman $\rho\,\uparrow$) at the primary horizons ($H=2\text{k}$ synthetic, $5\text{k}$ CIFAR-10), paired against local trend (3 or 3b) and finite single-step (\texttt{emp}). Wins count seeds with $\rho_{\mathrm{JVP}} > \rho_{\mathrm{local}}$.}",
        r"\label{tab:spearman}",
        r"\begin{tabular}{llrrrrrr}\toprule Cohort & Task & $\mathrm{SD}(y)$ & JVP $\rho$ & Local $\rho$ & $\Delta\rho$ (JVP$-$Loc) & 1-step $\rho$ & Wins \\\midrule",
    ]
    specs = [
        ("exp3", "1a", 2000, "baseline3"),
        ("exp3", "1b", 2000, "baseline3b"),
        ("exp4", "1a", 2000, "baseline3"),
        ("cifar", "1a", 5000, "baseline3"),
        ("cifar", "1b", 5000, "baseline3b"),
    ]
    for mod, task, h, ref in specs:
        sub = per_run[(per_run.module == mod) & (per_run.task == task) & (per_run.horizon == h)
                      & (per_run.predictor.isin(["jvp", ref, "emp"]))]
        piv = sub.pivot(index=["seed", "run"], columns="predictor", values="spearman")
        valid = piv[["jvp", ref]].dropna()
        sm = valid.groupby("seed").mean()
        delta = sm["jvp"] - sm[ref]
        emp_sm = piv["emp"].dropna().groupby("seed").mean()
        jvp_rows = sub[sub.predictor == "jvp"]
        std_y = (jvp_rows.rmse / np.sqrt(1.0 - jvp_rows.r2)).groupby(jvp_rows.seed).mean().mean()
        wins = f"{int((delta > 0).sum())}/{len(delta)}"
        spearman_lines.append(
            f"{labels[mod]} & {task} & {fmt(std_y, 3)} & "
            f"${fmt_signed(sm['jvp'].mean(), 3)}\\pm {fmt(sm['jvp'].std(), 3)}$ & "
            f"${fmt_signed(sm[ref].mean(), 3)}\\pm {fmt(sm[ref].std(), 3)}$ & "
            f"${fmt_signed(delta.mean(), 3)}\\pm {fmt(delta.std(), 3)}$ & "
            f"${fmt_signed(emp_sm.mean(), 3)}$ & {wins} " + r"\\"
        )
    tex("spearman_table", spearman_lines + [r"\bottomrule\end{tabular}\end{table}"])

    # 4. Appendix C: complete 12-cell Exp. 4 phase & test-sample decomposition table
    e4o = outcomes[outcomes.module == "exp4"]
    e4s = samples[samples.module == "exp4"]
    e4m = e4o.merge(e4s[["seed", "run", "copy_rate", "mmd2_multiscale_mean"]], on=["seed", "run"], validate="one_to_one")
    assert len(e4m) == 60
    phase_lines = [
        r"\subsection*{Exp. 4 per-cell overfitting, probe corroboration and copying}",
        r"Each row summarizes all five confirmation seeds (101--105) for one pilot-selected finite-sample cell. Loss overfit ($\tau_{\rm cand}$) counts sustained rising validation loss with falling fixed-training loss; probe-gated ($\tau_{\rm over}$) additionally requires a positive first-order inner product inside $[\tau_{\rm cand},\tau_{\rm cand}+1{,}000]$. Medians are reported in thousands of updates over triggering seeds; final $R_{\rm test}$ and copy rate (\%) are means at 30k updates on locked test targets.",
        r"\begin{center}\footnotesize\setlength{\tabcolsep}{3.6pt}\begin{tabular}{lrrrrrrrrrr}\toprule",
        r"Dist. & $N$ & $W$ & Gen & $\tau_{\rm cand}$ & $\tau_{\rm over}$ & Copy & Med $\tau_{\rm cand}$ & Med $\tau_{\rm mem}$ & $R_{\rm test}$ & Copy \% \\\midrule",
    ]
    dist_order = {"Gauss-Spec": 0, "NonGauss-4thPair": 1}
    dist_short = {"Gauss-Spec": "Gauss", "NonGauss-4thPair": "NonGauss"}
    grouped = e4m.groupby(["dist", "n", "width"], as_index=False).agg(
        gen=("tau_gen", "count"),
        cand=("tau_over_candidate", "count"),
        over=("tau_over", "count"),
        mem=("tau_mem", "count"),
        cand_med=("tau_over_candidate", "median"),
        mem_med=("tau_mem", "median"),
        r_test=("R_test", "mean"),
        copy_pct=("copy_rate", lambda x: 100.0 * x.mean()),
    )
    grouped["_ord"] = grouped["dist"].map(dist_order)
    grouped = grouped.sort_values(["_ord", "n", "width"])
    for r in grouped.itertuples():
        c_med = f"{r.cand_med / 1000:g}k" if pd.notna(r.cand_med) else "--"
        m_med = f"{r.mem_med / 1000:g}k" if pd.notna(r.mem_med) else "--"
        phase_lines.append(
            f"{dist_short[r.dist]} & {int(r.n)} & {int(r.width)} & {r.gen}/5 & {r.cand}/5 & {r.over}/5 & {r.mem}/5 & "
            f"{c_med} & {m_med} & {fmt(r.r_test, 3)} & {fmt(r.copy_pct, 2)} " + r"\\"
        )
    tex("phase_table", phase_lines + [r"\bottomrule\end{tabular}\end{center}"])

    # 5. Appendix C/D: architecture gap table
    gaps = frame("gaps")
    gaps = gaps[gaps.horizon.isin([2000, 5000]) & gaps.predictor.isin(["jvp", "baseline3"])]
    gap_rows = [
        r"\subsection*{Predicting the gap between architectures}",
        r"Subtract the log change of M3 from M4 or that of the U-Net from DiT. Match training conditions, seed, origin, mode and noise bin. Each entry averages per-pair test RMSE over six matched settings per seed. We compare fixed training trajectories at the primary horizon. These pairs do not switch architecture during training.",
        r"\begin{center}\small\begin{tabular}{llrrr}\toprule",
        r"Cohort & Seed & JVP & Local trend & $\Delta$\\\midrule",
    ]
    for (mod, seed), g in gaps.groupby(["module", "seed"]):
        assert len(g) == 12
        means = g.groupby("predictor").rmse.mean()
        gap_rows.append(" & ".join([labels[mod], str(seed), fmt(means.jvp), fmt(means.baseline3),
                                    fmt(means.jvp - means.baseline3)]) + r"\\")
    gap_rows += [r"\bottomrule\end{tabular}\end{center}"]
    tex("gap_table", gap_rows)

    # 6. Main-text Table 2 & Appendix C image table (numerically sorted + R_test, Affinity, Pix. copy %)
    sample = samples.query("module=='cifar'").copy()
    cf_out = outcomes.query("module=='cifar'")[["seed", "run", "R_test"]]
    sample = sample.merge(cf_out, on=["seed", "run"], how="left", validate="many_to_one")
    keys = [
        "kid", "coverage_k5", "train_affinity", "R_test",
        "pixel_copy_rate", "pixel_realized_test_fpr", "inception_realized_test_fpr",
    ]
    assert sample[keys].notna().all().all()
    image_lines = [
        r"\begin{table}[t]\centering\small",
        r"\caption{CIFAR-10 at 50k training steps and $N=5{,}000$. Each entry averages three seeds. Heun and stochastic EDM use the same 5,000 initial latents per seed and 69 function evaluations. Lower KID and higher coverage are better.}",
        r"\setlength{\tabcolsep}{5pt}\begin{tabular}{lllrrr}\toprule Model & Loss & Sampler & KID & Coverage & Affinity \\\midrule",
    ]
    for net, title in [("m5a", "U-Net"), ("m5b", "DiT")]:
        for iv, method in [("edm", "heun"), ("min_snr_5", "heun"), ("edm", "edm_sde")]:
            group = sample[(sample.run == net + "_n5000_" + iv) & (sample.sampler == method)]
            assert len(group) == 3
            k = group[keys[:3]].mean()
            image_lines.append(" & ".join([
                title,
                "EDM" if iv == "edm" else "Min-SNR",
                "Heun" if method == "heun" else "Stochastic",
                fmt(k.kid, 4), fmt(k.coverage_k5), fmt(k.train_affinity),
            ]) + r"\\")
    tex("image_results", image_lines + [r"\bottomrule\end{tabular}\end{table}", r"\input{image_commentary}"])

    heun = sample.query("sampler=='heun'").groupby("run")[keys].mean().reset_index()
    treat_map = {
        "edm": ("EDM", 0),
        "min_snr_5": ("Min-SNR", 1),
        "q_low_edm": ("Low noise", 2),
        "qw_control_edm": (r"Matched $qw$", 3),
        "ch128_edm": ("Wide", 4),
    }
    parsed = []
    for row in heun.itertuples():
        model, n_tok, iv = row.run.split("_", 2)
        treat_label, treat_ord = treat_map[iv]
        parsed.append({
            "model_ord": 0 if model == "m5a" else 1,
            "model": "U-Net" if model == "m5a" else "DiT",
            "treat_ord": treat_ord,
            "treat": treat_label,
            "n": int(n_tok[1:]),
            "r_test": row.R_test,
            "kid": row.kid,
            "cov": row.coverage_k5,
            "aff": row.train_affinity,
            "pix_copy": 100.0 * row.pixel_copy_rate,
            "pix_fpr": 100.0 * row.pixel_realized_test_fpr,
            "inc_fpr": 100.0 * row.inception_realized_test_fpr,
        })
    parsed.sort(key=lambda d: (d["model_ord"], d["treat_ord"], d["n"]))
    more = [
        r"\subsection*{Image scale, copying rates and calibration}",
        r"Means over three seeds at 50k updates with Heun, sorted numerically by sample size $N$. The final three columns report raw pixel copy rate (\%) and realized test false positive rates (\%) for pixel and Inception detectors. At $N=1{,}000$, U-Net reaches 17.10\% pixel copying (277--373 distinct training images per seed, Fisher $p<10^{-112}$) but is filtered by the heuristic $\text{unique\_fraction}\ge 0.5$ collapse gate ($0.368$--$0.400$), whereas DiT remains near the 1\% calibration floor (1.17\%).",
        r"\begin{center}\footnotesize\setlength{\tabcolsep}{3.5pt}\begin{tabular}{llrrrrrrrr}\toprule",
        r"Model & Setting & $N$ & $R_{\rm test}$ & KID & Cov. & Aff. & Pix. copy & Pix. FPR & Feat. FPR\\\midrule",
    ]
    for d in parsed:
        more.append(" & ".join([
            d["model"], d["treat"], str(d["n"]),
            fmt(d["r_test"], 3), fmt(d["kid"], 4), fmt(d["cov"], 3), fmt(d["aff"], 3),
            fmt(d["pix_copy"], 2), fmt(d["pix_fpr"], 2), fmt(d["inc_fpr"], 2),
        ]) + r"\\")
    tex("image_appendix", more + [r"\bottomrule\end{tabular}\end{center}"])


if __name__ == "__main__":
    main()
