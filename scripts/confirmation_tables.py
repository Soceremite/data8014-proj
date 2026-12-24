r"""Regenerate typeset tables from the released test results with best-paper formatting.

Formatting conventions:
- Metric headers include explicit direction arrows ($\downarrow$ / $\uparrow$).
- Best values are highlighted in \textbf{bold} and second-best \underline{underlined} where >= 3 comparators exist.
- Captions open with a concise bold takeaway sentence.
- Strictly reads archived CSVs under results/confirmation/test without touching locked files.
"""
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


def style_rank(val: float, ranked_unique: list[float], text: str, use_underline: bool = True) -> str:
    """Wrap text in \\textbf{} if best, \\underline{} if second-best (exact tie-aware)."""
    if pd.isna(val) or not ranked_unique:
        return text
    if abs(val - ranked_unique[0]) < 1e-12:
        return f"\\textbf{{{text}}}"
    if use_underline and len(ranked_unique) >= 2 and abs(val - ranked_unique[1]) < 1e-12:
        return f"\\underline{{{text}}}"
    return text


def unique_sorted(vals, lower_is_better: bool = True) -> list[float]:
    clean = [float(v) for v in vals if pd.notna(v)]
    clean.sort(reverse=not lower_is_better)
    out: list[float] = []
    for v in clean:
        if not out or abs(v - out[-1]) > 1e-12:
            out.append(v)
    return out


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
        r"\caption{\textbf{Uncalibrated 1-step JVP fails magnitude RMSE yet beats local trends on risk-increase AUROC in two of three cohorts.} Pre-registered locked test scores at $H{=}2\text{k}$ (synthetic, 5 seeds) and $H{=}5\text{k}$ (CIFAR-10, 3 seeds; paired seed means $\pm$ SD). Local trend uses Baseline~3 on paths and 3b on forks. Better score per row in \textbf{bold}.}",
        r"\label{tab:forecast}",
        r"\setlength{\tabcolsep}{5pt}",
        r"\begin{tabular}{llrrr}\toprule Cohort & Task (Metric) & Eligible & 1-Step JVP & Local trend (Baseline) \\\midrule",
    ]
    for idx_m, module in enumerate(labels):
        for r in overall[(overall.module == module) & overall.comparator.isin(["baseline3", "baseline3b"])].itertuples():
            is_auroc = r.task == "2"
            measure = r"2 AUROC ($\uparrow$)" if is_auroc else f"{r.task} " + r"RMSE ($\downarrow$)"
            digits = 3 if is_auroc else 2
            jvp_s = f"{fmt(r.jvp, digits)} $\\pm$ {fmt(r.jvp_sd, digits)}"
            ref_s = f"{fmt(r.reference, digits)} $\\pm$ {fmt(r.reference_sd, digits)}"
            jvp_better = (r.jvp > r.reference) if is_auroc else (r.jvp < r.reference)
            if jvp_better:
                jvp_s = f"\\textbf{{{jvp_s}}}"
            else:
                ref_s = f"\\textbf{{{ref_s}}}"
            block.append(f"{labels[module]} & {measure} & {r.eligible}/{r.total} & {jvp_s} & {ref_s} " + r"\\")
        if idx_m < len(labels) - 1:
            block.append(r"\midrule")
    tex("forecast_table", block + [r"\bottomrule\end{tabular}\end{table}"])

    # 2. Appendix D: full per-seed paired tables (Baselines 1, 2, 3/3b)
    rows = [
        r"\paragraph{Per-seed paired comparisons.} The following three pages report each seed individually against Baselines 1, 2, and 3/3b on common observations. $n$ counts eligible runs, and $\Delta$ is JVP minus the baseline. Tasks 1a and 1b report RMSE ($\downarrow$), while Task 2 reports AUROC ($\uparrow$). Better score per seed row is in \textbf{bold}; the last row in each block gives the mean paired difference and its sample SD."
    ]
    for m in ("exp3", "exp4", "cifar"):
        rows.append(r"\clearpage")
        rows += [
            r"\subsection*{" + labels[m] + r" at " + ("5,000" if m == "cifar" else "2,000") + r" updates}",
            r"\begin{center}\footnotesize\setlength{\tabcolsep}{5pt}",
            r"\begin{tabular}{llrrrrr}\toprule Task & Base. & Seed & $n$ & JVP & Baseline & $\Delta$ (JVP$-$Base.) \\\midrule",
        ]
        for (task, b), part in seeds[seeds.module == m].groupby(["task", "comparator"]):
            is_auroc = task == "2"
            digits = 3 if is_auroc else 2
            for r in part.itertuples():
                js = fmt(r.jvp, digits)
                bs = fmt(r.reference, digits)
                if pd.notna(r.jvp) and pd.notna(r.reference):
                    if (r.jvp > r.reference) if is_auroc else (r.jvp < r.reference):
                        js = f"\\textbf{{{js}}}"
                    elif abs(r.jvp - r.reference) > 1e-12:
                        bs = f"\\textbf{{{bs}}}"
                rows.append(f"{task} & {methods[b]} & {r.seed} & {r.eligible}/{r.total} & {js} & {bs} & {fmt(r.delta, digits)} " + r"\\")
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
        r"\caption{\textbf{1-step JVP outperforms local trends on within-run directional ordering in four of five cohorts.} Secondary test Spearman $\rho$ ($\uparrow$) at primary horizons ($H{=}2\text{k}$ synthetic, $5\text{k}$ CIFAR-10). Best per row in \textbf{bold}, second-best \underline{underlined}; Wins count seeds with $\rho_{\mathrm{JVP}} > \rho_{\mathrm{local}}$.}",
        r"\label{tab:spearman}",
        r"\begin{tabular}{llrrrrrr}\toprule Cohort & Task & $\mathrm{SD}(y)$ & JVP $\rho$ ($\uparrow$) & Local $\rho$ ($\uparrow$) & $\Delta\rho$ (JVP$-$Loc) & 1-step $\rho$ ($\uparrow$) & Wins \\\midrule",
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

        v_jvp, v_loc, v_emp = float(sm["jvp"].mean()), float(sm[ref].mean()), float(emp_sm.mean())
        rk = unique_sorted([v_jvp, v_loc, v_emp], lower_is_better=False)
        s_jvp = style_rank(v_jvp, rk, f"{fmt_signed(v_jvp, 3)} $\\pm$ {fmt(sm['jvp'].std(), 3)}")
        s_loc = style_rank(v_loc, rk, f"{fmt_signed(v_loc, 3)} $\\pm$ {fmt(sm[ref].std(), 3)}")
        s_emp = style_rank(v_emp, rk, f"{fmt_signed(v_emp, 3)}")

        spearman_lines.append(
            f"{labels[mod]} & {task} & {fmt(std_y, 3)} & {s_jvp} & {s_loc} & "
            f"${fmt_signed(delta.mean(), 3)}\\pm {fmt(delta.std(), 3)}$ & {s_emp} & {wins} " + r"\\"
        )
    tex("spearman_table", spearman_lines + [r"\bottomrule\end{tabular}\end{table}"])

    # 4. Appendix C: complete 12-cell Exp. 4 phase & test-sample decomposition table
    e4o = outcomes[outcomes.module == "exp4"]
    e4s = samples[samples.module == "exp4"]
    e4m = e4o.merge(e4s[["seed", "run", "copy_rate", "mmd2_multiscale_mean"]], on=["seed", "run"], validate="one_to_one")
    assert len(e4m) == 60
    phase_lines = [
        r"\begin{table}[h!]\centering\footnotesize\setlength{\tabcolsep}{3.5pt}",
        r"\caption{\textbf{Loss-based overfit ($\tau_{\rm cand}$) precedes all 30 sustained-copying runs while probe gating ($\tau_{\rm over}$) misses 41/50 overfitters.} Per-cell summary across 5 confirmation seeds (101--105). Medians are in thousands of updates over triggering seeds; $R_{\rm test}$ and Copy\% are means at 30k updates. Lowest $R_{\rm test}$ and lowest Copy\% per distribution in \textbf{bold}, second-lowest \underline{underlined}.}",
        r"\label{tab:phase}",
        r"\begin{tabular}{lrrrrrrrrrr}\toprule",
        r"Dist. & $N$ & $W$ & Gen & $\tau_{\rm cand}$ & $\tau_{\rm over}$ & Copy & Med $\tau_{\rm cand}$ & Med $\tau_{\rm mem}$ & $R_{\rm test}$ ($\downarrow$) & Copy\% ($\downarrow$) \\\midrule",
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
    for d_key in ("Gauss-Spec", "NonGauss-4thPair"):
        sub = grouped[grouped.dist == d_key]
        rk_r = unique_sorted(sub["r_test"], lower_is_better=True)
        rk_c = unique_sorted(sub["copy_pct"], lower_is_better=True)
        use_u = True
        for r in sub.itertuples():
            c_med = f"{r.cand_med / 1000:g}k" if pd.notna(r.cand_med) else "--"
            m_med = f"{r.mem_med / 1000:g}k" if pd.notna(r.mem_med) else "--"
            rs = style_rank(r.r_test, rk_r, fmt(r.r_test, 3), use_underline=use_u)
            cs = style_rank(r.copy_pct, rk_c, fmt(r.copy_pct, 2), use_underline=use_u)
            phase_lines.append(
                f"{dist_short[r.dist]} & {int(r.n)} & {int(r.width)} & {r.gen}/5 & {r.cand}/5 & {r.over}/5 & {r.mem}/5 & "
                f"{c_med} & {m_med} & {rs} & {cs} " + r"\\"
            )
        if d_key == "Gauss-Spec":
            phase_lines.append(r"\midrule")
    tex("phase_table", phase_lines + [r"\bottomrule\end{tabular}\end{table}"])

    # 5. Appendix C/D: architecture gap table
    gaps = frame("gaps")
    gaps = gaps[gaps.horizon.isin([2000, 5000]) & gaps.predictor.isin(["jvp", "baseline3"])]
    gap_rows = [
        r"\begin{table}[h!]\centering\small",
        r"\caption{\textbf{Local trends outperform uncalibrated 1-step JVP when predicting cross-architecture log-error gaps.} Mean per-pair test RMSE ($\downarrow$) subtracting M3 from M4 (Exp.~3) or U-Net from DiT (CIFAR-10) over 6 matched conditions per seed. Better score per row in \textbf{bold}.}",
        r"\label{tab:arch_gap}",
        r"\begin{tabular}{llrrr}\toprule",
        r"Cohort & Seed & 1-Step JVP ($\downarrow$) & Local trend ($\downarrow$) & $\Delta$ (JVP$-$Loc) \\\midrule",
    ]
    prev_mod = None
    for (mod, seed), g in gaps.groupby(["module", "seed"]):
        assert len(g) == 12
        if prev_mod is not None and mod != prev_mod:
            gap_rows.append(r"\midrule")
        prev_mod = mod
        means = g.groupby("predictor").rmse.mean()
        js = fmt(means.jvp)
        bs = fmt(means.baseline3)
        if means.jvp < means.baseline3:
            js = f"\\textbf{{{js}}}"
        else:
            bs = f"\\textbf{{{bs}}}"
        gap_rows.append(" & ".join([labels[mod], str(seed), js, bs, fmt(means.jvp - means.baseline3)]) + r"\\")
    gap_rows += [r"\bottomrule\end{tabular}\end{table}"]
    tex("gap_table", gap_rows)

    # 6. Main-text Table 2 & Appendix C image table (best bold, second underlined, explicit arrows)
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
        r"\caption{\textbf{Static Min-SNR-5 and stochastic sampling invert across CIFAR-10 architectures while decoupling from denoising risk.} Three-seed means at 50k steps and $N{=}5{,}000$; Heun and Stochastic EDM share 5,000 initial latents and 69 NFE. Best per architecture in \textbf{bold}, second-best \underline{underlined}.}",
        r"\label{tab:cifar_main}",
        r"\setlength{\tabcolsep}{4.5pt}\begin{tabular}{lllrrrr}\toprule Model & Loss & Sampler & KID ($\downarrow$) & Cov. ($\uparrow$) & $R_{\rm test}$ ($\downarrow$) & Affinity \\\midrule",
    ]
    for idx_net, (net, title) in enumerate([("m5a", "U-Net"), ("m5b", "DiT-S/4")]):
        rows_net = []
        for iv, method in [("edm", "heun"), ("min_snr_5", "heun"), ("edm", "edm_sde")]:
            group = sample[(sample.run == net + "_n5000_" + iv) & (sample.sampler == method)]
            assert len(group) == 3
            k = group[keys[:4]].mean()
            rows_net.append((
                "EDM (Base.)" if (iv == "edm" and method == "heun") else ("Min-SNR-5" if iv == "min_snr_5" else "EDM"),
                "Heun ODE" if method == "heun" else "Stoch. SDE",
                float(k.kid), float(k.coverage_k5), float(k.R_test), float(k.train_affinity),
            ))
        rk_kid = unique_sorted([r[2] for r in rows_net], lower_is_better=True)
        rk_cov = unique_sorted([r[3] for r in rows_net], lower_is_better=False)
        rk_rt = unique_sorted([r[4] for r in rows_net], lower_is_better=True)
        for loss_lbl, samp_lbl, kv, cv, rv, av in rows_net:
            image_lines.append(" & ".join([
                title, loss_lbl, samp_lbl,
                style_rank(kv, rk_kid, fmt(kv, 4)),
                style_rank(cv, rk_cov, fmt(cv, 3)),
                style_rank(rv, rk_rt, fmt(rv, 3)),
                fmt(av, 3),
            ]) + r"\\")
        if idx_net == 0:
            image_lines.append(r"\midrule")
    tex("image_results", image_lines + [r"\bottomrule\end{tabular}\end{table}", r"\input{image_commentary}"])

    heun = sample.query("sampler=='heun'").groupby("run")[keys].mean().reset_index()
    treat_map = {
        "edm": ("EDM", 0),
        "min_snr_5": ("Min-SNR-5", 1),
        "q_low_edm": ("Low noise", 2),
        "qw_control_edm": (r"Matched $qw$", 3),
        "ch128_edm": ("Wide (128)", 4),
    }
    parsed = []
    for row in heun.itertuples():
        model, n_tok, iv = row.run.split("_", 2)
        treat_label, treat_ord = treat_map[iv]
        parsed.append({
            "model_ord": 0 if model == "m5a" else 1,
            "model": "U-Net" if model == "m5a" else "DiT-S/4",
            "treat_ord": treat_ord,
            "treat": treat_label,
            "n": int(n_tok[1:]),
            "r_test": float(row.R_test),
            "kid": float(row.kid),
            "cov": float(row.coverage_k5),
            "aff": float(row.train_affinity),
            "pix_copy": float(100.0 * row.pixel_copy_rate),
            "pix_fpr": float(100.0 * row.pixel_realized_test_fpr),
            "inc_fpr": float(100.0 * row.inception_realized_test_fpr),
        })
    parsed.sort(key=lambda d: (d["model_ord"], d["treat_ord"], d["n"]))
    more = [
        r"\begin{table}[h!]\centering\footnotesize\setlength{\tabcolsep}{3.2pt}",
        r"\caption{\textbf{CIFAR-10 scaling sweep exposes a 14.6$\times$ pixel-flagging gap between U-Net (17.10\%) and DiT-S/4 (1.17\%) at $N{=}1{,}000$.} Three-seed means at 50k updates with Heun; EDM rows sorted numerically by $N$. Best per architecture in \textbf{bold}, second-best \underline{underlined} on $R_{\rm test}$, KID, and Coverage.}",
        r"\label{tab:cifar_app}",
        r"\begin{tabular}{llrrrrrrrr}\toprule",
        r"Model & Setting & $N$ & $R_{\rm test}$ ($\downarrow$) & KID ($\downarrow$) & Cov. ($\uparrow$) & Aff. & Copy\% ($\downarrow$) & Pix.\ FPR & Feat.\ FPR \\\midrule",
    ]
    for m_ord in (0, 1):
        sub_m = [d for d in parsed if d["model_ord"] == m_ord]
        rk_r = unique_sorted([d["r_test"] for d in sub_m], lower_is_better=True)
        rk_k = unique_sorted([d["kid"] for d in sub_m], lower_is_better=True)
        rk_c = unique_sorted([d["cov"] for d in sub_m], lower_is_better=False)
        for d in sub_m:
            more.append(" & ".join([
                d["model"], d["treat"], f"{d['n']:,}",
                style_rank(d["r_test"], rk_r, fmt(d["r_test"], 3)),
                style_rank(d["kid"], rk_k, fmt(d["kid"], 4)),
                style_rank(d["cov"], rk_c, fmt(d["cov"], 3)),
                fmt(d["aff"], 3),
                fmt(d["pix_copy"], 2), fmt(d["pix_fpr"], 2), fmt(d["inc_fpr"], 2),
            ]) + r"\\")
        if m_ord == 0:
            more.append(r"\midrule")
    tex("image_appendix", more + [r"\bottomrule\end{tabular}\end{table}"])


if __name__ == "__main__":
    main()
