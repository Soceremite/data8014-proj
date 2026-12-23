# RQ3 supplementary strength and alignment experiment

This supplement changes the non-Gaussian strength μ in one principal coordinate while retaining the same covariance. Arms G, H0.6, H0.9, T0.6, T0.9 use Gaussian data or a symmetric two-Gaussian mixture in the highest or lowest variance coordinate. The coordinate has conditional component means ±μ√λ and within-component variance λ(1−μ²). The other coordinates remain Gaussian. The analytic posterior combines linear shrinkage with the exact tanh posterior mean of the mixture sign.

The model is M3 width64, D64 and N5000, Adam .001, batch64, direct x0, log-uniform σ .01–80. Width differs from the main width256 experiment, so this is a controlled supplementary experiment. Paired seeds501–503 are new. Each budget10k,20k,40k,80k,160k starts from the same random seed and an empty Adam without loading a checkpoint. All completed attempts remain on disk. The unchanged siyi_loss.check certifies the original objective using train loss blocks100 and fixed validation1024 ×10 noise centers every200 steps. Uncertified arms cannot establish conclusions.

Nonlinear gain is the difference between best linear excess risk and model excess risk on the modified coordinate. It is reported by noise bin and over bins. The head/tail comparison changes the directional SNR as well as the alignment. Raw gains should be accompanied by the available nonlinear improvement before interpreting their sizes. More than the fourth cumulant changes with μ.

Run scripts/siyi_nl2_report.py after training to collect completed attempts. summary.csv records the accepted status and diagnostic score. The plotting script uses the last completed attempt when a fresh longer run is still active and must be read with that status.

Bardone et al. §4.2 derive a benefit from correlations between latent variables. Head/tail placement here changes directional SNR and does not reproduce that latent-correlation theorem or its sample-complexity scaling. The same-covariance Gaussian comparison and late nonlinear gain test a related empirical mechanism. Source https://arxiv.org/html/2603.12901v1 .

All 15 trajectories passed the unchanged 1% native-loss criterion. Accepted budgets span10k–40k and sum310,000 updates, with additional discarded shorter attempts retained. Scores range .514%–.953%. H0.9 has two positive final all-noise gains at40k, .0411 and .0371, while its 10k seed remains negative at−.1594. The common10k comparison therefore cannot establish a reproducible positive high-order benefit. T0.9 stays negative for all three seeds. The gain curves and variance-normalized alignment.png show that passing aggregate loss does not ensure nonlinear structure is learned. Extended medians beyond10k have fewer seeds and must not be interpreted as paired three-seed results. G records tail-coordinate gain only and is not a matched head-coordinate benchmark.

Validation consisted of compilation, Ruff, unchanged gate recomputation and visual curve review. Every optimizer was empty at start. No checkpoint was read by training.

## 最终等预算复核

为消除早停时间差，另从零训练 H0.9 的501及 T0.9 三个种子到40k，全部通过，逐条验证前10k训练块与10k权重和原档完全一致。结合已训练到40k的两个H0.9种子，得到[配对曲线](../results/siyi_nl2_long/paired.png)。三个种子最高方差坐标40k的十箱平均收益为 +.0240、+.0411、+.0371，最低方差坐标为 −.0181、−.0206、−.0191。收益为该坐标原始量纲，只比较符号，不能直接比较大小。正收益有反复，三个头部种子均到39k以后才持续为正，观察尾段很短。不能确立稳定起始时刻。

[独立匹配 SNR 复核](../results/siyi_nl2/matched_snr.png)使用每种子8192个新样本，10k共同权重，在两端分别调 σ 使 λ/σ² 相同，增益除以 λ。SNR=4，μ=.9 时头部三个种子为 +.00776、+.01728、+.01307，高斯训练在同一测试分布为 −.00764、−.00546、−.00450。尾部中位 −.7960。μ=.6 头部中位 −.01053。此处 G 额外双评了两个方向，补充前期仅看尾部的对照。匹配单个方向的 SNR 仍使全局 σ 不同。比较不等同于改变潜变量的相关性，也没有证明所有高阶信息的学习顺序。相同的 μ 会同时改变多个偶数阶矩。

复现顺序为 scripts/siyi_nl2.py、scripts/siyi_nl2.py long、scripts/siyi_nl2_report.py、scripts/siyi_nl2_snr.py、scripts/siyi_nl2_long_report.py。前两项为从零训练，需空目录。最新验收见[合并表](../results/siyi_features/certified.csv)。
