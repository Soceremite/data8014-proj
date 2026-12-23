# RQ1 supplementary coordinate and initialization controls

Fresh standard M3 experiments use D=64, width256, four residual blocks, N=5000, batch64, Adam .001, direct x₀ MSE, log-uniform σ .01–80, spectrum λ ∝ i^-1.5 normalized to trace64. The three seeds are 401–403. Fixed validation has 1024 samples × 10 log-noise centers. Directional errors divide each posterior squared error by its variance before averaging, head first4 and tail last32.

The three arms compare a random orthogonal basis, coordinate-aligned covariance, and random basis with zero output-layer weights and biases. Latent samples and random noise draws are paired, network initialization is identical within seed except the explicit zero intervention. Orthogonal rotation preserves population variance and latent-sample statistics. Adam is coordinate dependent, so rotation invariance is a hypothesis rather than guaranteed.

All nine M3 trajectories pass the existing loss check. Axis seed403 failed at10k with score1.083%, then was independently initialized for20k and passed at0.539%. Every logged value in its first10k exactly reproduces the shorter run. Other scores range0.341%–0.753%, at10k. Thus 110000 total updates include one discarded10k run. No optimizer or model state is loaded into training.

![Curves](../results/siyi_axis/curves.png)

The plot uses the shared first 10,000 steps. Common10k median head/tail errors are axis .00582/.05588, rotated .00532/.05092, and zero .00530/.04782. At1000 steps these are .01407/.22095, .01139/.22429, and .01268/.23876. Rotation changes numerical results modestly without reversing the clear head–tail separation in these runs.

Zero initialization dramatically reduces initial tail error, from1.83681 to .37296, but at1000 steps its tail error is slightly higher than default. Initial prediction quality is therefore insufficient evidence of faster feature acquisition. All conditions retain a large difference between head and tail accuracy. These are three-seed controls at one spectrum and one optimizer, so no universal architecture or coordinate invariance is claimed.

Raw files and eligibility are in results/siyi_axis/summary.csv. The individual directories contain train.csv, curves.csv, start.json, result.json and final.pt. The plotting script joins only the last fresh attempt for each condition. Ruff passed and an orthogonal coordinate round-trip was checked numerically. scripts/siyi_axis.py refuses existing output directories.

## 补充架构对照

另用 scripts/siyi_axis.py extra 训练12条相同条件下的线性与CNN轨迹。线性网络在十个对数噪声中心学习独立矩阵，中间线性插值，端点外截断。输入与 M3 同尺度。CNN 与 RQ2 相同，周期感受野9。共21/21通过。线性与M3的轴对齐403分别从零重跑到20k。合计25万步，图表统一前1万步。

| 架构 | 轴对齐首/尾 | 随机旋转首/尾 |
|---|---:|---:|
| M3 | .00582/.05588 | .00532/.05092 |
| 线性 | .00281/.03660 | .00632/.02331 |
| CNN | .04911/.21611 | .07142/.50538 |

CNN 对基底变化敏感。两组协方差都未强制平移平稳，CNN 的位置共享也可能限制其拟合能力。此处缺少适合 CNN 的空间结构，与 Fourier 实验中的平稳周期信号不同。不能据此泛化到自然图像。旧版第一段为 M3 主对照，最新逐条件表在 [summary.csv](../results/siyi_axis/summary.csv)。
