# Part I · Optimization and Convergence

> 当前训练收敛只按[训练和验证 loss 的稳定性](SIYI_LOSS_PLAN.md)判定。[复核结果](SIYI_LOSS_RESULTS.md)单列生成诊断。

**研究计划与文献综述 | DATA 8014 · Siyi | 待开展的实验**

> How do data statistics and diffusion training choices affect how fast and how stably a denoiser learns?

## 1. 研究范围

固定训练预算，比较模型达到同一去噪精度所需的更新次数、达标后是否反弹，以及训练末期仍有多少误差。横轴用优化器更新步数 k，扩散时间 t 只表示加噪阶段。实际耗时单列。采样器推理速度不在本节范围内。

| 研究因素 | 核心问题 | 当前证据 |
|---|---|---|
| Data Distribution & Geometry | 整体方差、特征谱、高阶统计、维度怎样影响整体误差曲线？ | 谱和高阶统计有训练曲线与受限理论。维度结果较多涉及样本量。 |
| Noise Schedule | Linear、Cosine、Exponential 在统一验证集上的快慢排序是否稳定？ | 原始训练损失与生成指标可能给出不同排序。 |
| Timestep Sampling & Curriculum | 将训练预算分配给哪些噪声，按什么顺序学习？ | 重要性采样和按难度训练都有实证支持，适用条件不同。 |
| Prediction Parameterization | 同一去噪任务用不同输出形式，达标时间与稳定性怎样变化？ | 输出形式与损失权重、数据维度、网络容量存在交互。 |

整体收敛是主结果。各主方向的先后顺序、不同噪声任务的梯度冲突、隐藏层表征、泛化与记忆分别留给项目其他部分。优化器、学习率、架构、初始化、批量大小和显式损失权重作为控制变量。EDM 作为带预条件的组合对照。

## 2. 已有工作、结论与待验证问题

### 2.1 Data Distribution & Geometry

| 因素 | 代表论文与已有结论 | 本项目要验证什么 |
|---|---|---|
| 整体方差 Variance | [Chen, On the Importance of Noise Scheduling, §2.2](https://arxiv.org/abs/2301.10972) 说明数据缩放改变有效信噪比。固定加噪过程时，数据乘 b > 0 会使 log-SNR 平移 2 log b。没有给出方差越大、优化越快的通则。 | 保持谱形状，分别固定噪声尺度、匹配有效 SNR。两种设置下，方差带来的速度差异还剩多少？ |
| 特征谱 Covariance spectrum | [Wang & Pehlevan, NeurIPS 2025](https://arxiv.org/abs/2503.03206) 在线性等设定中得到模态方差恢复时间与特征值成反比。局部卷积可改变该规律。[Generalization Dynamics of Linear Diffusion Models, §3.3](https://arxiv.org/html/2505.24769v1) 进一步显示线性模型的各方向训练速率也受噪声水平影响。模态恢复时间不能直接当作整体 MSE 达标时间。 | 固定总方差和维度，令特征值按 i 的负 β 次幂衰减。谱越陡，是否越容易出现前期迅速下降、后期长时间停滞？ |
| 高阶统计 Higher-order statistics | [Bardone, Merger & Goldt, ICML 2026, Fig. 1](https://arxiv.org/html/2603.12901v1) 用相同均值、协方差的高斯对照评测同一模型。CIFAR 实验前约千步的噪声预测误差接近，之后真实数据误差更低，支持先利用二阶结构、再利用高阶依赖。理论中高低阶结构的关联能降低学习难度。[会议版](https://proceedings.mlr.press/v306/bardone26a.html) | 比较矩匹配的 Gaussian 与 Gaussian mixture。高阶结构被利用的时间，是否对应整体曲线的第二阶段下降？不预设峰度越大越慢。 |
| 维度 Dimensionality | [Wang et al., JMLR 2026](https://www.jmlr.org/beta/papers/v27/25-1522.html) 在低秩高斯混合与特定参数化下，所需样本数随内在维度线性增长。[线性扩散模型研究](https://arxiv.org/html/2505.24769v1) 指出样本数与维度之比也影响训练和泛化。样本复杂度不能换算成通用的优化步数规律。 | 分别固定内在维度 r 改变环境维度 D，固定 D 改变 r。报告 N/D、参数量及每维误差，区分数据不足和优化缓慢。 |

### 2.2 Noise Schedule

- [A Comparative Study of Noise Schedules in DDPMs, Fig. 4](https://www.cys.cic.ipn.mx/index.php/CyS/article/viewFile/5643/4088#page=9) 比较 MNIST、Fashion-MNIST、CIFAR-10 上五种调度。按各自的训练 MSE，Linear 下降最快，Exponential 最慢，Cosine 居中。该排序依赖作者使用的调度公式和训练分布。
- [Nichol & Dhariwal, Improved DDPM, ICML 2021, §3.2、Table 1](https://proceedings.mlr.press/v139/nichol21a/nichol21a.pdf) 在 ImageNet 64×64、200K 次更新、4000 个扩散步、简化损失下，Linear 换成 Cosine 后 FID 从 31.3 降到 27.0，NLL 从 3.77 降到 3.68。这支持相同预算下的质量改善，无法证明更早达到统一去噪误差阈值。

**待验证问题**　训练 MSE 上的排序能否在固定验证噪声分布上复现？先明确线性变化的是 β、指数变化的是 σ 还是其他量，并保存实际公式与端点。第一轮均匀采样 t，比较完整训练方案。第二轮匹配实际 log-SNR 分布、输入尺度和噪声条件编码。若差异只剩时间变量重命名，第二轮应作为等价性检查。

### 2.3 Timestep Sampling & Curriculum

| 论文 | 观察与证据边界 |
|---|---|
| [Improved DDPM, §3.3、Fig. 6–7](https://proceedings.mlr.press/v139/nichol21a/nichol21a.pdf) | 直接优化变分目标时梯度噪声较大。按各时间步损失二阶矩的平方根采样并做重要性校正，改善了该目标的训练。不能据此保证所有 MSE 目标都加速。 |
| [Adaptive Non-Uniform Timestep Sampling, Fig. 1、Table 1](https://arxiv.org/abs/2411.09998) | 作者识别出高方差时间步造成的训练瓶颈，动态调整采样概率，在若干固定训练预算下改善 FID。统一去噪误差仍需另测。 |
| [Denoising Task Difficulty-based Curriculum, ICLR 2025, §4.1、Fig. 1](https://arxiv.org/pdf/2403.10348) | 将噪声分为 20 个区间并分别训练模型，DiT、EDM、SiT 的高噪声任务归一化损失通常收敛更快。由易到难的课程在作者设置中有效。分区单训难度与共享网络的最佳顺序是两个问题。 |
| [Towards Faster Training of Diffusion Models](https://arxiv.org/abs/2404.07946) | 噪声预测在接近纯噪声时较容易，逐步减少简单时间步的训练频率可以提高作者实验中的训练效率。 |

**待验证问题**　采样频率和出现顺序分别贡献多少？频率实验比较 Uniform、Log-Uniform、Log-Normal 和重要性采样，注明均匀分布所用变量。目标分布为 p、实际采样为 q 时，用 p/q 校正并保证覆盖全部目标区间。无校正的结果单独报告。课程实验对完全相同的一组噪声样本做随机、高到低、低到高三种排序，核对累计分箱计数相同。再检验最佳顺序是否随预测目标变化。

### 2.4 Prediction Parameterization

| 论文 | 观察与证据边界 |
|---|---|
| [Ho et al., DDPM, NeurIPS 2020, §3.2、4.2](https://arxiv.org/pdf/2006.11239) | 简化噪声预测目标取得较好生成表现。正式消融主要比较反向均值与噪声预测，没有建立 ε 和 x₀ 的普适训练速度排序。 |
| [Salimans & Ho, Progressive Distillation, ICLR 2022, §5.1、Table 1](https://arxiv.org/pdf/2202.00512) | 从头训练时，多种稳定组合的最佳生成指标接近，ε 预测搭配截断 SNR 权重曾发生发散。采样数值稳定性与训练收敛速度要分开。 |
| [Karras et al., EDM, NeurIPS 2022, §5](https://arxiv.org/abs/2206.00364) | 通过输入缩放、跳连和输出缩放平衡网络所见尺度。标量预条件依赖数据尺度假设，无法保证每个主方向都具有单位方差。 |
| [Li & He, Back to Basics, Appendix B.1、Fig. 7](https://arxiv.org/html/2511.13720v1#A2.SS1) | 在 ImageNet 像素空间 JiT-B/16、相同速度损失下，直接预测速度的训练损失比预测干净数据高约 25%。这是损失差，不能换算为加速比例。此处为线性流速度，与 VP 扩散的 v 定义不同。 |

**待验证问题**　比较 ε、x₀、VP v 和 EDM。先比较各自常用训练方式，再匹配 x₀ 空间中的有效损失权重，所有输出都转换为同一种去噪估计。对 VP 使用 v = αε − σx₀ 且 α² + σ² = 1。EDM 同时改变参数化和预条件，另做跳连对照，避免把差异全部归于预测目标。

## 3. 统一评测与执行顺序

沿用[本地实验协议第 3–7 行](SIYI_PROTOCOL.md#L3-L7)的配对种子和固定验证批次。此前的[方向收敛复核](../results/siyi_convergence/README.md)展示了初值与固定跳连参照可能给出相反排序。本节改用整体误差，原始结果保留作先导实验。

1. **先固定评测。** 以 [siyi_sweep.py](../scripts/siyi_sweep.py) 为入口，先做五个配对种子的 1000 步试验，每 10 步验证一次。训练与验证使用独立样本，保留测试集。固定验证噪声分箱、分箱权重、数据和扰动。
2. **比较四组主效应。** 先做方差与谱，再做高阶统计与维度，随后依次比较调度、采样与顺序、预测参数化。各次只改变目标因素。新增实验使用独立结果目录。
3. **检验交互。** 优先做方差 × 调度、课程 × 预测目标。再做谱 × 预测目标、内在维度 × 预测目标。先看曲线是否交叉，再决定能否给出统一排名。
4. **报告结果。** 参考 [siyi_metrics.py](../src/analysis/siyi_metrics.py) 与 [siyi_report.py](../scripts/siyi_report.py)，输出逐种子表、曲线和对照结论。标记支持、条件性支持、未支持或预算内无法判断。

### 主指标与验收标准

- [ ] 在有解析后验的分布上，令 D* 为条件均值，计算整体每维超额风险 E(k) = mean ‖Dθₖ(y, σ) − D*(y, σ)‖² / D。跨尺度同时报告除以每维数据方差的结果。没有可靠后验时单列真实目标验证 MSE，注明不可约误差。
- [ ] 展示每个条件的训练损失和统一验证误差曲线，含逐种子轨迹、中位数、种子范围。标出课程切换点和阈值。主图横轴为更新步数，另报样本数与耗时。
- [ ] 每组比较事先固定共同阈值，连续三个检查点达标计首次到达时间。报告达标种子数、达标后反弹、全程平均误差和末五点均值。未达标保留为未达标，禁止用预算上限替代。
- [ ] 比较相对下降时同时检查多档阈值与固定参照。单位方差各向同性高斯下，EDM 跳连可能已经等于最优去噪器。参照误差近零时停用比值，使用绝对或按数据方差归一化的误差。
- [ ] 分别保存实际噪声直方图、采样概率、损失权重、输出转换和数据统计。复查矩匹配、课程累计频数与预测转换的数值一致性。
- [ ] 每个结论注明适用的数据、模型、指标和预算。仅有 FID、样本复杂度或模态恢复证据时，不宣称整体训练步数加速。

## 第一部分更新

[训练与分布恢复的双重评测](SIYI_RECOVERY_PLAN.md)沿用原生 loss 准入，生成恢复只作研究结果。
