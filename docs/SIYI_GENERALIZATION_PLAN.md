# Part V · Generalization and Memorization

> [后续 Direct x₀ 联合实验](SIYI_JOINT_RESULTS.md) · 24 条新轨迹，含三档宽度、同模型表示与记忆、采样校正及同协方差对照。[更新文献与边界](SIYI_JOINT_LIT.md)以 Li v4 附录 C 和 Bonnaire v2 为准。

> [第四、五部分实测与验收](SIYI_45_RESULTS.md) · 全项目默认 direct x₀ 无权 MSE。EDM、ε、v 单列为对照，旧 EDM 实验不并入默认基线。

**DATA 8014 · Siyi | 研究计划与文献综述 | 已完成主实验，未验收对照仅作探索**

> What governs the training dynamics of diffusion models?
>
> Part V · How do training data and denoising objectives change when diffusion models generalize, overfit and reproduce training samples?

**研究主线**。每次改变一项数据或训练条件，比较模型在何时达到未见数据上的去噪精度、何时开始过拟合、何时持续复制训练样本。生成仅用来复核训练行为，固定采样器及其预算。沿用[整体收敛](SIYI_CONVERGENCE_PLAN.md)、[特征学习](SIYI_FEATURE_LEARNING_PLAN.md)、[跨噪声迁移](SIYI_CROSS_NOISE_PLAN.md)与[内部表征](SIYI_REPRESENTATION_PLAN.md)的配对比较思路。

## 1. 三个问题与影响因素

| 优先级 | 研究问题 | 主动改变的因素 | 要解释的变化 |
|---|---|---|---|
| 核心 RQ1 | How do dataset size and model capacity affect the transition from generalization to memorization? | 独立训练样本数 N、M3 宽度 W | 泛化、过拟合和复制的出现时间，有效泛化窗口 |
| 核心 RQ2 | How do data geometry and training noise allocation affect overfitting and memorization? | 同协方差的高斯与非高斯数据、低中高噪声的训练占比。谱形状与维度只作扩展 | 哪些噪声区域先出现泛化差距，哪些训练干预改变复制时间，两者间隔多长 |
| 探索 RQ3 | How does prediction parameterization affect memorization dynamics? | 匹配有效权重的 x₀ 与 ε，另列 EDM，VP v 可选 | 相同步数及相近验证风险下，过拟合与复制是否仍有差异 |

训练步 k 和评测噪声 σ 是观察坐标。改变训练分布 q(σ) 才能检验噪声分配的作用。样本暴露量 kB/N 用于解释数据规模结果。重复样本、文本条件和新采样算法不列入核心实验。

## 2. 文献结论与可借鉴的实验

| 原论文 | 已有证据与限制 | 本项目做法 |
|---|---|---|
| [Bonnaire et al., Why Diffusion Models Don’t Memorize, NeurIPS 2025, Fig. 2–3](https://arxiv.org/html/2505.17638v1) | CelebA U-Net 实验中，固定宽度时生成质量较早改善，复制出现时间近似随 N 线性增加。有限宽度范围内观察到 τgen ∝ 1/W、τmem ∝ N/W，去噪过拟合往往先于复制。 | RQ1 先画固定 W 和固定 N 的切片，比较步数与暴露量。论文用生成质量判断 τgen，本仓库主指标为去噪风险，不能直接对照绝对时间。 |
| [Bigger Isn’t Always Memorizing](https://arxiv.org/abs/2505.16959) | 多种设置下，过参数化模型在记忆前能先获得泛化能力。过早停止也可能错过复杂结构的学习。 | 在同一轨迹上标记性能达标与复制出现的时间，核查延迟复制是否伴随学习停滞。 |
| [Generalization Dynamics of Linear Diffusion Models](https://arxiv.org/abs/2505.24769) · [Kadkhodaie et al., ICLR 2024](https://arxiv.org/abs/2310.02557) | 线性 Gaussian 模型中 N/d 与特征谱影响泛化差距。另一项图像研究发现样本足够多时，不相交训练集可学到相近的去噪函数。都未证明某种谱一定推迟非线性模型复制。 | RQ2 固定维度和数据谱，优先改变高阶统计。若扩展维度，报告 N/d。 |
| [Dodson et al., Two Calm Ends and the Wild Middle, §5、Fig. 4，预印本](https://arxiv.org/html/2602.17846v1#S5) | 在小型图像子集上减少特定中间噪声训练显著降低复制，区间依赖数据，部分设置生成质量下降。 | RQ2 借鉴分段干预，先降低中段占比并保留全范围覆盖。使用本项目的噪声尺度，另测分布质量。 |
| [Diffusion Models Memorize in Training — and Generalize in Inference，预印本](https://arxiv.org/abs/2603.13419) | 在部分实验中，中噪声的去噪泛化差距明显，推理轨迹与加噪训练样本上的行为有区别。 | 将分箱去噪差距、总体风险与生成复制分别测量，不由一个指标推断另一个。 |
| [EDM, NeurIPS 2022, §5](https://arxiv.org/abs/2206.00364) · [Progressive Distillation, ICLR 2022, §5.1](https://arxiv.org/pdf/2202.00512) | 预条件、直接输出形式与有效损失权重相互关联。上述论文没有建立记忆时间排名。 | RQ3 借鉴输出与权重分开的对照。参数化改变记忆时间是待检验假设。 |

## 3. 先复用现有实验

### 3.1 确认实验的核对结果

筛选 [outcomes.csv](../results/confirmation/val_target/outcomes.csv) 和 [samples.csv](../results/confirmation/val_target/samples.csv) 中 module = exp4 的记录，按 run、seed 一一匹配。12 种配置各 5 个种子，共 60 条，离线评测均完成。samples 每条仅有第 30,000 步终点。下表按种子汇总，时间单位为更新步。时间列只在 5/5 达标时给中位数，其他情况只报达标数。末列为终点原始近邻命中率中位数，不能代替持续复制事件。

| 数据 | N | W | 泛化达标 | 损失过拟合候选 | 持续复制 | 终点命中率 |
|---|---:|---:|---:|---:|---:|---:|
| Gauss-Spec | 256 | 256 | 0/5 | 5/5 · 1,000 | 5/5 · 4,000 | 19.68% |
| Gauss-Spec | 512 | 256 | 5/5 · 1,000 | 5/5 · 3,000 | 5/5 · 12,000 | 7.96% |
| NonGauss-4thPair | 128 | 64 | 0/5 | 5/5 · 3,000 | 0/5 | 1.64% |
| NonGauss-4thPair | 256 | 64 | 0/5 | 3/5 | 0/5 | 0.86% |
| NonGauss-4thPair | 256 | 128 | 0/5 | 5/5 · 3,000 | 5/5 · 15,000 | 5.24% |
| NonGauss-4thPair | 256 | 512 | 0/5 | 5/5 · 1,000 | 5/5 · 3,000 | 47.88% |
| NonGauss-4thPair | 512 | 64 | 5/5 · 6,000 | 1/5 | 0/5 | 0.64% |
| NonGauss-4thPair | 512 | 128 | 1/5 | 5/5 · 7,500 | 0/5 | 2.30% |
| NonGauss-4thPair | 512 | 256 | 0/5 | 5/5 · 3,000 | 5/5 · 12,000 | 7.10% |
| NonGauss-4thPair | 1,000 | 256 | 5/5 · 2,000 | 5/5 · 10,000 | 0/5 | 2.86% |
| NonGauss-4thPair | 1,000 | 512 | 2/5 | 5/5 · 3,500 | 5/5 · 18,000 | 5.88% |
| NonGauss-4thPair | 5,000 | 512 | 5/5 · 1,000 | 1/5 | 0/5 | 0.66% |

- 23/60 达泛化阈值，50/60 出现损失过拟合候选，额外要求一阶探针佐证后仅 9/60。30/60 出现持续复制。这 30 条中候选信号均先出现，中位提前 8,750 步。另有 20 条出现候选信号但预算内未检出持续复制。该先后关系仅适用于这批记录。
- 泛化与复制都达标 7 条，仅泛化 16 条，仅复制 23 条，两者都未达标 14 条。只在两个时间都可测且顺序成立时计算完整泛化窗口。单侧未达标报告下界或不可判定，避免只用 7 条概括全部设置。
- 同为 NonGauss、N = 1,000，W = 256 的终点原始命中率中位数 2.86%，未触发持续复制。W = 512 为 5.88%，5/5 触发。前者接近 3% 门槛，必须保留连续值和实际对照误报率。

### 3.2 哪些曲线能直接画

- [扩展表 r2_memorization_geometry.csv](../results/ext_solutions/r2_memorization_geometry.csv) 有 8 个配置 × 5 个种子 × 12 个检查点 × 3 档噪声，共 1,440 行。可复用 40 条轨迹的总体训练和验证损失、R_val，以及 0、2k、5k、16k、25k、30k 的复制率快照。空白是未测量，不能补零。
- [生成代码](../src/extensions/ext_solutions.py#L684-L718)显示，每个检查点的 train_loss、val_loss、R_val 和 snap_copy_rate 在三档重复。按配置、种子、步数去重后画总体曲线。分档的是表征编码率、有效秩等指标，delta_R_tv 不是分箱去噪差距。扩展种子与确认种子分开，不能拼接成同一条时间线。
- [先导相图](../results/confirmation/pilot/pilot_phase_remote.csv)用于补充未覆盖的 N、W 组合。[已有干预](../results/confirmation/pilot/exp4_intervention_slice.csv)仅含 NonGauss、N = 1,000、W = 256、seed 0 的 Min-SNR、偏低噪声和配权对照。与同种子基准比较时，候选信号分别为 5,500、2,500、10,000 步，基准为 29,000 步。四组均未报持续复制，仅用于选取干预，不能据此确定记忆排序。

## 4. 实验顺序与判据

### RQ1 · 样本量与容量

1. 保持数据分布一致。固定 W = 256 比较 Gaussian 的 N = 256、512 及非高斯的 N = 512、1,000。固定 N = 256 比较非高斯的 W = 64、128、512。另用 N = 1,000 比较 W = 256、512。按已有网格展示，不插补缺失格。
2. 仿照 Bonnaire 等人的曲线重标度，同时报告 k、kB/N 和 kW/N。固定批量 B = 64。观察曲线是否更接近，分别给出达标比例和时间。若有效点太少，只报告趋势，不用两点宣称幂律。没有复制且去噪也未达标的条件单列为可能欠拟合。
3. 使用相同观察截止点，报告 τgen、τcand、τmem 的累计发生比例。预算内未发生事件按右删失保留。用 τmem − τcand 估计已发生两事件的时间差，明确条件样本数。τover 仅作敏感性复核。

### RQ2 · 数据结构与噪声分配

1. **现成的数据对照**。N = 512、W = 256 时，两种分布的 τcand、τmem 中位数均为 3,000 和 12,000 步，但泛化达标分别为 5/5 和 0/5。复核[数据构造](../src/data/synthetic.py#L165-L276)的谱、基底与标准化，并对比绝对验证风险、相对初值阈值和终点 MMD。单个匹配点不能推断高阶统计普遍无影响。
2. **定位噪声区域**。先寻找逐箱历史或完整权重。若缺失，随下一批长训练每 500 步保存十个固定 log σ 箱的 G(k,σ) = Lval − Ltrain。相同的干净数据预测口径，训练集内和独立验证集使用相同噪声分布、独立新扰动。观察各箱差距与复制快照的先后关系。
3. **最小新增干预**。选两种分布已有稳定复制的 N = 512、W = 256。先在 Gauss-Spec 做基准与中段降权采样，选择第 4–7 箱，按从低到高 1–10 编号。基准每箱 10%，干预每个中段箱 5%，其余六箱平分剩余 80%。保持箱内对数均匀和同一损失函数。该对照改变有效训练预算，不单独识别梯度方差。预先固定区间，不据结果挑箱。
4. **按需扩展**。若观察到差异，先用匹配期望目标的 p/q 校正复核，再考虑低段或高段占比、NonGauss 复核。报告相同步数及相近验证风险下的复制率与多尺度 MMD。若只在质量恶化时减少复制，不能解读为改善泛化。

### RQ3 · 预测参数化，探索项

优先复用完整长轨迹。固定数据、采样和架构，在统一 x₀ 评测空间比较 ε 与 x₀，匹配有效损失权重。EDM 另列以区分跳连和预条件的影响。相同更新预算与相近去噪风险各比一次，若风险区间不重叠则明确不可比。早期 1,000 步的[收敛实验](SIYI_PROTOCOL.md)只能作为优化参照，不能支持长期记忆结论。

## 5. 统一指标与验收

- [事件定义](../src/analysis/prospective_eval.py#L157-L180)沿用合成数据每 500 步的记录。τgen 为 R* ≤ 0.15 R*(0) 连续三点的首点。τcand 为验证损失上升且训练损失下降连续三次的首点。τover 另要求候选窗口内有正的一阶内积佐证。不同参数化同时报告绝对风险，防止初始化造成混淆。
- [复制检测](../src/probes/exp4_memorization.py#L51-L126)用独立验证数据校准最近邻与次近邻距离比，名义误报率 1%。沿用校准通过、原始命中率至少 3%、单侧 Fisher 检验 p < 0.001、距离与命中身份覆盖守卫及持续判定。报告原始比例、实测误报率和身份覆盖。事件时间用已有 τmem，稀疏快照不能重建首次持续阳性。
- **预算**。先用现成数据交付 RQ1 和 RQ2 的数据对照。若没有可比的基准全轨迹，RQ2 新增 2 条件 × 3 配对种子 × 30,000 步，合计 6 条。采用[原 Exp 4 协议](EXPERIMENTAL_SPEC.zh-CN.md#L79-L90)，固定 M3、Adam 0.001、Heun-30 和配对生成随机数。若已有完整可匹配基准，仅补干预组。RQ3 不占用核心预算。
- [ ] 图 A 展示 N、W 切片的事件时间与达标数，标明删失。图 B 展示扩展轨迹的总体风险和复制率快照。
- [ ] 图 C 对比候选过拟合与复制时刻，附未触发计数和延迟分布。图 D 仅在真实逐箱数据可用后绘制训练步 × 噪声热图。
- [ ] 每问报告干预、对照、种子数、效应方向与不确定性。区分先导、确认、扩展与新增实验。独立单位是训练种子。未观测到复制不等于不会记忆。
