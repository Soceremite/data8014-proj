# Part II · 频率、方差与架构的分离实验

[计划](SIYI_FEATURE_LEARNING_PLAN.md) · [原始论文复核](SIYI_FOURIER_LITERATURE.md) · [RQ1 旋转和初始化](SIYI_AXIS.md) · [RQ3 非高斯性](SIYI_NL2.md) · [训练验收表](../results/siyi_fourier/audit.csv) · [逐种子达标时间](../results/siyi_fourier/paired.csv) · [汇总](../results/siyi_fourier/summary.csv)

## 结论

功率从低频移到高频时，MLP 和局部 CNN 的先后顺序随之翻转。在同功率组里，三种子实验未见可重复的低频领先。频带是否连续对 CNN 影响很大。连续谱上的 CNN 快速缩小强弱差距，混合谱上则停在有偏平台。结论限于平稳高斯周期信号、给定模型和噪声范围。

## 设置与验收

长度 64，单位正交实 Fourier 基。低频 k=1–14，高频 k=18–31，每个 k 各有一对独立等方差正余弦系数，相位随机。DC、15–17 和 Nyquist 方差固定为 1，分别记录，不参与主比较。正序两带功率为 1.8 和 0.2，反序互换，平谱均为 1。混合谱在每个频带内随机选七对高功率、七对低功率，每个种子独立排列。总迹 64。正序为阶梯谱，不模拟天然图像的完整幂律。验证正交性、Parseval、复系数功率及圆周卷积等价性，见 tests/test_siyi_fourier.py。

N=5000、B=64、Adam .001、直接预测 x₀。种子611–613，同种子共享潜变量、批次、扰动和同架构初始化。M3 四层残差宽256，381248 参数。CNN 为周期卷积核长9、16通道、噪声调制、SiLU、1×1读出，1297 参数，无下采样。两者输入按 √(1+σ²) 缩放。Scrambled 在输入端固定随机重排位置，输出逆置换，CNN 参数量和初始参数不变。报告训练更新数，不据此比较 FLOPs 或宣称单独识别了架构的因果效应。

72 条独立条件与种子组合全部从零开始。沿用[原生 loss 规则](SIYI_LOSS_PLAN.md)，训练每100步分块，验证每500步固定1024×10节点，用各自训练分布和目标，末三窗漂移和拟合趋势严格小于1%。71条在10k通过。CNN 反序611 在10k为1.031%，同次连续运行到20k为0.266%，另从空 Adam 和相同随机初始化独立重跑20k，逐步 loss、方向风险和0/10k/20k权重完全吻合。复跑不计新种子。0.5%、1%、3%分别通过40、72、72条。共同比较截至10k。原生 loss 稳定不保证后验最优或生成功率恢复。

[Exp 训练和验证曲线](../results/siyi_fourier/loss_exp.png) · [Cosine](../results/siyi_fourier/loss_cosine.png) · [Linear](../results/siyi_fourier/loss_linear.png) · [频域加权](../results/siyi_fourier/loss_weighted.png)

## 频率和功率

![方向误差](../results/siyi_fourier/error.png)

每一对正余弦系数与解析后验的平方差平均再除以该对真实方差，等价于复 Fourier 系数平方误差除以真实功率。统一十个 log σ 中心和1024验证样本。σ 从 .01 至 80。每个种子按0–10k的29个节点，取持续低于或等于0.10且剩余至少三个记录的首节点。先取逐种子时间，再取中位数。时间是网格观测，未达标留空。阴影为三个种子的范围。

| 信号 | MLP 低频/高频 | CNN 低频/高频 |
|---|---:|---:|
| 低频强 | 100 / 2000 | 100 / 200 |
| 高频强 | 2000 / 100 | 200 / 75 |
| 平谱 | 150 / 150 | 100 / 100 |
| 混合 | 650 / 650 | 200 / 200 |

正反序各模型各三种子均强功率先达标。阈值改成0.05、0.20时两模型仍翻转。平谱 CNN 有一个种子高频早一档。没有独立低频优势的证据，不能证明频率效应严格为零。相对误差考察相同相对精度，原始绝对误差保存在 [error.csv](../results/siyi_fourier/error.csv)。

![同功率控制和训练干预](../results/siyi_fourier/controls.png)

混合谱中，MLP 两带强模态均100步，两带弱模态均1750步。CNN 两带强模态均100步，弱模态均0/3通过。CNN 200步的频带平均达标掩盖了弱模态未达标。10k弱低频/弱高频误差 MLP .0285/.0295，CNN .1299/.1390。随机分配与种子一起变动，只有三种排列，无法精确估计很小的独立频率偏好。

## 结构限制

![邻域打乱](../results/siyi_fourier/locality.png)

正序弱高频10k误差 CNN .00792，打乱空间邻域后 .13566。反序弱低频 .00755→.13391。平谱两种网络均约 .0001。依靠局部相邻点相关性可解释相当一部分连续谱上的优势。

对高斯数据，九点邻域 J 能达到的最优中心像素 MSE 为 Σ₀₀ − Σ₀ⱼ(Σⱼⱼ+σ²I)⁻¹Σⱼ₀。减去全局后验 MSE，再在十个噪声箱取平均，给出任意九点局部估计器的总体超额风险下限。[实际与理论数值](../results/siyi_fourier/oracle.csv)使用每维未归一化风险。正序下限 .001366，CNN .001590。混合谱下限中位 .017496，CNN .017825。两者很接近，单纯延长训练不能突破固定感受野的总体下限。平谱理论值为零，浮点误差约1e−8。

## 生成和算法干预

![生成功率](../results/siyi_fourier/power.png)

每种子每节点1024个相同起始噪声，Heun-30。按频率把正余弦两维的样本方差平均，计算相对于真值的绝对对数比后跨频率平均。[原始表](../results/siyi_fourier/power.csv)。解析后验采样误差中位约 .034–.042。400步正序 MLP 低/高频 .128/1.280，反序1.321/.124，支持早期翻转。10k混合谱 MLP .159/.101，CNN 1.080/1.090。正序 CNN 弱频带在0.20标准持续达标0/3，MLP为2/3。去噪达标和功率恢复排序可能不一致。功率不验证相位，也不验证全部联合分布。

反序谱 MLP 在 Exp 下强高频100步、弱低频2000步。使用 min(5,1/λ) 并归一到均值1后，分别250、500步。CNN 从75、200步变成100、150步。弱带变快伴随强带变慢。反序 MLP 10k弱带误差 Exp .0285、Cosine .1778、Linear .3633，CNN .00755、.00896、.03304。这里沿用 Part I 的 VE σ 变换，u 均匀，指数 .01×8000ᵘ，余弦 .01+79.99(1−cos πu)/2，线性 .01+79.99u。实际噪声密度同时变化，不能独立归因于调度名称。未复刻 VP β 调度。

## 论文对照

[FaPS](https://proceedings.mlr.press/v306/wang26bq.html) 图像训练低频领先与正序相容，反序在合成数据上给出边界。[Wang & Pehlevan §6](https://arxiv.org/html/2503.03206v3#S6) 的方差依赖与局部卷积耦合符合主要趋势。这里只设两个功率档，不能拟合普适逆方差指数，也没有复现宽 U-Net 通道扫描。[Degeorge 等 §3.2](https://arxiv.org/html/2609.02748v1#S3.SS2) 的频域加权实验提供设计参照，训练问题为 Flow Matching。精确的时间差和局部下限来自本地实验。

## 复现

仓库根目录使用 .venv/bin/python 和 PYTHONPATH=.，OMP_NUM_THREADS=1，VECLIB_MAXIMUM_THREADS=1。训练要求空输出位置，已有结果不会被恢复训练。命令依次执行 scripts/siyi_fourier.py 7、scripts/siyi_fourier.py 4 weighted cosine linear、scripts/siyi_fourier.py 2 scrambled、scripts/siyi_fourier_recheck.py。离线评测执行 scripts/siyi_fourier_eval.py 4、scripts/siyi_fourier_oracle.py、scripts/siyi_fourier_report.py。训练和评测权重只保留在本机。
