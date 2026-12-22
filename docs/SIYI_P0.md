# P0 remaining evidence analysis

本阶段完成 A2、A3、SW、SM、CIFAR 的离线复用分析。运行入口为 `PYTHONPATH=. .venv/bin/python scripts/siyi_p0.py`。表格保留配对种子差，图中曲线为种子中位数，浅色为个体轨迹。没有新增训练，也没有用测试结果选择新超参数。

![实际曲线](../results/siyi_execution/P0/curves.png)

**A2 和 A3**　A2 展示不同优化器完整可用窗口，预算不同的轨迹有不同终点，不能据最终值排统一名次。全批梯度与小批 Adam 的一次更新计算量不同。A3 在同一模型内比较 32、64、128 维，Gaussian M3 风险随维度增大，NonGaussian M1 的误差下限近乎不变。维度同时改变谱和参数量，属于条件性结果。[Wang 与 Pehlevan §6](https://arxiv.org/html/2503.03206v3#S6) 以生成模态方差研究谱偏置，本图的去噪风险不直接验证其逆方差时间规律。[逐条件维度表](../results/siyi_execution/P0/dimension.csv)

**SW**　与 EDM 同种子配对，原始 Min-SNR 在两种数据上均 0/5 获得更低测试风险。Annealed 在 Gaussian 为 4/5、NonGaussian 为 5/5 更低，配对差中位数分别为 −0.000109 和 −0.000466。Floored 两种数据均为 4/5 更低。分箱曲线说明不同权重对中低噪声和高噪声存在权衡，单个首次阈值不代表全程优势。[配对结果](../results/siyi_execution/P0/sw_paired.csv)

**SM**　40 条配对轨迹中，在损失候选时停止，35/40 的测试风险与复制率均低于 30k 终点，29/40 的 MMD 更低。按整个 30k 窗口的验证最小值回选，40/40 测试风险更低，但消耗完整 30k 训练量。因果版本保存到触发时的最佳验证检查点，35/40 节省计算。本分析仅复核已有策略。[Bonnaire 等](https://arxiv.org/html/2505.17638v1) 的早期生成泛化和晚期复制现象与此相容，不能把测试去噪风险当作其 FID 泛化时间。[配对结果](../results/siyi_execution/P0/sm_paired.csv)

**CIFAR**　实际验证曲线显示 U-Net 后期风险反弹，DiT 相对平缓。5000 样本的三个配对种子中，DiT Min-SNR 均有更高去噪风险，但均有更低 KID 和更高覆盖率，配对中位差分别为 +0.013879、−0.010057、+0.0636。U-Net Min-SNR 三个种子均有更高风险、更高 KID、更低覆盖率，中位差为 +0.039952、+0.014652、−0.1228。Annealed DiT 也有风险升高与 KID 改善并存。[Min-SNR 原论文](https://arxiv.org/html/2303.09556v2) 的生成质量收益在本地 DiT 得到方向性支持，在本地 U-Net 未获支持。必须分别讨论架构和评测对象，不能把合成数据风险结论推广成生成质量结论。[配对表](../results/siyi_execution/P0/cifar_weight_paired.csv)

51 行 CIFAR 终点评测全部通过已有像素和 Inception 校准检查。这 51 行包含同一训练的多个检查点策略，不能当作 51 个独立重复。只有移除两层 skip 的 U-Net 出现 2 行像素复制阳性，Inception 检测均无阳性。应同时保留连续复制率、检测空间和校准指标，未检出不表示不存在记忆。[原始汇总](../results/siyi_execution/P0/cifar_endpoints.csv)与[校准表](../results/siyi_execution/P0/cifar_calibration.csv)

P0 的关键修正是区分去噪风险、生成质量和复制检测。旧数据已经给出模型依赖的反例，后续 P1–P3 不应追求单一加速排序。A2/A3 的图形是已有实验窗口的描述，仍缺匹配计算量和单独控制内在维度的因果证据。
