# 第四、第五部分文献复核

> [后续 Direct x₀ 联合实验](SIYI_JOINT_RESULTS.md) · 24 条新轨迹，含三档宽度、同模型表示与记忆、采样校正及同协方差对照。[更新文献与边界](SIYI_JOINT_LIT.md)以 Li v4 附录 C 和 Bonnaire v2 为准。

2026-12-23 查阅作者论文和正式会议页面。以下是外部证据及本地实验的解释边界，实际数值应以独立实验报告为准。

| 文献与核对版本 | 论文实际支持的命题 | 本地对照边界 |
|---|---|---|
| [Xiang 等，DDAE，ICCV 2023，v2](https://arxiv.org/abs/2303.09769v2) | 无条件生成预训练可产生线性可分的中间层表征，CIFAR-10 与 Tiny-ImageNet 上有线性探针结果。 | GMM 上探针改善可支持学习了可线性读出的信息。输出前末层、固定分类器及合成数据无法直接复现其最优图像层结果。 |
| [Li 等，Understanding Representation Dynamics，v3，§4.1–4.2](https://arxiv.org/html/2502.05743v3#S4.SS2) | CIFAR 有限数据训练中，中噪声线性探针峰随训练先改善后衰退；单峰向单调下降的转变伴随样本复制。理论以低秩高斯混合解释去噪强度和类别置信度的权衡。 | 低噪声已饱和分类的GMM缺少中段峰，是设定差异的边界。单峰缺失不能单独诊断记忆。论文也明确将更一般的几何与记忆联系列为开放方向。 |
| [Kornblith 等，CKA，ICML 2019](https://proceedings.mlr.press/v97/kornblith19a.html) | CKA比较相同样本的表示几何，能识别不同初始化网络之间的表示对应。 | CKA接近终点反映表示稳定性；与初值下降不等于语义信息增加。分类读出和几何相似度分别报告。 |
| [REPA，ICLR 2025，v4](https://arxiv.org/abs/2410.06940v4) · [HASTE，v1](https://arxiv.org/abs/2505.16792v1) | 外部视觉教师对齐可加速DiT/SiT训练。HASTE报告持续对齐后期可能限制生成能力，阶段终止可改善。 | 本项目没有教师或对齐干预，不能从表征和loss同期变化断言表征改进造成优化加速。HASTE本轮所核arXiv页只列预印本，无需据此声称会议状态。 |
| [Han 等，On the Feature Learning，v2](https://arxiv.org/abs/2412.01021v2) | 去噪目标相对分类目标可以学习更全面的信号和数据内干扰。 | 数据内干扰与扩散新注入ε不同。本地x₀和ε解码是相关探索，不能当作该信号干扰定理的直接复现。 |
| [Liang 等，Residual-Stream Burden，v2，2026-10-06](https://arxiv.org/abs/2609.33895v2) | 大patch像素DiT中，噪声目标要求残差流保留输入变化，数据目标谱集中程度和残差带宽影响训练。 | 论文明确处于under review。M3不同预测目标的线性读出可比较机制趋势，但架构、patch化和目标信息瓶颈不同。 |
| [Bonnaire 等，Why Diffusion Models Don’t Memorize，v1，§2](https://arxiv.org/html/2505.17638v1#S2) | CelebA灰度32²、U-Net、SGD动量中，生成改善早于复制；过拟合先于复制。有限宽度16/32/64内，观察τgen随1/W、τmem随N/W变化。全批复核仍见N效应。 | N和宽度的定性比较合理。未出现复制时只能报告预算内无证据，无法估计τmem或拟合其指数。原训练通常百万步级，不能用M3 Adam短窗口的阴性结果反驳其条件性规律。 |
| [Favero 等，Bigger Isn’t Always Memorizing，v3，2026-11-18](https://arxiv.org/abs/2505.16959v3) | 图像和语言扩散中，过参数化网络在记忆之前可先学习可泛化结构。复杂语法规律逐层获得，过早停止存在泛化代价。 | 数据量增大推迟复制与论文相容，仍需真正观察到首次复制。不能由训练loss平台推出所有复杂统计已恢复。当前arXiv标注TMLR/NeurIPS 2026 Journal Track。 |
| [Merger 与 Goldt，Generalization Dynamics of Linear Diffusion Models，v3，2026-12-16](https://arxiv.org/abs/2505.24769v3) | N<d时缺失数据方向造成大泛化差距；谱结构、正则和早停可改善。N远大于d时线性模型生成KL按d/N接近最优。 | 本项目多数N/d远大于1。该线性Gaussian结论无法直接推出非线性M3的记忆时间排名。最新v3已标NeurIPS 2026，历史v1引用应标版本。 |
| [Kadkhodaie 等，ICLR 2024，v3](https://arxiv.org/abs/2310.02557v3) | 足量图像数据下，分别由不相交训练集学习的去噪函数很接近，生成样本与训练集不同；归纳偏置体现为几何适应谐波结构。 | 本地增加N后留出误差改善与数据效应相容。若没有两个独立训练集的去噪函数对照，尚未验证其强泛化定义。 |
| [Dodson 等，Two Calm Ends and the Wild Middle，v1，§3及§5](https://arxiv.org/html/2602.17846v1#S3) | 区分完整采样复制与单噪声去噪复制。小数据EDM在中噪出现明显样本吸附，替换中段去噪器可翻转复制行为，gap训练缓解部分实验的复制。 | train-test loss gap不直接衡量复制。论文用最近/次近训练距离<1/3；其σ范围依赖数据，不能直接搬用到64维谱数据。低噪或高噪偏采样实验不等于复现中段gap干预。 |
| [Kaiser 与 Kollmann，Beyond Sample Copying，v3，2026-10-08](https://arxiv.org/abs/2603.13419v3) | 中噪去噪过拟合与推理轨迹的训练集亲和性表现不同。随训练与模型尺寸增加，推理预测相对更接近训练数据，但对验证数据的绝对相似度未必减少。 | 原plan使用旧标题 Diffusion Models Memorize in Training—and Generalize in Inference。最新标题强调structural memorization。最近邻复制为零不能排除其他形式的训练集依赖。 |

当前评测应同时报告未见数据去噪误差、训练验证差距、生成分布恢复和近邻复制。一个指标的改善可以与另一个指标的恶化同时出现。最近邻比率应对独立真实总体样本计算相同基线，并显示阈值敏感性。检测不到复制时，可给出有限样本置信上限，不能将观测零率等同于总体零率。
