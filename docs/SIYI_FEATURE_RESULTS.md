# Part II · Feature learning and spectral bias

> **最新补充**　[频率、功率与架构](SIYI_FOURIER_RESULTS.md) · [坐标与初始化](SIYI_AXIS.md) · [非高斯强度、位置与匹配 SNR](SIYI_NL2.md) · [逐条验收](../results/siyi_features/certified.csv)。本轮新增 108 个条件与种子组合，1% 下 108/108，0.5% 下 53/108，3% 下 108/108。含从零复跑和重复核验共 1,630,000 次更新。scripts/siyi_part2_audit.py 可复算。下文早期计划和结果按历史保留。

[研究问题](SIYI_FEATURE_LEARNING_PLAN.md) · [训练验收](SIYI_LOSS_PLAN.md) · [逐种子达标时间](../results/siyi_features/times.csv) · [逐箱结果](../results/siyi_features/directions.csv)

使用通过原生 loss 评审的训练，主比较用配对种子 401–403。M3 为四层残差 MLP，宽 256，D=64，N=5000，Batch 64，Adam 0.001。统一比较前 10000 步，未恢复训练。旧验证网格用于时间，新推理采用每个种子固定的 1024 个留出样本，在十个对数噪声中心复用扰动。两组评测独立汇总，不拼接。所有图为中位数和种子范围。阈值为事后描述。模型达到 loss 平台仍可能有方向误差。

## RQ1　方差和算法如何影响学习顺序

![相对误差](../results/siyi_features/spectrum.png)

先把各方向相对解析后验的均方差除以真实方差，再对前四或末三十二维和十箱取平均。持续达标指从该点至一万步的所有记录均达标，至少三个记录。时间先按种子计算。等谱按任意索引分组。直接 x₀ 下，谱指数 0、0.75、1.5、2 的 0.10 达标中位数依次是 140/140、50/320、50/3300、80/尾部无确认。标准谱改阈值 0.20 得 20/1300，0.05 得 140/仅一条尾部在 9600 确认。EDM 标准谱头部起点就达标，尾部 1100。陡谱 EDM 尾部一万步内仍无确认。

![生成方差](../results/siyi_features/generation.png)

生成用 Heun-30，旧档各方向绝对对数方差比取组均值。标准谱 0.30 持续达标直接预测头部 3/3、尾部 1/3，EDM 头部 3/3、尾部 0/3。末点使用 10000 样本，其余早期节点 2048，末点波动较小。温和谱有交叉，陡谱初值近目标随后远离。[几何中点](../results/siyi_recovery/mode_summary.csv)遵循 [Wang & Pehlevan](https://arxiv.org/html/2503.03206v3#S6) 的思路，用已知真值计算上穿。标准谱排除 10/192，斜率 −1.034、−.910、−.987，双对数 R² 为 .752、.500、.499。温和谱中位斜率 −.647。陡谱排除或未穿越共 110/192。支持条件性的高方差优先，无法建立普遍指数。

![训练因素](../results/siyi_features/factors.png)

补评 17 组 × 3 种子 × 10 节点 × 10 箱。末点头/尾为 Exp .0045/.0489、Cosine .0128/.2669、Linear .0238/.3755、LogNormal .0095/.0524。VE 的实际低噪声占比不同。低噪 80% 得 .0066/.0358，高噪 80% 得 .0058/.1094，重要性修正后尾部 .0665/.0571。EDM 和 v 在千步尾部 .0869/.0879，直接 x₀ 为 .2181。v 输出改用 x₀ loss 为 .1389。ε 换回 x₀ 后乘噪声尺度，末点尾部 28.04。方向差异是本项目实测，[EDM](https://arxiv.org/pdf/2206.00364) 的预条件分析不能直接推导这些排序。

![顺序](../results/siyi_features/noise.png)

前后 400 步互换偏好，共享相同样本集合。直接预测高噪先/低噪先，尾部在 400、800、10000 步为 .3884/.2728、.2405/.2974、.0476/.0484。EDM 在 800 步仍然低噪先占优。顺序影响早期，末期差异小。规模与宽度另见[原始报告](SIYI_SCALE_RESULTS.md)。

## RQ2　频率与方差

[FaPS](https://proceedings.mlr.press/v306/wang26bq.html) 观察图像低频优先。前期缺少的频率与方差分离对照现已完成，见[完整结果](SIYI_FOURIER_RESULTS.md)。历史初始化和架构短跑见[早期诊断](../results/siyi_convergence/README.md)，未按当前标准验收，不作为正式结论。

## RQ3　非高斯信息

![非线性收益](../results/siyi_features/higher.png)

在相同非高斯验证集上计算最优线性估计对解析后验的误差减去模型对解析后验的误差。第七箱在 9000 和 10000 步三个种子都为正，十箱平均仍全负。另抽两万样本复测该箱为 .004105、.004558、.001818。生成峰度仍远离真实值，[四阶曲线](../results/siyi_recovery/higher/recovery.png)。与 [Bardone 等](https://arxiv.org/html/2603.12901v1) 的后期利用高阶结构局部相符。箱为事后选取，未改变非高斯强度和对齐方向，不能给出统一学习时刻。

在仓库根目录以 PYTHONPATH=. 运行 .venv/bin/python scripts/siyi_features.py 和 .venv/bin/python scripts/siyi_features_report.py。需保留本地权重。
