# M3 早期误差减半复核

在仓库根目录运行以下命令。使用 Apple Silicon CPU、Python 3.12、PyTorch 2.8.0。脚本调用项目的训练入口，关闭额外的影响探针、模型保存和末端非线性评估。只读 val_target 指标，每 10 步记录，连续 3 点不高于门槛，取第一个点。复跑会更新本目录下的结果。

```sh
PYTHONPATH=. .venv/bin/python results/siyi_m3_check/reproduce.py
PYTHONPATH=. .venv/bin/python results/siyi_m3_check/analyze.py
```

每组使用 101–105 五个种子。gauss 和 zero 为 1000 步高斯 M3，只有后者将输出层权重和偏置置零后开始训练。linear 是 200 步高斯 M1 Adam，nongauss 是 200 步非高斯 M3。curves.csv 保存每组四个谱段的原始误差。tau50.csv 的列名代表谱段，数值为步数，空白表示观察窗口内未达到。model 为训练曲线来源，reference 为同种子的第 0 步参照来源。gauss/zero 保留原训练轨迹，仅将各组门槛改为 EDM 跳连单独输出时该组误差的一半。该对照是事后敏感性分析。图中实线为五种子比值均值，阴影为范围，虚线为 0.5。先逐种子计算时间，再平均，不能从平均曲线直接读取平均时间。

高斯 M3 的前四方向和末 32 方向平均减半时间依次为 86 和 20 步。仅替换参照后变为 108 和 326 步，零输出层重训后为 122 和 428 步。结论对参照敏感。没有测量每个方向的独立学习顺序。
