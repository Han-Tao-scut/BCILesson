# 基于 CCA 与 EEGNet 的 SSVEP 解码实验报告

## 摘要

稳态视觉诱发电位（steady-state visual evoked potential, SSVEP）是一类与视觉刺激频率相关的脑电响应，常用于非侵入式脑机接口目标识别。本实验基于清华大学 BCI Lab SSVEP Benchmark Dataset，构建并比较了两类 40 分类 SSVEP 解码方法：典型相关分析（canonical correlation analysis, CCA）和轻量卷积神经网络 EEGNet。CCA 使用刺激频率的正弦/余弦参考信号作为强频率先验；EEGNet 则通过时间卷积和空间卷积从 EEG 片段中学习判别特征。实验使用 S1-S35 共 35 名受试者、40 个刺激目标和 6 个 block，共 8400 个 trial。结果显示，CCA 在 5 s 长窗口下达到 0.942024 的平均准确率，是非常强的训练无关基线；但在短窗口下准确率明显下降，1 s 仅为 0.290714。EEGNet 在 1 s、2 s 和 3 s 窗口下分别达到 0.564000 ± 0.006955、0.777857 和 0.885000，其中短窗口表现高于对应 CCA；但在 5 s 窗口下 EEGNet 为 0.918571，略低于 CCA。结果表明，EEGNet 在短时间窗 SSVEP 解码中具有一定优势，但 CCA 在长窗口下仍然是高效且可解释的强基线方法。

## 1. 研究背景与问题

SSVEP 解码的核心是根据 EEG 信号识别被试注视的闪烁目标。由于 SSVEP 响应通常与刺激频率同步，传统 CCA 方法可以直接构造不同刺激频率的参考信号，并选择与 EEG 相关性最高的频率作为预测类别。这种方法不需要监督训练，解释性强，适合作为 SSVEP 解码的基线。

然而，CCA 的性能依赖于时间窗中包含的频率证据。短时间窗能够提高 BCI 系统响应速度，但也会减少可观测的 SSVEP 周期，使频率特征更不稳定。本实验的核心问题是：

```text
在短时间窗下，EEGNet 是否能学习到 CCA 未显式建模的时空特征，从而接近或超过 CCA？
```

因此，本实验不是为了证明深度学习一定全面优于 CCA，而是通过同一数据集、同一通道选择和相近预处理流程，比较 CCA 与 EEGNet 在不同时间窗下的表现差异。

## 2. 数据集与预处理

本实验使用清华大学 BCI Lab SSVEP Benchmark Dataset。每名受试者的数据矩阵形状为：

```text
64 × 1500 × 40 × 6
```

分别对应：

```text
64 个 EEG 通道
1500 个采样点
40 个刺激目标
6 个 block / repetition
```

采样率为 250 Hz，每个 trial 包含 6 s EEG，其中前 0.5 s 为刺激前片段，之后为视觉刺激期间 EEG。本实验使用全部 35 名受试者 S1-S35。

为了突出 SSVEP 主要来源区域，CCA 和 EEGNet 均使用 9 个后脑通道：

```text
PZ, PO3, PO4, PO5, PO6, POZ, O1, OZ, O2
```

EEG 预处理采用 6-90 Hz 四阶 Butterworth 带通滤波。时间窗从刺激 onset 后开始截取，主要分析窗口为：

```text
0.5 s, 1.0 s, 2.0 s, 3.0 s, 5.0 s
```

其中 EEGNet 重点比较 1.0 s、2.0 s、3.0 s 和 5.0 s。对于 EEGNet，每个 trial 和每个 channel 单独进行 z-score 标准化：

```text
x = (x - mean) / std
```

## 3. 方法

### 3.1 CCA 解码器

CCA 解码器利用 SSVEP 与刺激频率同步的特点。对于每个刺激频率 f，构造包含 3 个谐波的参考信号：

```text
sin(2πft), cos(2πft)
sin(2π2ft), cos(2π2ft)
sin(2π3ft), cos(2π3ft)
```

因此每个目标对应一个形状为 `6 × time_points` 的参考矩阵。对于一个 EEG trial，输入矩阵 `X` 的形状为：

```text
channels × time_points
```

CCA 分别计算 EEG 与 40 个候选参考矩阵之间的第一典型相关系数，并选择相关系数最大的目标作为预测类别：

```text
pred = argmax(ρ_1, ρ_2, ..., ρ_40)
```

CCA 不需要训练数据，因此在 5 s 结果中直接使用所有 S1-S35 的 trial 进行评估。

### 3.2 EEGNet 解码器

EEGNet 用于检验数据驱动模型是否能在短时间窗下学习额外的时空判别特征。输入张量格式为：

```text
batch × 1 × channels × time_points
```

模型结构包括：

```text
Temporal convolution
BatchNorm
Depthwise spatial convolution
BatchNorm
ELU
Average pooling
Dropout
Separable convolution
BatchNorm
ELU
Average pooling
Dropout
Linear classifier
```

主要参数为：

| 参数 | 数值 |
|---|---:|
| channels | 9 |
| classes | 40 |
| F1 | 8 |
| D | 2 |
| F2 | 16 |
| temporal kernel | 64 |
| dropout | 0.5 |
| optimizer | Adam |
| learning rate | 1e-3 |
| batch size | 64 |
| epochs | 100 |
| early stopping patience | 15 |

EEGNet 使用 block-wise split：

| Split | Blocks | Trials |
|---|---|---:|
| Train | block 1-4 | 5600 |
| Validation | block 5 | 1400 |
| Test | block 6 | 1400 |

需要注意的是，该划分是 across-subject block-wise split，而不是 subject-independent split。训练集、验证集和测试集包含同一批受试者的不同 block，因此结果不能解释为跨被试泛化性能。

## 4. 实验结果

### 4.1 CCA 在长窗口下表现强，但短窗口下降明显

首先使用 CCA 在不同 EEG 时间窗下进行 40 分类解码。结果如下：

| Time window | CCA accuracy |
|---:|---:|
| 0.5 s | 0.054167 |
| 1.0 s | 0.290714 |
| 2.0 s | 0.727976 |
| 3.0 s | 0.856548 |
| 5.0 s | 0.942024 |

5 s 条件下，CCA 在全部 8400 个 trial 中正确分类 7913 个，准确率为 0.942024。这说明在包含足够 SSVEP 周期的长窗口下，基于频率先验的 CCA 非常有效。

但短窗口下 CCA 性能明显下降。尤其在 1 s 窗口，准确率仅为 0.290714；0.5 s 窗口进一步下降到 0.054167。该趋势说明，CCA 对稳定频率证据的依赖较强，时间窗缩短会削弱其判别能力。

### 4.2 EEGNet 在短窗口下相对 CCA 有优势

随后训练 EEGNet，并与 CCA 在相同时间窗下比较。结果如下：

| Time window | CCA accuracy | EEGNet accuracy | EEGNet - CCA |
|---:|---:|---:|---:|
| 1.0 s | 0.290714 | 0.564000 ± 0.006955 | +0.273286 |
| 2.0 s | 0.727976 | 0.777857 | +0.049881 |
| 3.0 s | 0.856548 | 0.885000 | +0.028452 |
| 5.0 s | 0.942024 | 0.918571 | -0.023452 |

结果显示，EEGNet 在 1 s、2 s 和 3 s 窗口下均高于 CCA。其中 1 s 提升最明显：CCA 为 0.290714，EEGNet 多 seed 平均测试准确率为 0.564000 ± 0.006955。2 s 和 3 s 也有提升，但幅度较小，分别为 +0.049881 和 +0.028452。

5 s 条件下，CCA 仍然略高于 EEGNet。CCA 达到 0.942024，而 EEGNet 为 0.918571。这说明在长时间窗下，显式使用刺激频率先验的 CCA 仍然是很强的基线。

对应图表见：

```text
results/eegnet_cca_nature_figure.png
results/eegnet_cca_nature_figure.svg
```

### 4.3 多 seed 结果支持 1 s EEGNet 表现稳定

由于深度学习训练结果可能受随机初始化和 mini-batch 顺序影响，本实验对 1 s EEGNet 进行了 5 个随机种子的重复训练：

```text
7, 21, 42, 84, 168
```

结果如下：

| Seed | Best epoch | Val accuracy | Test accuracy |
|---:|---:|---:|---:|
| 7 | 95 | 0.597143 | 0.563571 |
| 21 | 93 | 0.592857 | 0.570000 |
| 42 | 89 | 0.593571 | 0.553571 |
| 84 | 92 | 0.595000 | 0.570714 |
| 168 | 95 | 0.585714 | 0.562143 |

多 seed 平均结果为：

```text
Test accuracy = 0.564000 ± 0.006955
Range = 0.553571 - 0.570714
```

所有 seed 的测试准确率均明显高于 CCA 1 s 的 0.290714，说明 1 s EEGNet 的优势不是单次随机训练造成的偶然结果。

### 4.4 训练策略增强带来的收益有限

本实验还测试了一个训练策略增强版本，包括：

```text
weight decay = 1e-4
label smoothing = 0.05
ReduceLROnPlateau
```

1 s 窗口下结果为：

| Version | Val accuracy | Test accuracy |
|---|---:|---:|
| EEGNet original | 0.593571 | 0.553571 |
| EEGNet enhanced | 0.590714 | 0.557143 |

增强版测试准确率仅提升 0.003571，幅度很小。因此，本实验不将训练策略增强作为主要贡献，而将主要结论聚焦于 EEGNet 架构在短窗口下相对 CCA 的表现差异。

## 5. 讨论

本实验得到的核心发现是：CCA 和 EEGNet 在不同时间窗下各有优势。CCA 在 5 s 长窗口下表现最好，说明当 EEG 片段中包含足够多的 SSVEP 周期时，直接利用刺激频率先验是一种非常有效的方法。CCA 不需要训练，计算过程透明，结果也容易解释，因此适合作为 SSVEP 解码的强基线。

EEGNet 的优势主要出现在短时间窗。1 s 窗口下，EEGNet 的多 seed 平均准确率达到 0.564000 ± 0.006955，明显高于 CCA 的 0.290714。这可能说明轻量卷积神经网络能够从短 EEG 片段中学习到 CCA 未显式建模的时空特征，例如局部时间模式、通道间空间组合或非理想正弦参考信号之外的判别信息。

但是，EEGNet 的优势并不是随着时间窗增加而持续扩大。2 s 和 3 s 的提升幅度较小，5 s 时 CCA 反而略高。这一结果提示，深度学习模型并没有全面取代 CCA；当窗口足够长时，SSVEP 的频率结构已经比较稳定，CCA 的强频率先验可以充分发挥作用。

因此，更合理的结论是：

```text
EEGNet can improve short-window SSVEP decoding, especially at 1 s, but CCA remains a strong and interpretable baseline for long-window decoding.
```

## 6. 局限性

本实验仍有以下限制：

1. EEGNet 使用的是 block-wise split，而不是 subject-independent split。因此结果不能说明模型能够泛化到完全未见过的新受试者。
2. EEGNet 的 2 s、3 s 和 5 s 结果目前各为单 seed 训练，只有 1 s 做了多 seed 重复实验。
3. 本实验没有进行统计显著性检验，因此不能使用“显著优于”这样的结论。
4. CCA 只实现了基础版本，没有加入 filter-bank CCA、phase-aware reference 或 ensemble CCA。
5. EEGNet 没有系统搜索超参数，也没有加入更复杂的数据增强或跨被试迁移学习。
6. EEG 预处理较简单，没有进行复杂伪迹剔除。

这些限制意味着本实验应被解释为课程项目中的方法比较与可复现实验，而不是 state-of-the-art 性能声明。

## 7. 结论

本实验完成了基于 CCA 和 EEGNet 的 SSVEP 40 分类解码流程。CCA 在 5 s 长窗口下达到 0.942024 的准确率，证明了训练无关频率先验方法在 SSVEP 解码中的强大效果。与此同时，EEGNet 在 1 s、2 s 和 3 s 短窗口下高于 CCA，尤其 1 s 多 seed 平均准确率达到 0.564000 ± 0.006955，表明轻量深度学习模型能够在短时间窗中学习有用的时空判别特征。

总体而言，CCA 更适合作为长窗口、高解释性的强基线；EEGNet 则在响应速度要求更高的短窗口场景中具有应用潜力。二者的比较说明，SSVEP 解码方法的选择需要同时考虑准确率、时间窗长度、可解释性和训练成本。

## 8. 复现与结果文件

主要代码文件：

```text
main.py
model_eegnet.py
dataset_ssvep.py
train_eegnet.py
plot_eegnet_nature.py
```

主要结果文件：

```text
results/accuracy_by_window.csv
results/accuracy_by_subject.csv
results/window_accuracy.png
results/confusion_matrix.png
results/eegnet_1s_results.csv
results/eegnet_2s_results.csv
results/eegnet_3s_results.csv
results/eegnet_5s_results.csv
results/eegnet_1s_multiseed_results.csv
results/eegnet_1s_multiseed_summary.csv
results/eegnet_cca_nature_figure.png
results/eegnet_cca_nature_figure_source_data.csv
```

深度学习环境使用已有 micromamba 环境：

```text
factory
PyTorch 2.9.1+cu128
CUDA available
```

## Claim-evidence map

| Claim | Evidence | Status |
|---|---|---|
| CCA 是强长窗口 SSVEP baseline | 5 s CCA accuracy = 0.942024, 7913 / 8400 correct trials | supported |
| CCA 短窗口性能明显下降 | 1 s CCA = 0.290714, 0.5 s CCA = 0.054167 | supported |
| EEGNet 在 1 s 窗口稳定高于 CCA | 1 s EEGNet multi-seed = 0.564000 ± 0.006955, CCA = 0.290714 | supported |
| EEGNet 在 2-3 s 窗口也高于 CCA，但提升较小 | 2 s delta = +0.049881; 3 s delta = +0.028452 | supported |
| EEGNet 全面优于 CCA | 5 s EEGNet = 0.918571, CCA = 0.942024 | not supported / not claimed |
| 当前结果证明跨被试泛化 | split 中训练、验证、测试包含同一批受试者 | not supported / not claimed |

## 中文写作说明

本文按照“问题-方法-证据-边界”的结构组织。首先用 CCA 时间窗实验说明短窗口是主要瓶颈，然后引入 EEGNet 作为短窗口数据驱动模型。结果部分避免夸大深度学习优势，而是强调 EEGNet 的优势集中在 1 s 短窗口；5 s 时 CCA 仍然更强。这样的写法更符合当前证据，也更容易在报告答辩中解释。
