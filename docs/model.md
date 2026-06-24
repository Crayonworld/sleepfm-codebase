# SleepFM 模型、训练与评估详解

本文档面向刚开始阅读 SleepFM 项目的同学，目标是把论文思路和当前公开代码对应起来，说明模型由哪些层组成、每一层的输入输出是什么、训练和测试脚本如何运行，以及应该怎样理解评估指标。

本文采用“代码优先，论文对照”的口径：所有类名、脚本名和默认通道设置以当前仓库为准；当论文中的内部实验设置与公开代码不一致时，会单独标注。

## 1. 项目总览

SleepFM 的核心目标是从多导睡眠监测数据 PSG 中学习通用表示。PSG 同时记录脑活动、心电和呼吸相关信号。论文把这三类信号称为：

- BAS：Brain Activity Signals，脑活动相关信号，通常包括 EEG、EOG、EMG。
- ECG：Electrocardiogram，心电信号。
- Respiratory：呼吸相关信号，例如胸腹运动、血氧、气流等。

项目的主要思想是：同一个 30 秒睡眠片段中，不同模态来自同一时间窗口，因此它们应该表达同一个生理状态。模型分别用三个 1D CNN 编码器处理三种模态，然后用对比学习让“同一个片段的不同模态 embedding”彼此靠近，让“不同片段的 embedding”彼此远离。

当前仓库的主流程是：

1. `sleepfm/0_extract_pretraining_data.py`：从原始文件中切出 30 秒 epoch，保存为 `.npy`。
2. `sleepfm/1_prepare_dataset.py`：按患者划分 `pretrain/train/valid/test`，生成 pickle 索引。
3. `sleepfm/2_pretrain.py`：用 pairwise 或 leave-one-out 对比学习训练三个模态编码器。
4. `sleepfm/3_generate_embed_pretraining.py`：加载预训练 checkpoint，生成每个 split 的 embedding。
5. `sleepfm/4_classification_eval_pretraining.py`：在冻结 embedding 上训练传统分类器并计算指标。

README 已说明，公开仓库主要给出可适配公开 CinC 数据集的预训练框架；论文中的主要结果来自 Stanford 内部大规模 PSG 数据，因此公开数据上的结果不会直接复现论文数值。

## 2. 数据、模态与张量形状

### 2.1 30 秒 epoch

`0_extract_pretraining_data.py` 默认将连续 PSG 信号切成 `chunk_duration=30.0` 秒的片段，并把信号重采样到 `target_sampling_rate=256` Hz。因此一个样本的时间长度为：

```text
30 秒 * 256 Hz = 7680 个采样点
```

PyTorch 中 1D 卷积的输入格式是：

```text
[N, C, L]
```

其中：

- `N`：batch size。
- `C`：通道数，也就是该模态包含多少条信号。
- `L`：时间长度。当前默认预处理下是 `7680`。

所以每个模态进入编码器前的典型形状是：

```text
[N, C, 7680]
```

### 2.2 当前公开代码中的通道划分

通道配置定义在 `sleepfm/config.py`：

```python
CHANNEL_DATA = {
    "Respiratory": ["CHEST", "SaO2", "ABD"],
    "Sleep_Stages": ["C3-M2", "C4-M1", "O1-M2", "O2-M1", "E1-M2"],
    "EKG": ["ECG"],
}
```

因此当前公开代码中三个编码器的输入通道数是：

| 模态 | 代码中的名称 | 通道 | 输入形状 |
| --- | --- | --- | --- |
| 呼吸 | `respiratory` | 3 | `[N, 3, 7680]` |
| 脑活动/睡眠分期相关信号 | `sleep_stages` | 5 | `[N, 5, 7680]` |
| 心电 | `ekg` | 1 | `[N, 1, 7680]` |

`sleepfm/model/dataset.py` 中的 `EventDataset.__getitem__` 会读取一个 `.npy` 文件，然后按 `CHANNEL_DATA_IDS` 取出对应通道，返回：

```python
[resp_data, sleep_data, ekg_data]
```

在 `2_pretrain.py` 里，DataLoader 会把它们堆叠成 batch：

```python
for (resp, sleep, ekg) in dataloader:
    resp  -> [N, 3, 7680]
    sleep -> [N, 5, 7680]
    ekg   -> [N, 1, 7680]
```

### 2.3 论文与公开代码的差异

SleepFM 论文描述的内部数据设置是 19 个 PSG 通道：

| 模态 | 论文中的通道数 | 当前公开代码通道数 |
| --- | ---: | ---: |
| BAS | 10 | 5 |
| ECG | 2 | 1 |
| Respiratory | 7 | 3 |

这不是模型结构冲突，而是数据集可用通道不同。`EffNet` 的第一层 `Conv1d(in_channel, 32, ...)` 会根据 `in_channel` 调整输入通道数，后续网络结构不变。换句话说，如果你自己的数据有 10 个 BAS 通道或 7 个呼吸通道，只需要正确修改 `config.py` 里的通道列表，并保证 `.npy` 数据通道顺序一致。

## 3. 模型构造

模型代码集中在 `sleepfm/model/models.py`，主要包含四个类：

- `Bottleneck`：MobileNetV2 风格的倒残差瓶颈块。
- `MBConv`：由多个 `Bottleneck` 堆叠成的 stage。
- `EffNet`：1D EfficientNet 风格主干网络，预训练时作为模态编码器。
- `EffNetSupervised`：监督分类版本，结构与 `EffNet` 基本一致，只是最后输出类别数。

论文说明模型借鉴了 EfficientNet 和 MobileNetV2 的思想：用深度可分离卷积减少参数量，用残差连接改善深层网络训练，用逐步下采样提取越来越抽象的时间序列特征。

### 3.1 `Bottleneck`

`Bottleneck` 是最小的特征提取单元。构造函数如下：

```python
Bottleneck(
    in_channel,
    out_channel,
    expansion,
    activation,
    stride=1,
    padding=1,
)
```

它内部有三层卷积：

| 顺序 | 层 | 作用 | 输入输出 |
| --- | --- | --- | --- |
| 1 | `conv1 = Conv1d(Cin, Cin*expansion, kernel_size=1)` | 通道扩张，把低维通道升到高维空间 | `[N, Cin, L] -> [N, Cin*e, L]` |
| 2 | `conv2 = Conv1d(Cin*e, Cin*e, kernel_size=3, groups=Cin*e, stride=stride, padding=1)` | depthwise 时序卷积，每个通道单独做卷积，负责提取局部时间模式 | `[N, Cin*e, L] -> [N, Cin*e, L']` |
| 3 | `conv3 = Conv1d(Cin*e, Cout, kernel_size=1)` | 通道压缩/投影，把扩张后的通道映射到目标通道数 | `[N, Cin*e, L'] -> [N, Cout, L']` |

其中 `e = expansion`，当前默认是 `6`。这对应 MobileNetV2 的 inverted residual 设计：先升维，再做轻量 depthwise 卷积，再降维。

`Bottleneck` 里还有：

- `BatchNorm1d`：出现在 `conv1` 和 `conv2` 后，稳定训练，使不同 batch 的激活分布更可控。
- `activation()`：默认在 `MBConv` 中传入 `nn.ReLU6`。ReLU6 会把激活限制在 `[0, 6]`，常见于 MobileNet 系列。
- `Dropout()`：默认 `p=0.5`。当前代码只在 `stride == 1` 的残差分支中应用。
- 残差连接：当 `stride == 1` 时，输出为 `x + y`。这要求输入输出形状相同，代码中也只在满足形状一致的 block 中使用。

`Bottleneck.forward` 的逻辑可以理解为：

```text
如果 stride == 1:
    y = expand -> BN -> ReLU6
    y = depthwise conv -> BN -> ReLU6
    y = project -> Dropout
    return x + y

如果 stride != 1:
    y = expand -> BN -> ReLU6
    y = depthwise conv, 同时下采样 -> BN -> ReLU6
    y = project
    return y
```

所以 `stride == 1` 的 block 主要负责在同一时间分辨率下增强表达；`stride == 2` 的 block 负责把时间长度减半，并改变通道数。

### 3.2 `MBConv`

`MBConv` 是一个 stage，由多个 `Bottleneck` 组成：

```python
MBConv(
    in_channel,
    out_channels,
    expansion,
    layers,
    activation=nn.ReLU6,
    stride=2,
)
```

当前实现中：

- 前 `layers - 1` 个 `Bottleneck` 使用 `stride=1`，输入输出通道都等于 `in_channel`，带残差连接。
- 最后一个 `Bottleneck` 使用 `stride=2`，把时间长度减半，并把通道数改为 `out_channels`。
- 整个 stage 后面再接一个 `BatchNorm1d(out_channels)`。

例如 `MBConv(40, 80, expansion=6, layers=3, stride=2)` 表示：

```text
[N, 40, L] -> Bottleneck stride=1 -> [N, 40, L]
           -> Bottleneck stride=1 -> [N, 40, L]
           -> Bottleneck stride=2 -> [N, 80, L/2]
           -> BatchNorm1d(80)
```

`MBConv` 的作用是分阶段提取特征。越靠前的 stage 更关注局部波形、短时变化；越靠后的 stage 时间分辨率更低，但通道数更多，更适合表达抽象的睡眠状态、呼吸模式或心电节律信息。

### 3.3 `EffNet`

`EffNet` 是当前项目最重要的编码器。三个模态各自有一个独立的 `EffNet`：

```python
model_resp  = models.EffNet(in_channel=3, stride=2, dilation=1)
model_sleep = models.EffNet(in_channel=5, stride=2, dilation=1)
model_ekg   = models.EffNet(in_channel=1, stride=2, dilation=1)
```

它们结构相同，只有第一层的 `in_channel` 不同。

默认参数是：

```python
depth = [1, 2, 2, 3, 3, 3, 3]
channels = [32, 16, 24, 40, 80, 112, 192, 320, 1280]
expansion = 6
stride = 2
dilation = 1
```

`depth` 表示 stage2 到 stage8 各自包含多少个 `Bottleneck`。因此每个编码器总共有：

```text
stage2: 1 个 Bottleneck
stage3: 2 个 Bottleneck
stage4: 2 个 Bottleneck
stage5: 3 个 Bottleneck
stage6: 3 个 Bottleneck
stage7: 3 个 Bottleneck
stage8: 3 个 Bottleneck
合计: 17 个 Bottleneck
```

### 3.4 `EffNet` 逐层输入输出

下面的表以当前公开代码默认输入 `[N, C, 7680]` 为例。`C` 是模态通道数：呼吸为 3，sleep stages/BAS 为 5，EKG 为 1。

| 阶段 | 代码层 | 操作 | 输出形状 | 作用 |
| --- | --- | --- | --- | --- |
| 输入 | - | 30 秒片段 | `[N, C, 7680]` | 一个 batch 的单模态原始信号 |
| Stage 1 | `Conv1d(C, 32, kernel=3, stride=2, padding=1)` | 初始卷积 | `[N, 32, 3840]` | 初步提取局部波形，并把时间长度减半 |
| Stage 1 BN | `BatchNorm1d(32)` | 标准化 | `[N, 32, 3840]` | 稳定激活分布 |
| Stage 2 | `MBConv(32 -> 16, depth=1)` | 下采样 block | `[N, 16, 1920]` | 降低时间分辨率，形成轻量低层特征 |
| Stage 3 | `MBConv(16 -> 24, depth=2)` | 1 个残差 block + 1 个下采样 block | `[N, 24, 960]` | 增强低层时序模式 |
| Pool 1 | `MaxPool1d(kernel=3, stride=1, padding=1)` | 最大池化 | `[N, 24, 960]` | 保持长度不变，增强局部鲁棒性 |
| Stage 4 | `MBConv(24 -> 40, depth=2)` | 下采样 | `[N, 40, 480]` | 提取更长时间范围内的模式 |
| Stage 5 | `MBConv(40 -> 80, depth=3)` | 下采样 | `[N, 80, 240]` | 扩展通道，学习更丰富的组合特征 |
| Stage 6 | `MBConv(80 -> 112, depth=3)` | 下采样 | `[N, 112, 120]` | 进一步压缩时间轴 |
| Pool 2 | `MaxPool1d(kernel=3, stride=1, padding=1)` | 最大池化 | `[N, 112, 120]` | 保持长度不变，平滑局部变化 |
| Stage 7 | `MBConv(112 -> 192, depth=3)` | 下采样 | `[N, 192, 60]` | 高层时序特征 |
| Stage 8 | `MBConv(192 -> 320, depth=3)` | 下采样 | `[N, 320, 30]` | 每个时间位置约对应 1 秒级别的压缩表示 |
| Stage 9 | `Conv1d(320, 1280, kernel=1)` | 通道投影 | `[N, 1280, 30]` | 把高层特征映射到 1280 维通道空间 |
| AAP | `AdaptiveAvgPool1d(1)` | 全局平均池化 | `[N, 1280, 1]` | 汇总整个 30 秒窗口 |
| Flatten + ReLU | `x[:, :, 0]` + `ReLU` | 去掉长度维 | `[N, 1280]` | 得到片段级向量 |
| Dropout | `Dropout(p=0.5)` | 正则化 | `[N, 1280]` | 降低过拟合 |
| FC, 原始 `EffNet` | `Linear(1280, 1)` | 二分类/回归式输出 | `[N, 1]` | 原类定义默认输出 1 维 |
| FC, 预训练脚本中 | `Linear(1280, 512)` | projection head | `[N, 512]` | 生成对比学习 embedding |

预训练脚本会显式替换最后一层：

```python
model_resp.fc = torch.nn.Linear(model_resp.fc.in_features, 512)
```

所以对比学习时，每个模态编码器输出的是 512 维 embedding：

```text
resp_emb  -> [N, 512]
sleep_emb -> [N, 512]
ekg_emb   -> [N, 512]
```

这些 embedding 随后会被 `torch.nn.functional.normalize` 做 L2 归一化，使点积等价于余弦相似度。

### 3.5 `EffNetSupervised`

`EffNetSupervised` 和 `EffNet` 的主干几乎一样，区别是最后一层：

```python
self.fc = nn.Linear(channels[8] + num_additional_features, num_classes)
```

默认 `num_classes=5`，对应睡眠分期：

```text
Wake, Stage 1, Stage 2, Stage 3, REM
```

`forward` 直接返回 logits，没有做 `softmax` 或 `log_softmax`。这是 PyTorch 分类模型的常见写法，因为 `CrossEntropyLoss` 内部会对 logits 做 `log_softmax`。

当前公开 pipeline 主要使用 `EffNet` 做自监督预训练，然后用 logistic regression 评估 embedding；完整的监督 CNN baseline 训练流程在论文中描述，但公开仓库的编号脚本没有单独提供一个完整的 supervised CNN 训练入口。

## 4. 对比学习训练方法

训练入口是 `sleepfm/2_pretrain.py`。它支持两种模式：

```text
--mode pairwise
--mode leave_one_out
```

### 4.1 训练前向流程

以三模态训练为例，一个 batch 的流程是：

```text
resp  [N, 3, 7680] -> respiratory EffNet -> [N, 512] -> normalize
sleep [N, 5, 7680] -> sleep_stages EffNet -> [N, 512] -> normalize
ekg   [N, 1, 7680] -> ekg EffNet -> [N, 512] -> normalize
```

归一化后，每个 embedding 的 L2 范数约等于 1。此时：

```python
torch.matmul(emb[i], emb[j].transpose(0, 1))
```

得到的是一个 `[N, N]` 相似度矩阵。第 `a` 行第 `b` 列表示 batch 中第 `a` 个样本的模态 `i` embedding 与第 `b` 个样本的模态 `j` embedding 的余弦相似度。

对比学习的标签是：

```python
labels = torch.arange(logits.shape[0], device=device)
```

也就是第 `k` 个样本在另一个模态中的正确匹配仍然是第 `k` 个样本。相似度矩阵的对角线是正样本，其余位置是 batch 内负样本。

### 4.2 temperature 参数

代码中有一个可训练温度参数：

```python
temperature = torch.nn.parameter.Parameter(torch.as_tensor(0.))
logits = cosine_similarity_matrix * torch.exp(temperature)
```

直觉上，`exp(temperature)` 会缩放 logits：

- 值越大，softmax 分布越尖锐，模型更强调最相似的匹配。
- 值越小，softmax 分布越平滑，训练信号更温和。

代码会把负温度截断回 0：

```python
if temperature < 0:
    with torch.no_grad():
        temperature.fill_(0)
```

因此实际缩放因子至少是 `exp(0)=1`。

### 4.3 Pairwise contrastive learning

Pairwise CL 对每一对模态单独做对比学习。三模态时包括：

```text
respiratory <-> sleep_stages
respiratory <-> ekg
sleep_stages <-> ekg
```

对任意两个模态 `i` 和 `j`，第 `k` 个样本的损失可以写成：

```text
loss(i -> j, k) =
-log exp(sim(z_i[k], z_j[k]) * exp(tau))
     / sum_m exp(sim(z_i[k], z_j[m]) * exp(tau))
```

其中：

- `z_i[k]`：第 `k` 个样本在模态 `i` 上的 embedding。
- `z_j[m]`：batch 中第 `m` 个样本在模态 `j` 上的 embedding。
- `sim`：余弦相似度。代码中通过 L2 normalize 后点积实现。
- `tau`：代码里的 `temperature`。

代码还会计算反方向：

```text
i -> j
j -> i
```

这对应：

```python
cross_entropy(logits, labels)
cross_entropy(logits.transpose(0, 1), labels)
```

直觉是：如果用呼吸 embedding 去检索 sleep embedding，正确 sleep 片段应该排第一；反过来用 sleep embedding 检索呼吸 embedding，也应该找回同一个 30 秒片段。

### 4.4 Leave-one-out contrastive learning

Leave-one-out CL 是论文的核心改动。它不是只比较两个模态，而是让一个模态去匹配“其他所有模态的平均表示”。

三模态时，如果当前目标是 `respiratory`，则其他模态平均表示为：

```text
other = (sleep_stages_embedding + ekg_embedding) / 2
```

代码对应：

```python
other_emb = torch.stack([
    emb[j] for j in list(range(i)) + list(range(i + 1, num_targets))
]).sum(0) / (num_targets - 1)
```

损失形式是：

```text
loss(i -> others, k) =
-log exp(sim(z_i[k], z_not_i[k]) * exp(tau))
     / sum_m exp(sim(z_i[k], z_not_i[m]) * exp(tau))
```

其中 `z_not_i[k]` 是第 `k` 个样本其他模态 embedding 的平均值。

代码同样计算两个方向：

```text
modality i -> other modalities average
other modalities average -> modality i
```

Leave-one-out 的直觉是：一个模态不应该只对齐某一个模态，而应该学习能同时解释其他模态共同语义的表示。论文实验显示，pairwise 更贴近跨模态检索任务，而 leave-one-out 在睡眠分期和 SDB 等下游分类任务上表现更好。

### 4.5 优化器、学习率和 checkpoint

`2_pretrain.py` 中的优化器是 SGD：

```python
optim = torch.optim.SGD(
    optim_params,
    lr=lr,
    momentum=0.9,
    weight_decay=weight_decay,
)
```

学习率调度器是：

```python
scheduler = torch.optim.lr_scheduler.StepLR(optim, lr_step_period)
```

含义是每隔 `lr_step_period` 个 epoch 衰减一次学习率。bash 脚本中使用：

```bash
epochs=20
lr=1e-3
lr_step_period=5
batch_size=32
```

这与论文正文中描述的 `lr=0.001`、`momentum=0.9`、`batch_size=32`、最多 20 epoch 基本一致。注意 Python 函数参数里的默认 `--lr` 是 `1e-4`，但提供的 bash 脚本覆盖为 `1e-3`。

每个 epoch 会跑 `pretrain` 和 `valid` 两个 split。训练只在 `split == "pretrain"` 时反向传播；`valid` 用于记录验证损失。代码保存：

- `checkpoint.pt`：最近一次 checkpoint。
- `best.pt`：当前最佳验证损失对应 checkpoint。

checkpoint 中会保存 epoch、temperature、优化器、scheduler、best loss，以及每个模态模型的 `state_dict`。

## 5. 生成 embedding

脚本 `sleepfm/3_generate_embed_pretraining.py` 负责把预训练好的编码器变成冻结特征提取器。

主要步骤是：

1. 读取 `best.pt`。
2. 创建 respiratory、sleep_stages、ekg 三个 `EffNet`。
3. 把每个模型的 `fc` 改成 `Linear(1280, 512)`。
4. 加载 checkpoint 中保存的三个 `state_dict`。
5. 对 `train/valid/test` split 逐 batch 前向。
6. 对每个输出 embedding 做 L2 normalize。
7. 保存为 pickle。

保存结果位于：

```text
<output_dir>/eval_data/<dataset_prefix>_<split>_emb.pickle
```

每个 pickle 文件包含一个长度为 3 的列表：

```text
[
  respiratory_embeddings,  # [num_samples, 512]
  sleep_embeddings,        # [num_samples, 512]
  ekg_embeddings           # [num_samples, 512]
]
```

如果后续评估使用 `--modality_type combined`，脚本会把三个 embedding 拼接成：

```text
[num_samples, 1536]
```

如果只评估单个模态，则输入分类器的是：

```text
[num_samples, 512]
```

## 6. 下游分类评估

评估入口是 `sleepfm/4_classification_eval_pretraining.py`，核心训练函数在 `sleepfm/utils.py` 的 `train_model`。

### 6.1 标签构造

评估脚本会读取：

- `dataset.pickle`：按患者和事件组织的数据。
- `dataset_events_-1.pickle`：按样本列出的事件路径。
- `eval_data/*_emb.pickle`：上一步生成的 embedding。

代码通过 `event_path -> label` 的映射恢复每个 embedding 对应的睡眠分期标签，然后只保留 `LABELS_DICT` 中定义的 5 类：

```python
LABELS_DICT = {
    "Wake": 0,
    "Stage 1": 1,
    "Stage 2": 2,
    "Stage 3": 3,
    "REM": 4,
}
```

当前公开评估脚本主要实现的是睡眠分期分类。论文还评估了 SDB、年龄、性别和检索任务，但这些完整评估流程没有全部在当前编号脚本中展开。

### 6.2 分类器

`train_model` 支持两类传统分类器：

```python
model_name="logistic" -> LogisticRegression(class_weight="balanced")
model_name="xgb"      -> XGBClassifier()
```

默认推荐 logistic regression，因为它更直接地衡量 embedding 的线性可分性。论文也主要使用 logistic regression 作为冻结 embedding 的下游分类器。

`class_weight="balanced"` 会让少数类获得更高权重，这对睡眠分期很重要，因为 Stage 1 等类别通常样本较少。

注意：当前 `train_model` 函数签名中有 `max_iter` 参数，命令行也会传入 `--max_iter`，但 logistic 分支实际构造的是 `LogisticRegression(class_weight="balanced")`，没有把 `max_iter` 传进去。因此当前代码会使用 scikit-learn 的默认 `max_iter=100`。如果训练时出现收敛警告，需要在代码中显式改为 `LogisticRegression(class_weight="balanced", max_iter=max_iter)`。

### 6.3 Accuracy

Accuracy 是最直观的指标：

```text
accuracy = 预测正确样本数 / 总样本数
```

代码：

```python
accuracy = accuracy_score(y_test, y_pred)
```

但睡眠分期类别不均衡，仅看 accuracy 容易被 Stage 2 等大类主导，所以还需要看 AUROC、AUPRC、macro average 等指标。

### 6.4 Classification report

代码使用：

```python
classification_report(y_test, y_pred, target_names=class_labels, output_dict=True)
```

它会给出每个类别的：

- precision：预测为该类的样本中有多少是真的。
- recall：该类真实样本中有多少被找出来。
- f1-score：precision 和 recall 的调和平均。
- support：该类测试样本数量。

对于 Stage 1 这类少数类别，recall 和 AUPRC 往往比整体 accuracy 更有解释价值。

### 6.5 Confusion matrix

混淆矩阵展示真实类别和预测类别之间的对应关系。行通常是真实标签，列是预测标签。

代码当前会画热力图：

```python
conf_matrix = confusion_matrix(y_test, y_pred)
sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="Blues", ...)
plt.show()
plt.close()
```

当前实现没有调用 `savefig`，所以虽然创建了 `figures` 目录，但图不会自动保存到文件。如果需要保留图片，应在 `plt.close()` 前添加 `plt.savefig(...)`。

### 6.6 AUROC

AUROC 衡量模型把正样本排在负样本前面的能力。对于多分类睡眠分期，代码采用 one-vs-rest：

```python
fpr[class_label], tpr[class_label], _ = roc_curve((y_test == i).astype(int), y_probs[:, i])
roc_auc[class_label] = auc(fpr[class_label], tpr[class_label])
```

对某个类别 `i` 来说：

- 正样本：真实标签等于 `i`。
- 负样本：所有其他类别。
- 分数：分类器输出的 `y_probs[:, i]`。

AUROC 越接近 1 越好，0.5 约等于随机排序。

### 6.7 AUPRC

AUPRC 是 precision-recall 曲线下面积，尤其适合类别不均衡任务：

```python
precision[class_label], recall[class_label], _ = precision_recall_curve(...)
average_precision[class_label] = average_precision_score(...)
```

如果某个类别很少见，AUROC 可能仍然较高，但 AUPRC 会更敏感地反映模型是否真的能把少数类排到前面。论文报告睡眠分期和 SDB 时都强调 AUPRC，就是因为这些任务存在明显类别不平衡。

### 6.8 Bootstrap 置信区间

代码使用 bootstrap 估计 AUROC 和 AUPRC 的置信区间：

```python
indices = np.random.choice(len(y_test), len(y_test), replace=True)
auc_score = roc_auc_score((y_test[indices] == i).astype(int), y_probs[indices, i])
prc_score = average_precision_score((y_test[indices] == i).astype(int), y_probs[indices, i])
```

默认 `n_bootstrap=100`，`alpha=0.95`。直觉是从测试集有放回采样 100 次，每次重新计算指标，然后取中间 95% 的范围作为不确定性估计。

小数据集或极少数类别上要注意：如果某次 bootstrap 采样只采到了单一类别，`roc_auc_score` 可能报错。这在 SDB 这类低患病率任务中特别常见。

### 6.9 Macro 与 weighted 指标

一般来说：

- macro average：每个类别权重相同，能反映少数类表现。
- weighted average：按每个类别样本数加权，更接近整体数据分布。

当前代码中，per-class AUROC/AUPRC 是按真实曲线计算的；但 `macro avg` 和 `weighted avg` 字段是基于 bootstrap 上下界的均值再聚合，而不是直接对 per-class AUROC/AUPRC 做标准 macro/weighted 聚合。阅读结果时应以每类 AUROC/AUPRC 和代码实现为准。

## 7. 运行流程

### 7.1 环境

README 推荐：

```bash
conda env create -f environment.yml
conda activate sleepfm_env
```

然后根据本机数据路径修改 `sleepfm/config.py`：

```python
PATH_TO_RAW_DATA = "你的原始数据路径"
PATH_TO_PROCESSED_DATA = "你的预处理输出路径"
```

如果使用 Windows PowerShell，需要注意仓库中的 `sleepfm/bash_scripts/*.sh` 是 bash 脚本，通常更适合在 Linux、WSL、Git Bash 或集群环境中运行。也可以直接运行 Python 脚本。

### 7.2 Step 0：提取 30 秒片段

直接运行：

```bash
python sleepfm/0_extract_pretraining_data.py \
  --data_path <raw_data_path> \
  --save_path <processed_data_path> \
  --num_files -1 \
  --chunk_duration 30.0 \
  --num_threads 4 \
  --target_sampling_rate 256
```

对应 bash 脚本：

```bash
cd sleepfm/bash_scripts
bash 0_extract_pretraining_data.sh
```

输出主要包括：

```text
<processed_data_path>/X/<patient_id>/<epoch>.npy
<processed_data_path>/Y/<patient_id>.pickle
```

### 7.3 Step 1：准备 split 和事件索引

```bash
python sleepfm/1_prepare_dataset.py \
  --dataset_dir <processed_data_path> \
  --random_state 42 \
  --test_size 100 \
  --num_threads 4 \
  --min_sample -1
```

输出：

```text
<processed_data_path>/dataset.pickle
<processed_data_path>/dataset_events_-1.pickle
```

划分是患者级别的，目的是避免同一个患者的片段同时出现在训练和测试中造成数据泄漏。

### 7.4 Step 2：对比学习预训练

Pairwise：

```bash
python sleepfm/2_pretrain.py \
  --dataset_dir <processed_data_path> \
  --dataset_file dataset_events_-1.pickle \
  --epochs 20 \
  --mode pairwise \
  --batch_size 32 \
  --lr 1e-3 \
  --lr_step_period 5 \
  --modality_types respiratory,sleep_stages,ekg
```

Leave-one-out：

```bash
python sleepfm/2_pretrain.py \
  --dataset_dir <processed_data_path> \
  --dataset_file dataset_events_-1.pickle \
  --epochs 20 \
  --mode leave_one_out \
  --batch_size 32 \
  --lr 1e-3 \
  --lr_step_period 5 \
  --modality_types respiratory,sleep_stages,ekg
```

对应 bash 脚本会依次跑两种模式：

```bash
cd sleepfm/bash_scripts
bash 2_pretrain.sh
```

### 7.5 Step 3：生成 embedding

```bash
python sleepfm/3_generate_embed_pretraining.py \
  outputs/output_leave_one_out_dataset_events_-1_lr_0.001_lr_sp_5_wd_0.0_bs_32_respiratory_sleep_stages_ekg \
  --dataset_dir <processed_data_path> \
  --dataset_file dataset_events_-1.pickle \
  --batch_size 32 \
  --num_workers 2 \
  --splits train,valid,test
```

输出：

```text
<output_dir>/eval_data/dataset_events_-1_train_emb.pickle
<output_dir>/eval_data/dataset_events_-1_valid_emb.pickle
<output_dir>/eval_data/dataset_events_-1_test_emb.pickle
```

### 7.6 Step 4：训练下游分类器并评估

```bash
python sleepfm/4_classification_eval_pretraining.py \
  --dataset_dir <processed_data_path> \
  --output_file outputs/output_leave_one_out_dataset_events_-1_lr_0.001_lr_sp_5_wd_0.0_bs_32_respiratory_sleep_stages_ekg \
  --modality_type combined \
  --model_name logistic \
  --max_iter 1000
```

可选模态：

```text
respiratory
sleep_stages
ekg
combined
```

`combined` 会拼接三个模态的 embedding，输入维度为 1536；单模态输入维度为 512。

## 8. 当前代码需要注意的地方

1. 公开代码和论文内部数据设置不同。论文主结果来自 14,000 多名受试者、100,000 小时以上的内部 PSG 数据；公开仓库示例面向 CinC 数据适配，README 也明确说明结果不会匹配论文。

2. `sleepfm/4_classification_eval_pretraining.py` 中存在：

   ```python
   breakpoint()
   ```

   直接运行评估脚本时会进入调试器。如果想批量运行评估，需要先删除或注释这一行。

3. 仓库提供的 `sleepfm/checkpoint/best.pt` 字段名与 `3_generate_embed_pretraining.py` 期望字段名不完全一致。脚本期望：

   ```text
   respiratory_state_dict
   sleep_stages_state_dict
   ekg_state_dict
   ```

   当前提供 checkpoint 中可见的字段是：

   ```text
   resp_state_dict
   sleep_state_dict
   ekg_state_dict
   ```

   如果直接复用该 checkpoint，可能需要调整加载字段名，或者使用 `2_pretrain.py` 自己训练生成新的 checkpoint。

4. `4_classification_eval_pretraining.py` 的 `--max_iter` 当前没有真正传给 logistic regression。若出现收敛警告，需要在 `utils.train_model` 中把 `max_iter` 传入 `LogisticRegression`。

5. 评估脚本创建了 `figures` 目录，但混淆矩阵当前只 `plt.show()`，没有保存图片。如果需要报告图，需要额外添加 `plt.savefig(...)`。

6. `2_pretrain.py` 中 `DataLoader` 的 `drop_last=(split == "train")`，但实际 split 名称是 `pretrain` 和 `valid`，因此当前预训练和验证都不会 drop last batch。这通常不影响理解，但小 batch 会改变最后一个 batch 的负样本数量。

## 9. 参考文献导读

这里不做全量综述，只解释与本项目最直接相关的参考文献方向。

### 9.1 SleepFM 主论文

Thapa et al. 的 SleepFM 论文提出了面向睡眠 PSG 的多模态基础模型。它的关键贡献是：

- 把 BAS、ECG、Respiratory 三种 PSG 模态一起用于自监督表示学习。
- 比较 pairwise CL 和 leave-one-out CL。
- 用冻结 embedding + logistic regression 验证 sleep stage、SDB、年龄、性别等下游任务。
- 证明多模态预训练在少标注数据场景下优于从头监督训练的 CNN baseline。

当前仓库实现的是论文方法的核心训练框架，但公开数据、通道数和部分评估任务与论文内部实验不完全一致。

### 9.2 AASM 睡眠评分标准

论文引用 Berry et al. 的 AASM manual。AASM 标准规定了睡眠分期和睡眠相关事件的临床评分规则。SleepFM 使用 30 秒片段作为基本单位，也与睡眠医学中常见的 30 秒 epoch 评分习惯一致。

这解释了为什么本项目不是随意切片，而是以 30 秒作为模型输入窗口。

### 9.3 MobileNetV2 与 EfficientNet

Sandler et al. 的 MobileNetV2 提出 inverted residual 和 depthwise separable convolution。SleepFM 的 `Bottleneck` 直接借鉴了这一思想：

```text
1x1 升维 -> depthwise 时序卷积 -> 1x1 降维 -> 残差连接
```

Tan 和 Le 的 EfficientNet 强调在深度、宽度和分辨率之间做高效平衡。SleepFM 不是直接照搬图像版 EfficientNet，而是把它改成 1D 时间序列 CNN，并减小通道规模，使它适合 PSG 波形。

### 9.4 InfoNCE、SimCLR、MoCo、SupCon 与 CLIP

Oord et al. 的 InfoNCE 是很多对比学习损失的基础。它的本质是：给定一个 query，在一组候选中把真正的 positive 排到最高。

SimCLR、MoCo、SupCon 是图像领域代表性的对比学习方法。它们说明了一个核心经验：如果能构造可靠的正负样本关系，模型可以在没有人工标签的情况下学到可迁移表示。

CLIP 则把这种思想扩展到图像和文本两个模态：同一图文对是正样本，batch 中其他图文组合是负样本。SleepFM 的三模态对比学习与 CLIP 的多模态对齐思想相似，只是模态从图文换成了 PSG 中的生理信号。

### 9.5 医学多模态对比学习

ConVIRT、GLoRIA 等工作把医学图像和文本报告对齐，说明多模态医学数据可以通过对比学习获得更强的表示。SleepFM 的不同点是输入不是图像和文本，而是多通道生理时间序列。

论文也引用了 ECG 表示学习和医学时间序列对比学习工作，例如 CLOCS、3KG、ECG 与 EHR/临床文本的多模态表示学习。这些工作说明心电等波形信号适合自监督学习；SleepFM 则进一步把脑活动、心电和呼吸放到同一个睡眠建模框架里。

### 9.6 睡眠自动分期与 SDB 检测

DeepSleepNet、U-Sleep、SeqSleepNet 等工作代表了监督式睡眠分期模型的发展方向。这些模型通常需要明确标签，并且常聚焦单一任务。SleepFM 的目标不同：先通过大规模无标签/弱标签 PSG 片段学习通用 embedding，再在下游任务上用简单分类器适配。

这也是为什么项目评估会强调“冻结 embedding + logistic regression”：如果一个简单线性模型就能取得较好结果，说明预训练 embedding 已经包含了有用的睡眠生理信息。

## 10. 最小复现检查清单

阅读或复现实验时，可以按下面顺序检查：

1. `config.py` 中原始数据路径、处理后数据路径和通道名是否匹配你的数据。
2. `.npy` 文件形状是否是 `[通道数, 时间长度]`，且时间长度通常为 `7680`。
3. `dataset_events_-1.pickle` 是否包含 `pretrain/train/valid/test`。
4. `2_pretrain.py` 输出目录下是否生成 `best.pt` 和 `checkpoint.pt`。
5. `3_generate_embed_pretraining.py` 是否生成 `eval_data/*_emb.pickle`。
6. 评估前是否处理了 `4_classification_eval_pretraining.py` 中的 `breakpoint()`。
7. 下游分类时确认使用的是单模态 `[N, 512]`，还是三模态拼接 `[N, 1536]`。
8. 解读指标时同时查看每类 AUROC、AUPRC、F1 和 support，不只看 accuracy。
