# CinC 四分支 SleepFM 睡眠呼吸暂停项目说明

本文档说明如何在当前 SleepFM 代码框架上，使用本地 CinC 数据
`E:\Data\CinC\training` 进行睡眠呼吸暂停/低通气二分类实验。项目目标是在原有
`respiratory + sleep_stages + ekg` 三分支 SleepFM 基础上，增加一个基于 EEG
频域表示的 `eeg_stft` 分支，形成四分支多模态预训练与下游分类流程。

本文档是项目设计与实现说明，不代表当前仓库代码已经完成全部四分支改造。当前公开代码仍以三分支为主，后续实现时需要按本文列出的接口位置扩展。

## 1. 项目目标

原 SleepFM 使用同一 30 秒 PSG 片段中的多模态信号做对比学习，使不同模态的
embedding 在共享语义空间中对齐。本项目沿用这一思路，但把 EEG 的频域信息作为额外模态：

```text
respiratory + sleep_stages + ekg + eeg_stft
```

主实验设置如下：

- 数据集：CinC 2018 training 数据，路径为 `E:\Data\CinC\training`。
- 样本单位：30 秒 epoch。
- 切分方式：按受试者划分，避免同一受试者跨 split 造成数据泄漏。
- 预训练方式：`leave_one_out` 对比学习。
- 下游任务：睡眠呼吸暂停/低通气二分类。
- 下游训练形式：冻结四分支 embedding，拼接后训练 `class_weight="balanced"` 的
  Logistic Regression。
- 异常定义：一个 30 秒样本内，呼吸暂停/低通气事件累计占用时间 `>=10s`，标为异常；
  否则标为正常。

## 2. 数据来源与目录结构

本地数据目录经检查包含 994 个 CinC 受试者目录。每个受试者目录应包含四类核心文件：

```text
E:\Data\CinC\training\<record_id>\
  <record_id>.mat
  <record_id>.hea
  <record_id>.arousal
  <record_id>-arousal.mat
```

各文件用途如下：

| 文件 | 用途 |
| --- | --- |
| `.mat` | 原始多通道 PSG 波形，变量通常为 `val` |
| `.hea` | WFDB header，包含采样率、采样点数和通道名 |
| `.arousal` | WFDB annotation 文件，包含睡眠分期点标注和呼吸事件区间标注 |
| `-arousal.mat` | HDF5 形式标签文件，包含睡眠分期、arousal 等逐采样标签 |

当前 SleepFM 预处理脚本 `sleepfm/0_extract_pretraining_data.py` 会把连续信号切成 30 秒
epoch，并保存为 `.npy`。默认目标采样率是 256 Hz，因此每个 epoch 的时间长度为：

```text
30 s * 256 Hz = 7680 samples
```

预处理后的单个样本张量约定为：

```text
[channel, time] = [13, 7680]
```

13 个通道顺序由 `sleepfm/config.py` 中的 `ALL_CHANNELS` 定义：

```python
ALL_CHANNELS = [
    "F3-M2", "F4-M1", "C3-M2", "C4-M1", "O1-M2", "O2-M1",
    "E1-M2", "Chin1-Chin2", "ABD", "CHEST", "AIRFLOW", "SaO2", "ECG"
]
```

## 3. 受试者级数据划分

本项目沿用原 `sleepfm/1_prepare_dataset.py` 的 split 逻辑，而不是按 epoch 随机切分。
这样可以保证同一个受试者的所有 epoch 只出现在一个 split 中。

原脚本逻辑为：

1. 所有受试者先按 `test_size=0.25` 拆分为：
   - `pretrain`：约 75% 受试者。
   - 下游候选集合：约 25% 受试者。
2. 从下游候选集合中固定抽取 `test_size=100` 个受试者作为 `test`。
3. 从剩余下游受试者中抽取 10% 作为 `valid`。
4. 剩余受试者作为 `train`。

对于 `E:\Data\CinC\training` 中的 994 个受试者，按当前脚本参数预期约为：

| Split | 用途 | 受试者数 |
| --- | --- | ---: |
| `pretrain` | 自监督/对比学习预训练 | 745 |
| `train` | 下游二分类训练 | 134 |
| `valid` | 下游调参或阈值选择 | 15 |
| `test` | 最终测试 | 100 |

实际数字应以运行 `1_prepare_dataset.py` 后日志输出和生成的 `dataset.pickle` 为准。

## 4. 睡眠呼吸暂停/低通气二分类标签

### 4.1 阳性事件范围

本项目严格只统计呼吸暂停和低通气事件，阳性事件包括：

```text
resp_hypopnea
resp_obstructiveapnea
resp_centralapnea
resp_mixedapnea
```

不计入阳性的事件包括但不限于：

```text
resp_partialobstructive
resp_hypoventilation
resp_cheynestokesbreath
arousal_*
```

这样做是为了让任务定义与“睡眠呼吸暂停/低通气二分类”保持一致，避免把其他呼吸异常或觉醒事件混入标签。

### 4.2 30 秒 epoch 标签规则

对每个 30 秒 epoch，设窗口为：

```text
[epoch_start_sec, epoch_end_sec)
```

对每个 apnea/hypopnea 事件区间，设事件为：

```text
[event_start_sec, event_end_sec)
```

计算该事件与 epoch 的重叠时长：

```text
overlap_sec = max(0, min(epoch_end_sec, event_end_sec) - max(epoch_start_sec, event_start_sec))
```

把所有阳性事件与该 epoch 的重叠时长求和：

```text
apnea_hypopnea_duration_sec = sum(overlap_sec)
```

标签定义为：

```text
if apnea_hypopnea_duration_sec >= 10:
    label = 1  # Apnea_Hypopnea
else:
    label = 0  # Normal
```

类别名固定为：

```python
CLASS_LABELS = ["Normal", "Apnea_Hypopnea"]
LABELS_DICT = {
    "Normal": 0,
    "Apnea_Hypopnea": 1,
}
```

关键边界条件：

- 无 apnea/hypopnea 事件：`Normal`。
- 累计 9.9 秒：`Normal`。
- 累计 10.0 秒：`Apnea_Hypopnea`。
- 事件跨越 epoch 边界：只统计落在当前 30 秒窗口内的重叠部分。
- 一个 epoch 内多个阳性事件：重叠秒数累计求和。

## 5. 四分支模态设计

### 5.1 原始三分支

当前公开代码中的三分支通道划分如下：

| 模态名 | 通道 | 输入张量 |
| --- | --- | --- |
| `respiratory` | `CHEST`, `SaO2`, `ABD` | `[N, 3, 7680]` |
| `sleep_stages` | `C3-M2`, `C4-M1`, `O1-M2`, `O2-M1`, `E1-M2` | `[N, 5, 7680]` |
| `ekg` | `ECG` | `[N, 1, 7680]` |

每个分支使用独立的 1D `EffNet` 编码器，并把最后的 `fc` 层改为输出 512 维 embedding：

```text
EffNet(...).fc = Linear(1280, 512)
```

### 5.2 新增 `eeg_stft` 频域分支

新增第四个分支命名为：

```text
eeg_stft
```

该分支使用与 `sleep_stages` 相同的 EEG/EOG 相关通道：

```text
C3-M2, C4-M1, O1-M2, O2-M1, E1-M2
```

输入波形为：

```text
[N, 5, 7680]
```

然后在线计算 STFT，默认参数为：

| 参数 | 值 |
| --- | --- |
| `n_fft` | 256 |
| `win_length` | 256 |
| `hop_length` | 128 |
| `window` | Hann window |
| 频谱值 | `log1p(abs(stft))` |
| 相位 | 不使用 |

在 256 Hz 采样率下，该设置对应：

- 1 秒分析窗。
- 0.5 秒步长。
- 129 个频率 bin。

为复用当前 1D `EffNet`，频谱张量不进入 2D CNN，而是展平成 1D CNN 可接受的形式：

```text
原始 EEG:      [N, 5, 7680]
STFT 幅值谱:   [N, 5, 129, T]
展平后输入:    [N, 5 * 129, T] = [N, 645, T]
```

其中 `T` 是 STFT 时间帧数。实现时建议固定 `center=False`，减少边界 padding 对 30 秒窗口的影响，此时：

```text
T = floor((7680 - 256) / 128) + 1 = 59
```

因此 `eeg_stft` 分支的 EffNet 输入为：

```text
[N, 645, 59]
```

该分支仍输出 512 维 embedding：

```text
eeg_stft: [N, 645, 59] -> EffNet -> [N, 512]
```

## 6. Leave-One-Out 四分支预训练

四个分支分别生成 embedding：

```text
z_resp      = f_resp(respiratory)
z_sleep     = f_sleep(sleep_stages)
z_ekg       = f_ekg(ekg)
z_eeg_stft  = f_eeg_stft(eeg_stft)
```

每个 embedding 都做 L2 normalize：

```text
z_i = normalize(z_i)
```

在 `leave_one_out` 模式下，对每个目标分支 `i`，用其他三个分支 embedding 的平均值作为
`other_emb`：

```text
other_emb_i = mean(z_j for j != i)
```

然后计算双向 InfoNCE/cross entropy：

```text
logits = z_i @ other_emb_i.T * exp(temperature)
loss_i_to_other = CE(logits, labels)
loss_other_to_i = CE(logits.T, labels)
```

四分支总 loss 为所有分支双向 loss 的平均：

```text
loss = mean([
    respiratory <-> other,
    sleep_stages <-> other,
    ekg <-> other,
    eeg_stft <-> other,
])
```

预训练 checkpoint 中应保存四个分支权重：

```text
respiratory_state_dict
sleep_stages_state_dict
ekg_state_dict
eeg_stft_state_dict
```

## 7. 下游二分类训练与评估

预训练完成后，用 `best.pt` 冻结四个编码器，为 `train/valid/test` 生成 embedding。

每个 split 的 embedding pickle 应包含四个元素：

```python
[
    respiratory_emb,  # [N, 512]
    sleep_stages_emb, # [N, 512]
    ekg_emb,          # [N, 512]
    eeg_stft_emb,     # [N, 512]
]
```

主实验使用 combined embedding：

```text
[N, 512] * 4 -> concat -> [N, 2048]
```

下游分类器沿用原项目的冻结表示评估形式：

```python
LogisticRegression(class_weight="balanced", max_iter=max_iter)
```

训练数据：

- `train`：拟合 Logistic Regression。
- `valid`：用于调参、阈值选择或报告开发集指标。
- `test`：只用于最终报告。

报告指标建议包括：

- Accuracy。
- Precision。
- Recall。
- F1。
- AUROC。
- AUPRC。
- Confusion matrix。
- 每类 support。

因为睡眠呼吸暂停/低通气通常类别不平衡，主指标建议优先看 AUROC、AUPRC、Recall、F1，而不是只看 Accuracy。

## 8. 需要扩展的代码接口

当前仓库中多个位置硬编码了三模态，需要扩展为四模态。

### 8.1 `sleepfm/config.py`

需要新增：

```python
MODALITY_TYPES = ["respiratory", "sleep_stages", "ekg", "eeg_stft"]

CLASS_LABELS = ["Normal", "Apnea_Hypopnea"]
NUM_CLASSES = 2

LABELS_DICT = {
    "Normal": 0,
    "Apnea_Hypopnea": 1,
}
```

建议显式增加频域分支配置：

```python
STFT_CONFIG = {
    "n_fft": 256,
    "win_length": 256,
    "hop_length": 128,
    "center": False,
}
```

### 8.2 `sleepfm/model/dataset.py`

`EventDataset.__getitem__` 需要支持 `eeg_stft`：

```text
读取 .npy -> 取 EEG 通道 -> STFT -> log1p 幅值谱 -> 展平为 [645, 59]
```

当 `modality_type=["respiratory", "sleep_stages", "ekg", "eeg_stft"]` 时，返回顺序应固定为：

```python
(resp, sleep, ekg, eeg_stft)
```

该顺序必须与预训练、embedding 生成和下游评估中的 `MODALITY_TYPES` 一致。

### 8.3 `sleepfm/2_pretrain.py`

需要去掉三分支条件分支，改为按 `modality_types` 动态创建模型和动态前向。

新增分支：

```python
model_eeg_stft = models.EffNet(in_channel=645, stride=2, dilation=1)
model_eeg_stft.fc = torch.nn.Linear(model_eeg_stft.fc.in_features, 512)
model_dict["eeg_stft"] = model_eeg_stft
```

训练 batch 解包需要支持四个返回值：

```python
for batch in dataloader:
    modality_batch = dict(zip(modality_types, batch))
```

leave-one-out loss 不需要改数学形式，只需要让 `num_targets = 4` 并按列表动态计算。

### 8.4 `sleepfm/3_generate_embed_pretraining.py`

需要加载 `eeg_stft_state_dict`，并为每个 split 追加第四个 embedding。

保存格式从三元素列表扩展为四元素列表：

```python
emb = [resp_emb, sleep_emb, ekg_emb, eeg_stft_emb]
```

### 8.5 `sleepfm/4_classification_eval_pretraining.py`

需要把 `choices` 扩展为：

```python
["respiratory", "sleep_stages", "ekg", "eeg_stft", "combined"]
```

当 `modality_type == "combined"` 时，拼接四个 embedding，维度为 `[N, 2048]`。

同时需要把原睡眠分期标签替换为睡眠呼吸暂停二分类标签，并移除脚本中的 `breakpoint()`。

### 8.6 `sleepfm/utils.py`

当前 `train_model` 的 logistic 分支应显式传入 `max_iter`：

```python
LogisticRegression(class_weight="balanced", max_iter=max_iter)
```

这可以减少 Logistic Regression 在高维 combined embedding 上的收敛警告。

## 9. 实验流程

### Step 0：抽取 30 秒 epoch

```powershell
python sleepfm/0_extract_pretraining_data.py `
  --data_path E:\Data\CinC\training `
  --save_path datasets\cinc_sleep_apnea `
  --num_files -1 `
  --chunk_duration 30.0 `
  --target_sampling_rate 256 `
  --num_threads 4
```

输出结构：

```text
datasets\cinc_sleep_apnea\
  X\<record_id>\<record_id>_<epoch_idx>.npy
  Y\<record_id>.pickle
```

### Step 1：构建 subject split 和二分类事件索引

```powershell
python sleepfm/1_prepare_dataset.py `
  --dataset_dir datasets\cinc_sleep_apnea `
  --random_state 42 `
  --test_size 100 `
  --min_sample -1 `
  --num_threads 4
```

四分支二分类项目需要在该步骤或新增脚本中，把原睡眠分期标签替换为第 4 节定义的
`Normal / Apnea_Hypopnea` 标签。

预期索引文件：

```text
dataset.pickle
dataset_events_-1.pickle
```

### Step 2：四分支 leave-one-out 预训练

```powershell
python sleepfm/2_pretrain.py `
  --dataset_dir datasets\cinc_sleep_apnea `
  --dataset_file dataset_events_-1.pickle `
  --mode leave_one_out `
  --modality_types respiratory,sleep_stages,ekg,eeg_stft `
  --batch_size 32 `
  --epochs 100 `
  --lr 0.001 `
  --lr_step_period 5 `
  --weight_decay 0.0
```

预期 checkpoint：

```text
best.pt
checkpoint.pt
```

### Step 3：生成四分支 embedding

```powershell
python sleepfm/3_generate_embed_pretraining.py `
  outputs/output_leave_one_out_dataset_events_-1_lr_0.001_lr_sp_5_wd_0.0_bs_32_respiratory_sleep_stages_ekg_eeg_stft `
  --dataset_dir datasets\cinc_sleep_apnea `
  --dataset_file dataset_events_-1.pickle `
  --splits train,valid,test `
  --batch_size 32
```

预期输出：

```text
eval_data\dataset_events_-1_train_emb.pickle
eval_data\dataset_events_-1_valid_emb.pickle
eval_data\dataset_events_-1_test_emb.pickle
```

### Step 4：训练睡眠呼吸暂停二分类器

```powershell
python sleepfm/4_classification_eval_pretraining.py `
  --dataset_dir datasets\cinc_sleep_apnea `
  --output_file outputs/output_leave_one_out_dataset_events_-1_lr_0.001_lr_sp_5_wd_0.0_bs_32_respiratory_sleep_stages_ekg_eeg_stft `
  --modality_type combined `
  --model_name logistic `
  --max_iter 1000
```

主实验使用 `combined`，即四分支 2048 维 embedding。单分支消融实验可分别使用：

```text
respiratory
sleep_stages
ekg
eeg_stft
```

## 10. 测试与验收标准

### 10.1 数据检查

检查项：

- `E:\Data\CinC\training` 存在。
- 受试者目录数为 994。
- 每个受试者目录包含 `.mat`、`.hea`、`.arousal`、`-arousal.mat` 四个核心文件。
- `.hea` 中通道名能与 `ALL_CHANNELS` 对齐。

### 10.2 标签检查

必须覆盖以下场景：

| 场景 | 预期标签 |
| --- | --- |
| 无 apnea/hypopnea 事件 | `Normal` |
| 累计 9.9 秒 | `Normal` |
| 累计 10.0 秒 | `Apnea_Hypopnea` |
| 事件跨 epoch 边界，当前窗口重叠不足 10 秒 | `Normal` |
| 事件跨 epoch 边界，当前窗口重叠达到 10 秒 | `Apnea_Hypopnea` |
| 多个阳性事件累计达到 10 秒 | `Apnea_Hypopnea` |
| 只有 `partial_obstructive` 或 `hypoventilation` | `Normal` |

### 10.3 STFT 分支检查

输入：

```text
sleep_stages EEG epoch: [5, 7680]
```

预期：

```text
STFT output before flatten: [5, 129, 59]
EffNet input:               [645, 59]
batch input:                [N, 645, 59]
EffNet output:              [N, 512]
```

### 10.4 Split 检查

检查项：

- `pretrain/train/valid/test` 的受试者集合两两不相交。
- 同一 `record_id` 的所有 epoch 只属于一个 split。
- 记录每个 split 的受试者数、epoch 数、阳性样本数、阴性样本数。
- 测试集不参与任何模型选择。

### 10.5 训练产物检查

预训练完成后应存在：

```text
best.pt
checkpoint.pt
```

checkpoint 应包含：

```text
respiratory_state_dict
sleep_stages_state_dict
ekg_state_dict
eeg_stft_state_dict
temperature
optim_dict
scheduler_dict
```

embedding 生成后应存在：

```text
dataset_events_-1_train_emb.pickle
dataset_events_-1_valid_emb.pickle
dataset_events_-1_test_emb.pickle
```

每个 embedding pickle 应包含四个 `[N, 512]` 张量，`combined` 后维度为 `[N, 2048]`。

下游分类后应输出：

```text
models\combined_model.pickle
probs\combined_y_probs.pickle
probs\combined_class_report.pickle
figures\logistic_combined*
```

## 11. 结果报告建议

最终实验报告建议至少包含：

1. 数据统计：受试者数、epoch 数、阳性/阴性比例。
2. Split 统计：`pretrain/train/valid/test` 的受试者数和样本数。
3. 预训练设置：四模态、`leave_one_out`、batch size、epoch、学习率。
4. 下游设置：冻结 embedding、Logistic Regression、`class_weight="balanced"`。
5. 主结果：combined 四分支在 test set 上的 AUROC、AUPRC、F1、Recall。
6. 消融结果：单独使用 `respiratory`、`sleep_stages`、`ekg`、`eeg_stft` 的性能。
7. 错误分析：假阳性、假阴性样本中的事件时长分布和睡眠分期分布。

## 12. 关键注意事项

- 原项目的 `sleep_stages` 名称实际代表脑活动/睡眠分期相关输入通道，不是标签本身。
- `eeg_stft` 与 `sleep_stages` 使用同一批 EEG/EOG 通道，但输入表示不同：前者是频域，后者是时域。
- 下游任务标签不再是睡眠五分类，而是 `Normal / Apnea_Hypopnea` 二分类。
- 由于 `eeg_stft` 输入通道数为 645，首层卷积参数量会增加，但仍远小于整体训练成本。
- 对比学习 batch 内负样本数受 batch size 影响；batch size 太小会影响 leave-one-out 对齐质量。
- valid split 应用于调参或阈值选择，test split 只用于最终报告。
- 如果类别严重不平衡，应同时报告 AUPRC 和 recall，不应只报告 accuracy。
