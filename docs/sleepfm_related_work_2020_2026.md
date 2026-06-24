# SleepFM 项目 Related Work 调研（2020-2026）

更新时间：2026-06-11  
适用项目：SleepFM 三模态 PSG 表示学习、CinC 2018 睡眠呼吸暂停/低通气检测、EEG-STFT 频域分支、融合头与 label efficiency 实验。

## 1. 总体脉络与项目定位

近年来睡眠 AI 研究大致经历了三条主线。第一条是自动睡眠分期，从单通道 EEG 的 CNN/RNN 模型发展到 U-Net、Transformer、可解释 ViT 和跨数据集迁移模型。第二条是少标签与自监督学习，核心动机是睡眠分期和呼吸事件标注成本高、不同技师一致性有限，因此利用无标签 PSG/EEG 预训练来提升 label efficiency。第三条是多模态 PSG foundation model，把 EEG/EOG/EMG、ECG、呼吸、血氧等信号放在同一表示空间中学习，进一步服务于睡眠分期、睡眠呼吸暂停、年龄/性别和疾病风险预测等任务。

你的项目与这些方向的交集很清楚：它不是单一睡眠分期模型，而是在 SleepFM 的 BAS/ECG/Respiratory 三模态对比学习框架上，面向 CinC 2018 PSG 数据构造 apnea/hypopnea 二分类任务，并进一步比较 frozen SleepFM embedding + logistic regression、MLP gated fusion head、端到端 supervised raw-signal baseline 在少标签场景下的表现。新增 EEG-STFT 分支则把脑活动信号的频域信息作为额外视角，与原始时域 BAS 分支形成互补。

因此，related work 写作时应避免泛泛讨论“AI 睡眠医学”，而应围绕以下问题组织：

- 大规模 PSG 多模态自监督能否学到跨任务通用 sleep representation？
- label-efficient sleep staging / apnea detection 中，frozen embedding 是否优于端到端监督训练？
- BAS、ECG、Respiratory、SpO2、EOG/EMG 等多模态怎样融合，缺失/噪声模态如何处理？
- EEG 的时频表示是否能补充原始时域波形表示？
- 当前项目相对已有工作的新意在于三模态 PSG 表示、CinC apnea/hypopnea 标签、STFT 分支、冻结表示评估、MLP gated fusion 和 subject-level label efficiency 设计。

## 2. 分类综述

### 2.1 睡眠 PSG Foundation Model 与多模态自监督表示学习

SleepFM 是最直接的上游工作。ICML 2024 版本提出用 BAS、ECG 和 respiratory 三类 PSG 模态做 contrastive learning，并比较 pairwise 与 leave-one-out 对比目标；Nature Medicine 2026 扩展到更大规模、多队列、通道异构的 PSG foundation model，并把任务从睡眠分期和 SDB 扩展到疾病风险预测。Stanford Sleep Bench、Hypnos、PedSleepMAE、BiTimeCrossNet、SleepJEPA 等工作进一步说明睡眠 foundation model 正在从“单任务预训练”转向“跨模态、跨数据集、跨疾病任务”的统一表示学习。

你的项目可将 SleepFM 作为方法基座，但应强调当前实验是在公开 CinC 2018 数据上对 SleepFM 思路做任务化验证：使用 subject-level split，构造 apnea/hypopnea 标签，并系统比较 frozen embedding、神经融合头和 raw-signal supervised baseline 的少标签表现。这比单纯复现 SleepFM 更贴近公开数据可复验和 downstream label efficiency。

### 2.2 睡眠分期的自监督与少标签学习

Eldele et al.、ContraWR、Jiang et al.、NeuroNet、Multi-View SSL 和 wearable EEG 系统评估等工作均表明，自监督预训练在标注比例很低时通常优于从头监督训练。它们多数集中在 EEG 睡眠分期，常用对比学习、masked modeling、position prediction 或多视角一致性作为 pretext task。Apple 的 position prediction transformer 与 2025 wearable EEG benchmark 也强调：只预训练局部 encoder 不一定足够，预训练目标是否覆盖时间上下文，会影响少标签迁移。

你的 label efficiency 实验可以放在这一脉络下，但区别在于：你的少标签实验不是只比较 EEG sleep staging，而是同时覆盖 apnea/hypopnea detection 与 sleep staging，并比较 logistic、MLP gated fusion、supervised raw-signal 三类头部/训练范式。这个设计能回答 frozen tri-modal SleepFM embedding 是否在低标签受试者比例下仍保留可线性/非线性解码的信息。

### 2.3 监督式自动睡眠分期基线

TinySleepNet、U-Sleep、RobustSleepNet、SleepTransformer、SleepXViT、FlexSleepTransformer 等监督模型代表了自动睡眠分期从轻量单通道 CNN/RNN 到大规模跨队列模型、Transformer 和可解释视觉表示的发展。U-Sleep 和 RobustSleepNet尤其强调跨 PSG 协议与临床队列泛化；SleepTransformer 和 SleepXViT 则强调 temporal context、uncertainty 和 interpretability。

这些工作为你的 supervised_training baseline 提供背景：端到端监督模型可以取得很强性能，但通常依赖足够标注和特定输入设定。你的实验若显示 frozen SleepFM embedding 在少标签比例下优于 supervised raw-signal model，就能呼应这些工作中“监督模型数据饥渴”和跨队列泛化难的问题。

### 2.4 多模态 PSG 融合、缺失模态与跨模态对齐

PSG 天然是多模态数据，但真实场景中通道数量、采样率、噪声和缺失情况差异很大。SleepSMC、Fayyaz et al. 的 missing/noisy modality apnea detection、PedSleepMAE 的 channel imputation、MSF-SleepNet、MSDC-SSNet、MFSleepNet 等工作分别从监督对比协调、缺失模态鲁棒性、重建预训练、multi-stream fusion、EEG/EOG 交互和多尺度时频融合等角度处理多模态问题。

你的 MLP gated fusion head 可以定位为 frozen representation 层面的轻量融合：它不重新训练大编码器，而是在已经对齐的三模态 embedding 上学习样本级模态权重。这与 SleepFM 的 leave-one-out 对齐相配合，也与缺失/噪声模态研究中的“不同模态可靠性不同”相呼应。

### 2.5 睡眠呼吸暂停/低通气与 SDB 自动检测

SDB 检测相关工作大致分为三类：第一类用完整 PSG 或多模态信号做 apnea/hypopnea event detection；第二类用 ECG、SpO2、呼吸带、鼻气流等少通道信号做低成本筛查；第三类直接估计 AHI 或严重程度。OxiNet 用单通道血氧在多数据库上估计 AHI，Fayyaz et al. 处理缺失/噪声多模态，Yook et al. 关注 apnea-hypopnea event 级检测和临床严重程度，Serrano Alarcon et al. 关注 portable monitor 和可解释性。

你的项目的 apnea/hypopnea 标签定义为 30 秒 epoch 内阳性事件累计重叠时间达到阈值，而不是直接输出整夜 AHI 或逐秒事件边界。写作时应明确这是 SleepFM embedding 的 epoch-level downstream binary classification 任务，目标是验证多模态表示是否包含呼吸事件信息，而不是替代完整临床 AHI pipeline。

### 2.6 EEG 频域/时频表示、STFT 与 Spectrogram 方法

EEG 睡眠分期和 apnea 研究长期使用频带能量、spectrogram、STFT、wavelet 或 time-frequency image。近期工作把这些表示输入 CNN、Transformer 或 ViT，例如 SleepInceptionNet、MSDC-SSNet、SleepXViT、STDA-Net、SleepConFormer 和 unified time-frequency model。这些方法的共同动机是：睡眠阶段和异常呼吸相关脑电反应往往体现在 delta/theta/alpha/sigma 等频段变化中，频域表示可增强原始时域模型难以捕捉的稳定模式。

你的 `eeg_stft` 分支正好可以用这类文献支撑：它与原 `sleep_stages` 分支使用相同 EEG/EOG 通道，但表示从原始时域 `[5, 7680]` 变成 STFT 幅值谱展平后的 `[645, 59]`。如果该分支带来增益，可解释为频域补充；如果没有增益，也可讨论 STFT 与时域 BAS 分支的信息冗余、输入维度增加和小数据过拟合风险。

### 2.7 医学/生理时间序列对比学习与 ECG/PPG Foundation Model 背景

CLOCS、BENDR、TF-C、医学时间序列对比学习综述、ECG foundation model、DeepECG-SSL 和 AnyPPG 等工作说明，自监督/对比学习已在 ECG、EEG、PPG 和可穿戴生理信号中形成较成熟范式。它们常利用时间邻近、导联视角、患者一致性、时频一致性或跨模态对齐来构造正负样本。

这类文献可以作为 SleepFM 的方法学背景：你的项目中的多模态 PSG 对齐并不是孤立想法，而是生理时间序列 SSL 向睡眠 PSG 场景的自然扩展。与 ECG/PPG foundation model 相比，SleepFM 难点在于 PSG 模态更多、通道异构、睡眠状态具有强 overnight temporal context，并且 downstream 任务同时涉及脑活动、心血管和呼吸系统。

## 3. 建议重点引用（20-30 篇）

优先作为 Related Work 主引用的文献如下：

1. SleepFM ICML 2024
2. SleepFM Nature Medicine 2026
3. Stanford Sleep Bench 2025
4. Hypnos 2026
5. PedSleepMAE 2024
6. U-Sleep 2021
7. RobustSleepNet 2021
8. SleepTransformer 2022
9. SleepXViT 2025
10. Eldele et al. 2023 label-efficient SSL benchmark
11. ContraWR 2023
12. Jiang et al. 2021 contrastive EEG sleep staging
13. Multi-View SSL 2025
14. SleepSMC 2025
15. Fayyaz et al. 2024 missing/noisy modality apnea detection
16. OxiNet 2023
17. Yook et al. 2024 apnea-hypopnea event detection
18. Serrano Alarcon et al. 2023 explainable OSA event detection
19. Huttunen et al. simultaneous sleep staging and respiratory events
20. MSDC-SSNet 2024
21. SleepInceptionNet 2023
22. CLOCS 2021
23. BENDR 2021
24. TF-C 2022
25. DeepECG-SSL / ECG foundation model 2026
26. AnyPPG 2025

## 4. Annotated Bibliography

> 字段说明：`是否适合作为重点引用` 中，“是”表示建议进入主 Related Work 正文；“可选”表示适合作为补充或表格引用。

| 类别 | 年份 | 标题 | 链接/DOI | 模态/数据集 | 方法 | 主要结论 | 与你项目的关系 | 是否适合作为重点引用 |
| --- | ---: | --- | --- | --- | --- | --- | --- | --- |
| 睡眠 PSG foundation model 与多模态自监督表示学习 | 2024 | SleepFM: Multi-modal Representation Learning for Sleep Across Brain Activity, ECG and Respiratory Signals | [arXiv](https://arxiv.org/abs/2405.17766) | BAS/ECG/Respiratory，大规模 Stanford PSG | 多编码器对比学习，pairwise vs leave-one-out | 多模态 embedding 在睡眠分期和 SDB 上优于端到端 CNN，并能跨模态检索 | 你的项目直接基于该框架，必须作为核心上游工作 | 是 |
| 睡眠 PSG foundation model 与多模态自监督表示学习 | 2026 | A multimodal sleep foundation model for disease prediction | [Nature Medicine](https://www.nature.com/articles/s41591-025-04133-4) | 多队列 PSG，65k+ 受试者，585k+ 小时 | 通道异构 PSG foundation model，LOO-CL，疾病风险预测 | SleepFM 扩展到疾病预测和更复杂通道配置，强调 scalable、label-efficient sleep representation | 支撑 SleepFM 系列工作的最新大规模版本，也可用于讨论未来扩展 | 是 |
| 睡眠 PSG foundation model 与多模态自监督表示学习 | 2025 | Stanford Sleep Bench: Evaluating Polysomnography Pre-training Methods for Sleep Foundation Models | [arXiv](https://arxiv.org/abs/2512.09591) | Stanford Sleep Bench，多任务 PSG | 系统比较 PSG 自监督预训练方法 | 提供 sleep foundation model 的标准化 benchmark，发现不同任务对预训练目标敏感 | 可支撑“需要公开 benchmark 与系统评估”的论点 | 是 |
| 睡眠 PSG foundation model 与多模态自监督表示学习 | 2026 | Next-Token Prediction Learns Generalisable Representations of Sleep Physiology (Hypnos) | [arXiv HTML](https://arxiv.org/html/2606.09605v1) | 9 个公开 PSG 数据集，8 类传感模态 | RVQ tokenization + autoregressive Transformer next-token prediction | 将睡眠 PSG foundation model 从对比学习扩展到 token prediction | 可与 SleepFM 的 contrastive learning 形成方法对照 | 是 |
| 睡眠 PSG foundation model 与多模态自监督表示学习 | 2026 | BiTimeCrossNet: Time-Aware Self-Supervised Learning for Pediatric Sleep | [arXiv](https://arxiv.org/html/2602.02769v1) | 儿科 PSG，多模态 | Masked autoencoding + contrastive + 时间位置建模 | 强调 overnight temporal position 对 pediatric sleep representation 的价值 | 支撑你对 30 秒 epoch 与整夜上下文局限的讨论 | 可选 |
| 睡眠 PSG foundation model 与多模态自监督表示学习 | 2024 | PedSleepMAE: Generative Model for Multimodal Pediatric Sleep Signals | [arXiv](https://arxiv.org/abs/2411.00718) / [OpenReview](https://openreview.net/forum?id=hb9baLZFsx) | 儿科 PSG，EEG/呼吸/EOG/EMG | 多模态 masked autoencoder | 预训练模型可用于睡眠分期、apnea/hypopnea、arousal 和缺失通道重建 | 与你的 apnea downstream 和多模态缺失/重建讨论高度相关 | 是 |
| 睡眠 PSG foundation model 与多模态自监督表示学习 | 2026 | SleepJEPA: Learning the latent world of sleep with at-home sleep data to estimate disease risk | [medRxiv](https://www.medrxiv.org/content/10.64898/2026.03.20.26348834v3) | 居家睡眠数据 | JEPA 风格 latent prediction | 用非重建式 latent prediction 学习睡眠表示并预测疾病风险 | 可作为 2026 foundation model 趋势补充 | 可选 |
| 睡眠 PSG foundation model 与多模态自监督表示学习 | 2025 | Toward Foundational Model for Sleep Analysis Using a Multimodal Hybrid Self-Supervised Learning Framework | [arXiv HTML](https://arxiv.org/html/2502.17481v1) | 多模态睡眠生理信号 | Hybrid SSL，SynthSleepNet/NeuroNet 系列 | 探索单通道到多模态睡眠 foundation model 的过渡 | 可补充 SleepFM 之外的 sleep FM 路线 | 可选 |
| 睡眠分期的自监督/少标签学习 | 2023 | Self-Supervised Learning for Label-Efficient Sleep Stage Classification: A Comprehensive Evaluation | [PubMed](https://pubmed.ncbi.nlm.nih.gov/37022869/) / [GitHub](https://github.com/emadeldeen24/eval_ssl_ssc) | Sleep-EDF、MASS、ISRUC 等 EEG 睡眠分期 | 系统比较多种 SSL 方法 | 少量标签微调即可接近全标签监督训练 | 你的 label efficiency 实验最直接的方法学参照 | 是 |
| 睡眠分期的自监督/少标签学习 | 2023 | Self-Supervised Electroencephalogram Representation Learning for Automatic Sleep Staging (ContraWR) | [JMIR AI](https://ai.jmir.org/2023/1/e46769/) | 3 个 EEG 数据集 | Contrast with the World Representation | 低标签场景下优于监督训练和多种 SSL baseline | 支撑 frozen representation 在少标签睡眠分期中的价值 | 是 |
| 睡眠分期的自监督/少标签学习 | 2021 | Self-supervised Contrastive Learning for EEG-based Sleep Staging | [arXiv](https://arxiv.org/abs/2109.07839) | Sleep-EDF EEG | 变换匹配式 contrastive pretext task | 证明 EEG sleep staging 中 SSL 可提升有限标签泛化 | 早期 EEG sleep SSL 代表，可作为背景引用 | 是 |
| 睡眠分期的自监督/少标签学习 | 2025 | A Systematic Evaluation of Self-Supervised Learning for Label-Efficient Sleep Staging with Wearable EEG | [arXiv HTML](https://arxiv.org/html/2510.07960v3) | Wearable EEG，BOAS/HOGAR | 多 SSL 范式系统评估 | 5%-10% 标签可达到临床级准确率，SSL 对家用 EEG 有价值 | 支撑 subject-level label fraction 设置和少标签曲线 | 是 |
| 睡眠分期的自监督/少标签学习 | 2025 | Multi-View Self-Supervised Learning Enhances Automatic Sleep Staging From EEG Signals | [ResearchGate summary](https://www.researchgate.net/publication/390810591_Multi-View_Self-Supervised_Learning_Enhances_Automatic_Sleep_Staging_from_EEG_Signals) / DOI: 10.1109/TBME.2025.3561228 | EEG | temporal view + spectral view SSL | 多视角 SSL 只用少量标签可接近全标签监督 | 与你的 STFT 分支和 label efficiency 同时相关 | 是 |
| 睡眠分期的自监督/少标签学习 | 2024 | Label-Efficient Sleep Staging Using Transformers Pretrained with Position Prediction | [Apple ML](https://machinelearning.apple.com/research/label-efficient-sleep-staging) | EEG 睡眠分期 | Transformer + position prediction pretraining | 强调同时预训练 feature 与 temporal encoder | 可支撑“时间上下文预训练”重要性 | 可选 |
| 睡眠分期的自监督/少标签学习 | 2024 | NeuroNet: A Novel Hybrid Self-Supervised Learning Framework for Sleep Stage Classification Using Single-Channel EEG | [arXiv](https://arxiv.org/abs/2404.17585) | 单通道 EEG | Hybrid SSL | 在多个公开 PSG 数据集上提升 sleep staging | 可作为 EEG 单模态 SSL 对照 | 可选 |
| 睡眠分期的自监督/少标签学习 | 2022 | Self-Supervised Learning with Attention-based Latent Signal Augmentation for Sleep Stage Classification | [IJCAI](https://www.ijcai.org/proceedings/2022/537) | EEG 睡眠分期 | Attention-based latent augmentation SSL | 在有限标签下提升睡眠分期性能 | 可补充 SSL augmentation 路线 | 可选 |
| 睡眠分期的自监督/少标签学习 | 2023 | PSNSleep: a self-supervised learning method for sleep staging based on Siamese networks | [Frontiers](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2023.1167723/full) | EEG 睡眠分期 | Siamese network，正样本构造 | 不依赖大量负样本也能学习有效表示 | 可与 SleepFM batch negative 对比学习形成方法对照 | 可选 |
| 睡眠分期的自监督/少标签学习 | 2020 | CoSleep: A Multi-View Representation Learning Framework for Self-Supervised Learning in Sleep | [Semantic Scholar](https://www.semanticscholar.org/paper/CoSleep%3A-A-Multi-View-Representation-Learning-for-Ye-Xiao/9b6b36afe211ed760f94eef20356ba0cc4916012) | 睡眠时间序列 | 多视角自监督表示学习 | 利用不同视角的一致性学习 sleep representation | 可作为多视角 SSL 早期背景 | 可选 |
| 睡眠分期的自监督/少标签学习 | 2026 | SleepAC: Less Dependency on Manual Annotations, More Reliable Sampling for Automatic Sleep Staging | [PDF](https://cetinkayakoc.net/docs/j101.pdf) | EEG sleep staging | 主动/可靠采样与少标注学习 | 关注减少人工标注依赖 | 可作为 label efficiency 的近期补充 | 可选 |
| 监督式自动睡眠分期基线 | 2021 | U-Sleep: resilient high-frequency sleep staging | [npj Digital Medicine](https://www.nature.com/articles/s41746-021-00440-5) | 多队列 PSG，EEG/EOG | U-Net 式全卷积睡眠分期 | 跨 16 个临床研究训练评估，强调跨协议鲁棒性 | 是监督 sleep staging 强基线，适合对照 SleepFM | 是 |
| 监督式自动睡眠分期基线 | 2020 | TinySleepNet: An Efficient Deep Learning Model for Sleep Stage Scoring based on Raw Single-Channel EEG | [PubMed](https://pubmed.ncbi.nlm.nih.gov/33018069/) | 单通道 EEG | 轻量 CNN/RNN | 在小模型条件下实现较好睡眠分期 | 可作为 supervised raw-signal baseline 背景 | 可选 |
| 监督式自动睡眠分期基线 | 2021 | RobustSleepNet: Transfer Learning for Automated Sleep Staging at Scale | [PubMed](https://pubmed.ncbi.nlm.nih.gov/34288872/) | 多 PSG 数据集 | 迁移学习，跨 montage sleep staging | 可在新研究和不同 montage 下泛化 | 支撑跨数据集/跨通道泛化讨论 | 是 |
| 监督式自动睡眠分期基线 | 2022 | SleepTransformer: Automatic Sleep Staging With Interpretability and Uncertainty Quantification | [PubMed](https://pubmed.ncbi.nlm.nih.gov/35100107/) | EEG sleep staging | Transformer sequence-to-sequence | 提供 epoch 与序列级解释和不确定性估计 | 可作为 temporal context 和可解释性代表 | 是 |
| 监督式自动睡眠分期基线 | 2022 | Automatic Sleep Staging of EEG Signals: Recent Development, Challenges, and Future Directions | [arXiv](https://arxiv.org/abs/2111.08446) / DOI: 10.1088/1361-6579/ac6049 | EEG sleep staging | 综述 | 总结自动睡眠分期的模型、数据和挑战 | Related Work 背景综述引用 | 可选 |
| 监督式自动睡眠分期基线 | 2025 | Explainable vision transformer for automatic visual sleep staging on multimodal PSG signals (SleepXViT) | [npj Digital Medicine](https://www.nature.com/articles/s41746-024-01378-0) | 多模态 PSG 转图像 | Intra/inter-epoch ViT + 可解释热图 | 将 PSG 波形图像化并用 ViT 学习可解释 sleep staging | 与你的 STFT/图像化频域路线有交集 | 是 |
| 监督式自动睡眠分期基线 | 2024 | FlexSleepTransformer: a transformer-based sleep staging model | [Scientific Reports](https://www.nature.com/articles/s41598-024-76197-0) | EEG/EOG 等 | Flexible Transformer sleep staging | 关注不同输入配置下的 Transformer 泛化 | 可补充 Transformer baseline | 可选 |
| 监督式自动睡眠分期基线 | 2024 | ZleepAnlystNet: a novel deep learning model for automatic sleep stage scoring | [Scientific Reports](https://www.nature.com/articles/s41598-024-60796-y) | EEG sleep staging | 深度睡眠分期网络 | 提供近期监督睡眠分期模型结果 | 可作为近期 baseline 补充 | 可选 |
| 监督式自动睡眠分期基线 | 2023 | Deep learning-based sleep stage classification with cardiorespiratory and body movement activities | [Scientific Reports](https://www.nature.com/articles/s41598-023-45020-7) | 心肺与体动信号 | 少生理参数监督模型 | 用较少通道进行睡眠分期 | 与非 EEG/多模态低成本睡眠评估相关 | 可选 |
| 监督式自动睡眠分期基线 | 2017 | DeepSleepNet: A Model for Automatic Sleep Stage Scoring Based on Raw Single-Channel EEG | DOI: [10.1109/TNSRE.2017.2721116](https://doi.org/10.1109/TNSRE.2017.2721116) | 单通道 EEG | CNN + BiLSTM | 经典 raw EEG sleep staging 模型 | 虽早于 2020，但可作为经典背景简述 | 可选 |
| 多模态 PSG 融合、缺失模态与跨模态对齐 | 2025 | SleepSMC: Ubiquitous Sleep Staging via Supervised Multimodal Coordination | [ICLR](https://proceedings.iclr.cc/paper_files/paper/2025/hash/3ca317b75ddc9dda494185926ee1c025-Abstract-Conference.html) | ISRUC、MASS、Sleep-EDF，多模态 | 监督多模态协调，对比学习，模态可靠性权重 | 多模态训练提升单模态测试性能 | 与你的 gated fusion 和模态互补性分析直接相关 | 是 |
| 多模态 PSG 融合、缺失模态与跨模态对齐 | 2024 | Multimodal Sleep Apnea Detection with Missing or Noisy Modalities | [arXiv](https://arxiv.org/abs/2402.17788) | ECG/EEG/EOG/SpO2/CO2/Respiratory | 缺失/噪声模态鲁棒 apnea detection | 任意模态组合下保持较高 AUROC | 支撑真实 PSG 通道缺失和模态可靠性讨论 | 是 |
| 多模态 PSG 融合、缺失模态与跨模态对齐 | 2022 | A Comparison of Signal Combinations for Deep Learning-Based Simultaneous Sleep Staging and Respiratory Event Detection | [PubMed](https://pubmed.ncbi.nlm.nih.gov/36441886/) | PSG、脉搏血氧等 | 同时分割 sleep stage 与 respiratory events | 比较不同信号组合对 AHI 和事件检测的影响 | 与你的 sleep staging + apnea 双任务背景相关 | 可选 |
| 多模态 PSG 融合、缺失模态与跨模态对齐 | 2025 | Towards interpretable sleep stage classification with a multi-stream fusion network (MSF-SleepNet) | [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC11998347/) | 多通道 PSG | 多流融合 + 可解释性 | 强调不同通道流的融合和解释 | 可作为 MLP/gated fusion 的近邻背景 | 可选 |
| 多模态 PSG 融合、缺失模态与跨模态对齐 | 2024 | Multimodal sleep staging network based on obstructive sleep apnea (MSDC-SSNet) | [Frontiers](https://www.frontiersin.org/journals/computational-neuroscience/articles/10.3389/fncom.2024.1505746/full) | EEG/EOG，OSA 数据 | 多尺度空洞卷积 + Transformer + 时频表示 | 面向 OSA 人群进行睡眠分期 | 同时关联 OSA、时频表示和多模态 sleep staging | 是 |
| 多模态 PSG 融合、缺失模态与跨模态对齐 | 2026 | MFSleepNet: An Interactive Multimodal Fusion Framework for Automatic Sleep Staging | [MDPI Sensors](https://www.mdpi.com/1424-8220/26/10/3085) | EEG/EOG | 交互式多模态融合 | 显式建模 EEG 与 EOG 交互 | 可补充多模态融合模型 | 可选 |
| 多模态 PSG 融合、缺失模态与跨模态对齐 | 2025 | Sleep Stage Classification using Multimodal Embedding Fusion | [arXiv](https://arxiv.org/abs/2506.06912) | EOG + pressure-sensitive mat | 预训练多模态 embedding fusion | 探索用通用多模态 embedding 融合低侵入传感器 | 与你的 frozen embedding + fusion head 思路相近 | 可选 |
| 多模态 PSG 融合、缺失模态与跨模态对齐 | 2025 | NAP: Attention-Based Late Fusion for Automatic Sleep Staging | [PDF](https://multimodal-rep-learning-for-health.github.io/papers/10_NAP_Attention_Based_Late_Fu.pdf) | PSG 多模态 | late fusion attention | 用注意力融合多个输入子集 | 可作为 gated fusion 的技术背景 | 可选 |
| 多模态 PSG 融合、缺失模态与跨模态对齐 | 2025 | A Multimodal Signal Fusion and Heterogeneous Graph Neural Network for Sleep Staging | [ACM](https://dl.acm.org/doi/10.1145/3745034.3745053) | 多模态 PSG | 异构图神经网络融合 | 建模跨系统多模态生理耦合 | 可作为复杂融合方法对照 | 可选 |
| 睡眠呼吸暂停/低通气与 SDB 自动检测 | 2018 | PhysioNet/Computing in Cardiology Challenge 2018 | [PhysioNet](https://physionet.org/content/challenge-2018/1.0.0/) | CinC 2018 PSG，1985 subjects | 数据集与 arousal/respiratory event annotations | 提供 994 training + 989 hidden test subjects，多 PSG 通道 | 你的公开数据源与 apnea/hypopnea 标签来源 | 是 |
| 睡眠呼吸暂停/低通气与 SDB 自动检测 | 2021 | You Snooze, You Win: The PhysioNet/Computing in Cardiology Challenge 2018 | [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC8596964/) | CinC 2018 PSG | Challenge overview | 总结 arousal detection challenge 数据与任务 | 支撑 CinC 数据描述和 subject-level split 背景 | 可选 |
| 睡眠呼吸暂停/低通气与 SDB 自动检测 | 2023 | Deep learning for obstructive sleep apnea diagnosis based on single channel oximetry (OxiNet) | [Nature Communications](https://www.nature.com/articles/s41467-023-40604-3) | SpO2，12,923 PSG recordings | 单通道血氧深度模型估计 AHI | 多数据库外部验证，展示低成本 OSA 诊断潜力 | 与你的多模态 PSG apnea embedding 形成少通道 vs 多模态对照 | 是 |
| 睡眠呼吸暂停/低通气与 SDB 自动检测 | 2024 | Deep learning of sleep apnea-hypopnea events for accurate classification of OSA and clinical severity | [PubMed](https://pubmed.ncbi.nlm.nih.gov/38232604/) / DOI: [10.1016/j.sleep.2024.01.015](https://doi.org/10.1016/j.sleep.2024.01.015) | PSG apnea-hypopnea events | 深度事件检测与严重程度分类 | 自动检测 apnea/hypopnea events 并支持 OSA severity | 与你的 apnea/hypopnea epoch 标签最直接相关 | 是 |
| 睡眠呼吸暂停/低通气与 SDB 自动检测 | 2023 | Obstructive sleep apnea event detection using explainable deep learning models for a portable monitor | [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC10375719/) | Portable monitor/PSG-derived signals | 可解释深度学习，Grad-CAM 等 | 关注事件检测和可解释性 | 可用于讨论 apnea detection 的临床解释需求 | 是 |
| 睡眠呼吸暂停/低通气与 SDB 自动检测 | 2025 | Deep Learning for Obstructive Sleep Apnea Detection and Severity Assessment: A Multimodal Signals Fusion Multiscale Transformer Model | [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC11720996/) | ECG + SpO2 | 多模态 fusion + multiscale Transformer | 用 ECG/SpO2 进行 OSA 检测和严重程度评估 | 与你的 ECG/respiratory/SpO2 多模态思路相关 | 可选 |
| 睡眠呼吸暂停/低通气与 SDB 自动检测 | 2025 | Multimodal apnea detection: CNN and STFT analysis of EEG, ECG, and nasal signals | [PubMed](https://pubmed.ncbi.nlm.nih.gov/40483671/) | EEG/ECG/nasal airflow | STFT spectrogram + CNN | 用多信号 STFT 区分 apnea subtype | 与你的 EEG-STFT + apnea 任务高度相关 | 是 |
| 睡眠呼吸暂停/低通气与 SDB 自动检测 | 2022 | A Deep Learning Framework for Automatic Sleep Apnea Detection Based on 1D/2D CNN | [MDPI Life](https://www.mdpi.com/2075-1729/12/10/1509) | ECG | EMD + 1D/2D CNN | 从 ECG 检测 apnea/normal event | 可作为单模态 ECG apnea baseline | 可选 |
| 睡眠呼吸暂停/低通气与 SDB 自动检测 | 2023 | Prediction of Sleep Apnea Events Using a CNN-Transformer Architecture | [MDPI Bioengineering](https://www.mdpi.com/2306-5354/10/7/746) | Piezoelectric breathing vibration | CNN-Transformer | 预测睡眠呼吸暂停事件 | 支撑 Transformer 在 apnea event prediction 中的应用 | 可选 |
| 睡眠呼吸暂停/低通气与 SDB 自动检测 | 2021 | Automated Scoring of Respiratory Events in Sleep With a Single Effort Belt and Deep Neural Networks | [ResearchGate summary](https://www.researchgate.net/publication/357192303_Automated_Scoring_of_Respiratory_Events_in_Sleep_With_a_Single_Effort_Belt_and_Deep_Neural_Networks) | 呼吸努力带 | 深度神经网络 respiratory event scoring | 探索单呼吸带自动评分 | 可作为 respiratory-only 低成本背景 | 可选 |
| 睡眠呼吸暂停/低通气与 SDB 自动检测 | 2024 | ECG-based Deep Convolutional Recurrent Network with Attention for Sleep Apnea Detection | [CinC PDF](https://cinc.org/archives/2024/pdf/CinC2024-109.pdf) | ECG | CNN/RNN + attention | 用 ECG 进行 apnea 检测 | 与你的 EKG 分支对照 | 可选 |
| 睡眠呼吸暂停/低通气与 SDB 自动检测 | 2026 | Transformer-based deep learning approach for obstructive sleep apnea detection | [Frontiers](https://www.frontiersin.org/journals/artificial-intelligence/articles/10.3389/frai.2026.1727091/full) | ECG 等 | Transformer + 1D CNN | 汇总并推进 ECG-based OSA 检测 | 可作为最新 OSA Transformer 背景 | 可选 |
| EEG 频域/时频表示、STFT 与 Spectrogram 方法 | 2023 | Automated Sleep Stages Classification Using Convolutional Neural Networks and Time-Frequency Features (SleepInceptionNet) | [JMIR](https://www.jmir.org/2023/1/e40211/) | EEG time-frequency | CNN + time-frequency features | 时频 EEG 特征优于 raw EEG 设置 | 直接支撑你的 EEG-STFT 分支动机 | 是 |
| EEG 频域/时频表示、STFT 与 Spectrogram 方法 | 2024 | Multimodal sleep staging network based on obstructive sleep apnea (MSDC-SSNet) | [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC11688327/) | EEG/EOG time-frequency | 多尺度卷积 + Transformer | 以时频表示捕获 OSA 人群 sleep stage 转换 | 支撑 OSA 场景下时频 EEG/EOG 的必要性 | 可选 |
| EEG 频域/时频表示、STFT 与 Spectrogram 方法 | 2025 | Explainable vision transformer for automatic visual sleep staging on multimodal PSG signals | [npj Digital Medicine](https://www.nature.com/articles/s41746-024-01378-0) | PSG waveform images | ViT on visualized PSG | 把 PSG 波形视觉化，提供可解释 heatmap | 可作为“把时间序列转成二维/图像表示”的强例子 | 可选 |
| EEG 频域/时频表示、STFT 与 Spectrogram 方法 | 2026 | STDA-Net: Spectrogram-Based Domain Adaptation for Cross-Dataset Sleep Stage Classification | [arXiv PDF](https://arxiv.org/pdf/2605.06736) | EEG spectrogram | CNN + BiLSTM + domain adaptation | 以 2D spectrogram 提升跨数据集泛化 | 支撑 STFT 表示的 domain shift 讨论 | 可选 |
| EEG 频域/时频表示、STFT 与 Spectrogram 方法 | 2025 | SleepConFormer: Contrastive Temporal Modeling of Sleep with Lightweight CNN-Transformer Architecture | [SSRN](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=5382280) | EEG spectrogram | Triple-lane CNN + supervised contrastive + Transformer | 用频谱图和对比学习提取可分特征 | 与 STFT + contrastive/fusion 思路相近 | 可选 |
| EEG 频域/时频表示、STFT 与 Spectrogram 方法 | 2026 | A unified time-frequency foundation model for sleep decoding | [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC12858790/) | EEG/time-frequency | time-frequency foundation model | 用统一时频建模服务 sleep decoding | 可作为频域 foundation model 趋势补充 | 可选 |
| EEG 频域/时频表示、STFT 与 Spectrogram 方法 | 2025 | Classification of sleep apnea syndrome using spectrograms | [PeerJ PDF](https://peerj.com/articles/cs-2718.pdf) | ECG/EEG spectrogram 等 | Spectrogram + deep learning | 用频谱图进行 sleep apnea syndrome 分类 | 与 STFT apnea detection 直接相关 | 可选 |
| EEG 频域/时频表示、STFT 与 Spectrogram 方法 | 2022 | EEGSNet: Sleep stage classification using EEG spectrograms | DOI: [10.1016/j.bspc.2022.103486](https://doi.org/10.1016/j.bspc.2022.103486) | EEG spectrogram | CNN + BiLSTM | 结合 spectrogram 特征与相邻 epoch 转换 | 可支撑频域特征和 temporal transition 的结合 | 可选 |
| 医学/生理时间序列对比学习与 ECG/PPG foundation model 背景 | 2021 | CLOCS: Contrastive Learning of Cardiac Signals Across Space, Time, and Patients | [PMLR](https://proceedings.mlr.press/v139/kiyasseh21a.html) | ECG | 空间/时间/患者维度 contrastive learning | 少标签下提升 ECG downstream 泛化 | SleepFM 多模态对比学习的重要 ECG 背景 | 是 |
| 医学/生理时间序列对比学习与 ECG/PPG foundation model 背景 | 2021 | BENDR: Using Transformers and a Contrastive Self-Supervised Learning Task to Learn From Massive Amounts of EEG Data | [Frontiers](https://www.frontiersin.org/articles/10.3389/fnhum.2021.653659/full) | EEG | Transformer + contrastive SSL | 大规模 EEG 预训练可迁移到下游任务 | 支撑 EEG foundation/SSL 背景 | 是 |
| 医学/生理时间序列对比学习与 ECG/PPG foundation model 背景 | 2022 | Self-supervised contrastive pre-training for time series via time-frequency consistency (TF-C) | [arXiv](https://arxiv.org/abs/2206.08496) | 通用时间序列 | 时域/频域一致性对比学习 | 用 time-frequency consistency 学习稳健表示 | 与你的 STFT 分支和对比学习有方法学关联 | 是 |
| 医学/生理时间序列对比学习与 ECG/PPG foundation model 背景 | 2023 | Self-Supervised Contrastive Learning for Medical Time Series: A Systematic Review | [MDPI Sensors](https://www.mdpi.com/1424-8220/23/9/4221) | 医学时间序列 | 系统综述 | 总结 medical time series CL 的增强、encoder、loss 和评估 | 作为方法背景综述引用 | 可选 |
| 医学/生理时间序列对比学习与 ECG/PPG foundation model 背景 | 2024 | Foundation Models for ECG: Leveraging Hybrid Self-Supervised Learning for Advanced Cardiac Diagnostics | [arXiv](https://arxiv.org/html/2407.07110v2) | 约 1.3M ECG | generative + contrastive hybrid SSL | 大规模 ECG foundation model 提升 cardiac diagnostics | 支撑 ECG 分支和生理 foundation model 背景 | 可选 |
| 医学/生理时间序列对比学习与 ECG/PPG foundation model 背景 | 2026 | Foundation models for generalizable electrocardiogram interpretation | [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC11908279/) | 1M+ ECG，多中心 | DeepECG-SL vs DeepECG-SSL，contrastive + masked lead | 开源 ECG foundation model 跨多数据集验证 | 与 SleepFM 中 ECG 表示学习形成对照 | 是 |
| 医学/生理时间序列对比学习与 ECG/PPG foundation model 背景 | 2025 | AnyPPG: An ECG-Guided PPG Foundation Model Trained on Over 100,000 Hours of Recordings | [arXiv](https://arxiv.org/abs/2511.01747) | PPG + ECG | ECG-guided cross-modal pretraining | 用同步 ECG 指导 PPG foundation representation | 支撑跨模态生理信号对齐思想 | 是 |
| 医学/生理时间序列对比学习与 ECG/PPG foundation model 背景 | 2022 | Subject-Aware Contrastive Learning for Biosignals | [Apple ML](https://machinelearning.apple.com/research/subject-aware-contrastive-learning) | EEG/ECG 等 biosignals | subject-aware contrastive learning | 缓解小样本受试者间差异 | 与你的 subject-level split 和 subject sampling 相关 | 可选 |
| 医学/生理时间序列对比学习与 ECG/PPG foundation model 背景 | 2025 | Self-supervised Learning for Electroencephalogram: A Systematic Survey | [ACM](https://dl.acm.org/doi/10.1145/3736574) | EEG | 系统综述 | 总结 EEG SSL pretext tasks 与应用 | 可作为 EEG SSL 背景综述 | 可选 |
| 医学/生理时间序列对比学习与 ECG/PPG foundation model 背景 | 2025 | Large-scale Training of Foundation Models for Wearable Biosignals | [Apple ML](https://machinelearning.apple.com/research/large-scale-training) | Wearable PPG/ECG | 大规模可穿戴 foundation model | 大规模可穿戴信号预训练提升下游健康任务 | 可作为 sleep foundation model 之外的产业化背景 | 可选 |
| 医学/生理时间序列对比学习与 ECG/PPG foundation model 背景 | 2025 | Foundation Models for Physiological Signals: Opportunities and Challenges | [OpenReview PDF](https://openreview.net/pdf?id=u3nat9mOIo) | PPG/ECG/ACC 等 | 综述 | 总结 physiological foundation model 的机会与挑战 | 可用于 Related Work 开头铺垫 | 可选 |

## 5. 可直接写入论文的 Related Work 段落草稿

### 段落 A：多模态 PSG foundation model

Recent sleep foundation models aim to learn general-purpose representations from large-scale polysomnography rather than training task-specific sleep staging or apnea classifiers. SleepFM first demonstrated that contrastive alignment across brain activity, ECG, and respiratory signals can produce embeddings that transfer to sleep staging and sleep-disordered breathing detection, with leave-one-out contrastive learning outperforming pairwise alignment in downstream classification. Later work scaled this idea to heterogeneous PSG cohorts and disease-risk prediction, while Stanford Sleep Bench and Hypnos further explored benchmark design and next-token prediction objectives for PSG pretraining. Our work builds on this line but focuses on a public CinC 2018 setting, where frozen tri-modal SleepFM embeddings are evaluated under subject-level label scarcity for apnea/hypopnea detection and sleep staging.

### 段落 B：少标签睡眠分期与自监督学习

Self-supervised learning has become a major strategy for reducing manual sleep annotation costs. Prior studies such as ContraWR, label-efficient SSL benchmarks, multi-view EEG SSL, and position-prediction Transformer pretraining show that unlabeled EEG can substantially improve downstream sleep staging when only a small fraction of labels is available. Most of these studies focus on EEG-only sleep staging, whereas our experiments test whether multi-modal PSG representations remain useful under low labeled-subject fractions and compare linear probing, neural gated fusion, and end-to-end supervised raw-signal training under the same splits.

### 段落 C：多模态融合与呼吸事件检测

Sleep-disordered breathing detection has been studied using full PSG, ECG, SpO2, respiratory belts, nasal airflow, and combinations of these signals. OxiNet shows the strength of single-channel oximetry for AHI estimation, while multimodal approaches address apnea detection with missing or noisy modalities and simultaneous sleep-stage/respiratory-event scoring. These works motivate exploiting complementary physiological views, but many train task-specific models directly on raw signals. In contrast, our pipeline asks whether pre-aligned SleepFM embeddings already encode apnea/hypopnea information and whether a lightweight MLP gated fusion head can exploit modality-specific reliability better than logistic regression.

### 段落 D：EEG 时频表示

Time-frequency EEG representations remain important in sleep analysis because sleep stages and respiratory-related arousals are reflected in band-specific changes. Recent spectrogram/STFT models and visual PSG transformers show that converting waveforms into frequency or image-like representations can improve feature extraction and interpretability. Our EEG-STFT branch follows this motivation by using the same EEG/EOG channels as the BAS time-domain branch but presenting them as log-STFT magnitude features, enabling an explicit test of whether frequency-domain brain activity adds information beyond the original SleepFM tri-modal representation.

## 6. 写作建议

- 如果篇幅有限，正文主线优先写 4 个方面：SleepFM/foundation model、SSL label efficiency、多模态 fusion、SDB/apnea detection；监督睡眠分期和 STFT 方法可合并为背景段。
- 不建议把所有 60+ 篇逐篇写入正文；正文引用 20-30 篇，附录或补充材料保留完整 annotated bibliography。
- 结果讨论中建议明确区分：`representation quality`（logistic linear probe）、`fusion capacity`（MLP gated fusion）、`label efficiency`（不同受试者标签比例）、`task transfer`（sleep staging vs apnea/hypopnea）。
- 若 EEG-STFT 分支没有提升，应把结论写成“频域表示与时域 BAS 在当前样本规模/编码器下可能存在冗余”，而不是否定频域方法本身。
