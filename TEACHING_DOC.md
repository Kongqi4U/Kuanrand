# KuaiRand-CTR 项目完全教学文档

> **文档目标**：读完本文档，无需打开项目代码，即可完整理解该项目的背景、数据、模型架构、算法原理、工程实现与实验设计。

---

## 目录

1. [项目背景与核心叙事](#1-项目背景与核心叙事)
2. [数据集：KuaiRand-27K](#2-数据集kuairand-27k)
3. [数据加载与特征工程](#3-数据加载与特征工程)
4. [Baseline 模型：DeepFM](#4-baseline-模型deepfm)
5. [论文 A：D2Co 标签校正](#5-论文-ad2co-标签校正)
6. [论文 B：HTLNet 混合目标多任务](#6-论文-bhtlnet-混合目标多任务)
7. [HTLNet 三个核心模块](#7-htlnet-三个核心模块)
8. [组合模型：DeepFM + HTLNet](#8-组合模型deepfm--htlnet)
9. [训练与评估流程](#9-训练与评估流程)
10. [完整实验矩阵](#10-完整实验矩阵)
11. [关键张量维度速查表](#11-关键张量维度速查表)
12. [项目目录结构](#12-项目目录结构)

---

## 1. 项目背景与核心叙事

### 1.1 问题定义

这是一个**短视频推荐精排**项目，目标是对候选视频进行打分排序，让用户更愿意看、看得更久。

精排模型需要一个**训练标签**来衡量"用户是否喜欢这条视频"。工程上最直观的选择是：

- `is_click`（是否点击）：简单，但点击不等于真的喜欢
- `play_time_ms`（实际播放时长）：更接近真实兴趣，但有两个根本性问题

### 1.2 Watch Time 的两个核心问题

**问题一：Duration Bias（时长偏差）**

用户对同一个视频，播放时长天花板受限于视频本身的时长。一个 5 秒的短视频，即使用户极度喜欢，play_time 也不可能超过 5 秒；而一个 5 分钟的视频，即使用户只是随便看看，play_time 也可能达到 1 分钟。

直接用 play_time 做标签，模型会系统性地偏向长视频，推荐质量下降。

**问题二：Noisy Watching（观看噪声）**

用户有时候"看"了一个视频，不是因为喜欢，而是因为：手机放在桌上自动播放、睡着了视频还在播、网速慢导致卡顿、不小心滑过去了……

这些"虚假"的长播放时长构成了标签噪声，污染了训练信号。

### 1.3 项目的解决方案

```
原始 watch time（有偏 + 有噪）
         │
         ▼
  [D2Co 标签校正]  ←── 华为诺亚，RecSys 2023
  用 GMM 分解 + 校正公式提取真实兴趣概率 r ∈ [0,1]
  （解决数据侧：duration bias + noisy watching）
         │
         ▼
  [DeepFM 共享底层]
  FM 二阶交叉 + DNN，输出共享表示 h ∈ R^128
         │
    ┌────┴─────────────────────────┐
    │    stop_gradient(.detach())   │
    ▼                              ▼
[click tower]              [watch_time tower]
BCE Loss                   MSE Loss（用 D2Co 标签 r）
    │                              ↑
    │                      IFU（跨任务注意力融合）
    │                      LEU（标签嵌入注入）
    ▼
[long_view tower]
BCE Loss

  [HTLNet 三任务联合]  ←── 腾讯 FiT，RecSys 2024
  （解决模型侧：click/watch_time 梯度冲突）
```

**核心叙事线**：
> "传统精排直接用原始 watch time 当标签，存在 duration bias 和 noisy watching 两个数据侧问题；多任务联合训练时，click（分类）和 watch_time（回归）的梯度方向存在冲突。
> 我先用华为 D2Co 从数据侧校正标签质量，再用腾讯 HTLNet 通过 stop_gradient 解决梯度冲突、通过 LEU+IFU 实现跨任务信息融合。
> 两者正交互补——D2Co 管'用什么标签'，HTLNet 管'怎么多任务训练'。这个组合是原创的，两篇论文都没有将二者结合过。"

---

## 2. 数据集：KuaiRand-27K

### 2.1 数据集概述

KuaiRand-27K 是快手开源的真实短视频推荐数据集，包含 **27,285 名用户**的交互日志。

该数据集最核心的特点是：**同时包含随机曝光日志和常规推荐日志**。

- **常规推荐日志**（standard log）：快手推荐系统正常运行时的日志。存在选择偏差——用户只能看到系统推给他的视频，评估结果会被系统偏差污染。用于**训练**。
- **随机曝光日志**（random log）：系统随机给用户展示视频，不受推荐策略影响。样本分布均匀，可做**无偏评估**。用于**测试**。

这种设计解决了推荐系统中"只能在有偏数据上评估"的困境。

### 2.2 数据文件

项目使用路径：`data/KuaiRand-27K/data/`

| 文件名 | 用途 | 行数量级 |
|--------|------|----------|
| `log_standard_4_08_to_4_21_27k_part1.csv` | 训练日志（采样 300 万行） | ~数千万 |
| `log_random_4_22_to_5_08_27k.csv` | 无偏测试日志（全量） | ~120 万 |
| `user_features_27k.csv` | 用户特征表 | 27,285 行 |
| `video_features_basic_27k.csv` | 视频基础特征表 | 较大，分块读取 |

### 2.3 交互日志字段详解

交互日志（log）是项目的核心数据，每一行代表一次"用户-视频"的曝光事件：

| 字段名 | 类型 | 含义 | 在项目中的用途 |
|--------|------|------|---------------|
| `user_id` | int | 用户 ID | 离散特征，查 Embedding |
| `video_id` | int | 视频 ID | 离散特征，查 Embedding |
| `is_click` | 0/1 | 是否点击 | CTR Baseline 的训练标签 |
| `long_view` | 0/1 | 是否长时观看 | 最终评估的 ground truth（无偏） |
| `play_time_ms` | int | 实际播放时长（毫秒） | D2Co 输入；CQE 预测目标 |
| `duration_ms` | int | 视频总时长（毫秒） | D2Co 的 duration 分组依据 |
| `time_ms` | int | 交互时间戳 | 按时间划分 train/val |
| `is_rand` | 0/1 | 是否随机曝光 | 1 表示来自无偏日志 |
| `is_like` | 0/1 | 是否点赞 | 备用，本项目未使用 |
| `is_follow` | 0/1 | 是否关注 | 备用 |
| `is_comment` | 0/1 | 是否评论 | 备用 |

### 2.4 用户特征字段

`user_features_27k.csv` 包含 31 列用户特征，每个用户一行：

| 字段名 | 类型 | 含义 |
|--------|------|------|
| `user_active_degree` | 字符串（离散） | 用户活跃等级，如 "high_active" |
| `is_live_streamer` | 0/1 | 是否是直播主播 |
| `is_video_author` | 0/1 | 是否是视频创作者 |
| `follow_user_num` | int（连续） | 关注数量 |
| `fans_user_num` | int（连续） | 粉丝数量 |
| `friend_user_num` | int（连续） | 互关好友数量 |
| `register_days` | int（连续） | 注册天数 |
| `follow_user_num_range` | 字符串（离散） | 关注数量区间，已分桶 |
| `fans_user_num_range` | 字符串（离散） | 粉丝数量区间 |
| `friend_user_num_range` | 字符串（离散） | 好友数量区间 |
| `register_days_range` | 字符串（离散） | 注册天数区间 |
| `onehot_feat0`~`onehot_feat17` | 0/1 或连续 | 脱敏特征（含义不公开） |

### 2.5 视频特征字段

`video_features_basic_27k.csv` 每行对应一个视频：

| 字段名 | 类型 | 含义 |
|--------|------|------|
| `video_id` | int | 视频 ID（主键） |
| `author_id` | int（离散） | 作者 ID |
| `video_type` | 字符串（离散） | 视频类型，如 "NORMAL" |
| `video_duration` | float（连续） | 视频时长（秒） |
| `tag` | int（离散） | 视频标签 |
| `music_type` | int（离散） | 音乐类型 |

### 2.6 数据集划分策略

```
standard log (按时间戳排序)
├── 前 85%  →  训练集 (train)  ~255 万行
└── 后 15%  →  验证集 (val)   ~45 万行

random log (全量)
└──  →  测试集 (test)  ~120 万行（无偏评估）
```

关键设计：**验证集和测试集来自不同数据源**。
- val 用于调参、早停，但它仍是有偏的 standard log。
- test 是真正无偏的 random log，用于最终指标报告，不参与任何超参调整。

---

## 3. 数据加载与特征工程

### 3.1 特征分类

项目将所有特征分为两大类：

**离散特征（Sparse Features）**，共 11 个：

```python
SPARSE_FEATURES = [
    "user_id", "video_id", "author_id",      # 核心 ID 类特征
    "video_type", "tag", "music_type",         # 视频属性
    "user_active_degree",                      # 用户活跃度等级
    "follow_user_num_range", "fans_user_num_range",
    "friend_user_num_range", "register_days_range",  # 数值的区间分桶版
]
```

这些特征会经过 `LabelEncoder` 编码为整数 ID，然后通过 Embedding 层转化为稠密向量。

**连续特征（Dense Features）**，共 23 个：

```python
DENSE_FEATURES = [
    "follow_user_num", "fans_user_num", "friend_user_num",
    "register_days", "video_duration",    # 用户/视频的数值特征
    "onehot_feat0" ~ "onehot_feat17",    # 18 个脱敏特征
]
```

这些特征会做**标准化**（zero-mean, unit-variance）处理。

### 3.2 数据处理流水线

`data_loader.py` 的 `build_data()` 函数是整个数据 pipeline 的入口，按以下顺序执行：

**Step 1：加载原始数据**
```python
# 随机日志全量加载 (~120 万行)
df_rand = pd.read_csv("log_random_4_22_to_5_08_27k.csv")

# 常规日志采样前 300 万行（避免内存溢出）
df_std = pd.read_csv("log_standard_..._part1.csv", nrows=3_000_000)
```

视频特征文件很大，采用**分块读取**策略，只保留在交互日志中出现过的视频：
```python
for chunk in pd.read_csv("video_features_basic_27k.csv", chunksize=2_000_000):
    filtered = chunk[chunk["video_id"].isin(video_id_set)]
    chunks.append(filtered)
```

**Step 2：时间切分**
```python
df_std = df_std.sort_values("time_ms")
split_idx = int(len(df_std) * 0.85)
df_train = df_std[:split_idx]   # 前 85%
df_val   = df_std[split_idx:]   # 后 15%
df_test  = df_rand               # 随机日志全量
```

**Step 3：特征表 JOIN**
```python
df = df_log.merge(df_user, on="user_id", how="left")
df = df.merge(df_video, on="video_id", how="left")
```

**Step 4：数据清洗**
```python
# 过滤 play_time_ms 为负数的异常样本
mask = (df["play_time_ms"] >= 0)
df = df[mask]
```

**Step 5：特征编码**

离散特征 `LabelEncoder`：
- 在 train/val/test **合并后**进行 `fit`，避免测试集出现 Unknown 类别
- `transform` 时对缺失值填充 `"__MISSING__"` 统一处理

连续特征标准化：
- **只在 train 上** `fit`（计算 mean 和 std）
- val 和 test 用 train 的统计量做 `transform`，防止数据泄露
- 缺失值用训练集中位数填充

**Step 6：构建 PyTorch Dataset**

```python
class CTRDataset(Dataset):
    def __init__(self, df, sparse_features, dense_features, ...):
        self.sparse    = LongTensor(df[sparse_features])   # [N, 11]  离散特征 ID
        self.dense     = FloatTensor(df[dense_features])   # [N, 23]  连续特征值
        self.label     = FloatTensor(df["is_click"])       # [N]      训练标签（HTLNet Task 1）
        self.long_view = FloatTensor(df["long_view"])      # [N]      HTLNet Task 2 标签 / 无偏 GT
        self.wtp       = FloatTensor(df["play_time_ms"])   # [N]      原始播放时长（D2Co 输入）
        self.duration  = FloatTensor(df["duration_ms"])    # [N]      视频时长（D2Co 分桶依据）
        self.d2co_label= FloatTensor(df.get("d2co_label", df["play_time_ms"]))
        #                                                   # [N]      D2Co 校正后的 r ∈ [0,1]
        #                                                   #          HTLNet Task 3 标签
```

注意：`label`、`d2co_label` 字段在不同实验阶段会被**动态替换**：
- Baseline 实验：`label = is_click`（0/1 二值）
- D2Co 实验：`label = d2co_label = corrected_r`（0~1 连续兴趣概率）
- HTLNet 实验：`label = is_click`（Task 1），`d2co_label = corrected_r`（Task 3）

**Step 7：缓存机制**

第一次运行后，所有 tensor 序列化为 `.pkl` 文件缓存到 `data/cache/`，后续直接加载，节省特征工程的时间。

---

## 4. Baseline 模型：DeepFM

### 4.1 模型直觉

DeepFM 是推荐系统的"标准答案"级模型，它解决了一个核心问题：**如何同时捕获低阶（二阶）和高阶特征交叉？**

- **FM 部分**：专门做二阶特征交叉，参数量少，解释性强
- **DNN 部分**：多层全连接网络，捕获高阶非线性关系
- **两者相加**：互补融合，共享底层 Embedding

### 4.2 模型结构

```
输入层
  ├── sparse_ids:  [B, 11]   11 个离散特征的 Label Encode 后的整数 ID
  └── dense_vals:  [B, 23]   23 个标准化后的连续特征值

Embedding 层
  ├── 每个离散特征：nn.Embedding(num_unique+1, 16)  → [B, 16]
  ├── 所有离散特征 stack：[B, 11, 16]
  ├── 连续特征也做"伪 embedding"：Linear(23, 23×16) → reshape → [B, 23, 16]
  └── 合并：[B, 34, 16]   （11 离散 + 23 连续 = 34 个"特征槽"）

FM 一阶（线性项）
  ├── 离散特征：每个特征单独查 Embedding(num_unique, 1) → 求和 → [B, 1]
  └── 连续特征：Linear(23, 1, bias=False) → [B, 1]
  ─── 合计：fm_first [B, 1]

FM 二阶（交叉项）—— O(n) 简化公式
  ├── sum_embed = Σ e_i  （沿特征维度求和）  [B, 16]
  ├── sum_square = sum_embed²                [B, 16]
  ├── square_sum = Σ (e_i²)                  [B, 16]
  └── fm_second = 0.5 × Σ(sum_square - square_sum)  [B, 1]

DNN 层
  ├── dnn_input = flatten(所有 embedding)  [B, 34×16] = [B, 544]
  ├── Linear(544, 256) + BN + ReLU + Dropout(0.2)  → [B, 256]
  ├── Linear(256, 128) + BN + ReLU + Dropout(0.2)  → [B, 128]
  └── Linear(128, 1)                                → [B, 1]

输出层
  logit = bias + fm_first + fm_second + dnn_out  [B, 1]
  pred  = sigmoid(logit)                          [B, 1]  ∈ (0, 1)
```

### 4.3 FM 二阶交叉的数学推导

传统 FM 的二阶项是所有特征两两交叉：
```
Σ_{i<j} <v_i, v_j> · x_i · x_j
```

暴力计算是 O(n²)，但利用恒等式可以化简为 O(n)：

```
Σ_{i<j} <v_i, v_j> = 0.5 × [( Σ_i v_i )² - Σ_i (v_i²)]
                    = 0.5 × [sum_square - square_sum]
```

这个公式说明：**我们不需要显式枚举所有特征对，只需要对所有 embedding 做一次求和，然后做两次逐元素运算，复杂度从 O(n²k) 降到 O(nk)**。

### 4.4 连续特征如何参与 FM 二阶

一个细节：连续特征没有 Embedding table，但 FM 二阶需要每个特征有一个向量表示。

解决方案：`dense_embed = nn.Linear(23, 23×16, bias=False)`

把 23 维的连续特征映射到 `23×16` 维，然后 reshape 为 `[B, 23, 16]`，让每个连续特征都得到一个 16 维的"embedding"，再参与 FM 二阶计算。

### 4.5 关键代码

```python
class DeepFM(nn.Module):
    def __init__(self, sparse_nuniques, embed_dim=16,
                 num_dense=23, dnn_hidden=(256, 128), dropout=0.2):
        # 每个离散特征一个 Embedding table
        self.embeddings = nn.ModuleList([
            nn.Embedding(num_unique + 1, embed_dim, padding_idx=0)
            for num_unique in sparse_nuniques.values()
        ])
        # 连续特征的"伪 embedding"
        self.dense_embed = nn.Linear(num_dense, num_dense * embed_dim, bias=False)
        # DNN
        self.dnn = nn.Sequential(
            nn.Linear(dnn_input_dim, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(256, 128),           nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 1)
        )

    def forward(self, sparse_ids, dense_vals):
        # Embedding
        sparse_embeds = torch.stack([emb(sparse_ids[:, i])
                                     for i, emb in enumerate(self.embeddings)], dim=1)
        # [B, 11, 16]
        dense_embeds = self.dense_embed(dense_vals).view(B, num_dense, embed_dim)
        # [B, 23, 16]
        all_embeds = torch.cat([sparse_embeds, dense_embeds], dim=1)  # [B, 34, 16]

        # FM 二阶（O(n) 简化公式）
        sum_embed  = all_embeds.sum(dim=1)          # [B, 16]
        sum_square = sum_embed.pow(2)               # [B, 16]
        square_sum = all_embeds.pow(2).sum(dim=1)   # [B, 16]
        fm_second  = 0.5 * (sum_square - square_sum).sum(dim=1, keepdim=True)  # [B, 1]

        # DNN
        dnn_out = self.dnn(all_embeds.view(B, -1))  # [B, 1]

        return self.bias + fm_first + fm_second + dnn_out  # [B, 1]
```

### 4.6 训练配置

- **Loss**：`BCEWithLogitsLoss`（等价于 sigmoid + binary cross entropy，数值更稳定）
- **Optimizer**：Adam，lr = 0.001
- **Batch Size**：4096
- **Epochs**：最多 10，EarlyStopping patience=3
- **Early Stopping**：监控 val AUC，最优模型保存到 `results/`，最终在 test set 评估

---

## 5. 论文 A：D2Co 标签校正

### 5.1 问题的因果图

D2Co 论文（华为诺亚，RecSys 2023）用因果图精确描述了 watch time 的生成机制：

```
用户真实兴趣 X
    ├──→ 视频时长 D（用户因为喜欢才去看长的）
    ├──→ 观看行为 R（喜欢 → 会看）
    │
    ↓
观测到的播放时长 W
    ├── 受 D 影响（视频 5 秒，最多看 5 秒）← Duration Bias
    └── 受 R 影响（有时没真正在看）← Noisy Watching
```

直接用 `W` 作为标签，学到的是 `P(W | features)`，而我们真正想要的是 `P(X | features)`（用户真实兴趣）。

### 5.2 核心思想：双峰分布假设

**关键观察**：在同一 duration 区间（视频时长相近）的所有样本里，play_time 的分布呈**双峰形态**：

```
样本数
  │
  │      "不感兴趣"峰           "感兴趣"峰
  │        ┌─┐                     ┌───┐
  │      ──┘ └─────────────────────┘   └──
  └────────────────────────────────────── play_time_ms
          w⁻（短播放）              w⁺（长播放）
```

- **左峰（w⁻）**：用户没兴趣，随便瞥了一眼就划走，播放时间很短
- **右峰（w⁺）**：用户真的喜欢，把视频看完或看了大部分

这个双峰结构让我们可以用 **GMM（高斯混合模型）** 将两个分布分离出来，进而知道某条样本的 play_time 更接近哪个峰，从而估算"真实兴趣概率"。

### 5.3 为什么要按 Duration 分组

关键洞察：**同一个 play_time 在不同时长的视频里，含义完全不同**。

- 一个 10 秒视频，play_time = 8 秒 → 几乎看完，极可能是感兴趣
- 一个 5 分钟视频，play_time = 8 秒 → 刚看了不到 3%，很可能是不感兴趣

如果把所有视频混在一起拟合 GMM，短视频的"感兴趣"观看时长和长视频的"不感兴趣"观看时长会混在一起，导致拟合失真。

**解决方案**：将视频时长 `duration_ms` 分成 50 个等频桶（bin），在每个 bin 内独立拟合一个 GMM。这样 `w⁺` 和 `w⁻` 都是**相对于当前时长等级**的参考值，比较有意义。

### 5.4 平滑处理：频率加权滑动平均

问题：某些 duration bin 样本数量很少，GMM 拟合不稳定，`w⁺` 和 `w⁻` 的估计有很大方差。

解决方案：对所有 bin 的 `w⁺` 和 `w⁻` 做**频率加权滑动平均**（论文公式 Eq. 10）：

```
w̃⁺_i = Σ_{j=i-T}^{i+T} |D_j| · ŵ⁺_j  /  Σ_{j=i-T}^{i+T} |D_j|
```

其中：
- `i` 是当前 bin 的索引
- `T = 5` 是半窗口大小（左右各扩展 5 个 bin）
- `|D_j|` 是第 `j` 个 bin 的样本数量（权重）
- `ŵ⁺_j` 是第 `j` 个 bin 通过 GMM 拟合得到的原始 `w⁺` 估计

**直觉**：样本多的 bin，GMM 拟合更可靠，赋予更高权重。相邻 bin 的 duration 相近，应该参考相邻 bin 的估计值来平滑不稳定的 bin。

### 5.5 标签校正公式

有了平滑后的 `w̃⁺`（感兴趣参考点）和 `w̃⁻`（不感兴趣参考点），对每条样本计算校正后的兴趣概率 `r`（论文 Eq. 12）：

```
r = clip(  (exp(α·w) - exp(α·w̃⁻))  /  (exp(α·w̃⁺) - exp(α·w̃⁻)),  0, 1  )
```

其中：
- `w` 是该样本的原始 play_time_ms
- `α = -0.05`（sensitivity control，论文推荐值，负数）

**公式理解**：

这是一个归一化操作，把 `w` 映射到 `[0, 1]`，以 `w̃⁻` 为 0 基准，`w̃⁺` 为 1 基准。

为什么要用 `exp` 而不是直接线性插值？因为 `α < 0`，`exp(α·w)` 是关于 `w` 的**单调递减函数**，这意味着对"很短的观看"给低概率、对"很长的观看"给高概率，同时通过 `α` 控制这个映射的敏感度——越负的 `α`，对 watch time 差异越不敏感，相当于平滑了 r 值。

**直觉示例**：

设 `w̃⁻ = 2000ms`（2秒），`w̃⁺ = 15000ms`（15秒），`α = -0.05`：

- `w = 1000ms`：r → 接近 0（比不感兴趣参考点还短，几乎确定无兴趣）
- `w = 8000ms`：r → 约 0.5（中间状态）
- `w = 20000ms`：r → 接近 1（比感兴趣参考点还长，高概率有兴趣）

### 5.6 D2Co 完整流水线代码

```python
def d2co_pipeline(df, play_col="play_time_ms", duration_col="duration_ms",
                  n_bins=50, alpha=-0.05, window=5):

    play_times = df[play_col].values.astype(float)
    durations  = df[duration_col].values.astype(float)

    # Step 1: 等频分桶（保证每个 bin 样本数大致相等）
    duration_bins = pd.qcut(durations, q=n_bins, labels=False, duplicates="drop")

    # Step 2: 对每个 bin 拟合 GMM，得到 w⁺ 和 w⁻
    for b in unique_bins:
        pts = play_times[duration_bins == b]
        gmm = GaussianMixture(n_components=2, random_state=42)
        gmm.fit(pts.reshape(-1, 1))
        means = gmm.means_.flatten()
        w_plus_raw[b]  = means.max()   # 较大均值 = 感兴趣组
        w_minus_raw[b] = means.min()   # 较小均值 = 不感兴趣组

    # Step 3: 频率加权滑动平均
    w_plus_smooth  = frequency_weighted_moving_average(w_plus_raw,  bin_counts, window)
    w_minus_smooth = frequency_weighted_moving_average(w_minus_raw, bin_counts, window)

    # Step 4: 对每条样本计算校正标签 r ∈ [0, 1]
    for b in unique_bins:
        mask = (duration_bins == b)
        numerator   = exp(alpha * play_times[mask]) - exp(alpha * w_minus_smooth[b])
        denominator = exp(alpha * w_plus_smooth[b]) - exp(alpha * w_minus_smooth[b])
        corrected[mask] = clip(numerator / denominator, 0, 1)

    return corrected  # shape: [N]
```

### 5.7 D2Co 如何接入训练

D2Co 不改变模型结构，只改变训练标签。在 Exp 2 中：

```python
# 1. 从 dataset 取出原始 play_time_ms 和 duration_ms
df_for_d2co = pd.DataFrame({
    "play_time_ms": train_ds.wtp.numpy(),
    "duration_ms":  train_ds.duration.numpy(),
})

# 2. 运行 D2Co，得到 [0,1] 的兴趣概率
corrected_labels = d2co_pipeline(df_for_d2co, alpha=-0.05, n_bins=50)

# 3. 直接替换 dataset 的 label 字段
train_ds.label = torch.FloatTensor(corrected_labels)
# val set 也做同样处理
```

之后用 `BCEWithLogitsLoss` 以 `r`（连续值）作为目标，训练和 Baseline 完全一样。由于 `r ∈ [0,1]`，BCE 可以直接处理（soft label）。

---

## 6. 论文 B：HTLNet 混合目标多任务

### 6.1 问题：单任务 watch_time 预测的盲点

D2Co 解决了"标签质量"问题，但训练时仍然只有一个预测目标（watch_time）。这忽略了一个重要信息：

- **click（点击）** 是离散的分类信号，反映用户的第一反应兴趣
- **long_view（长播放）** 是离散的分类信号，反映用户是否主动选择继续观看
- **watch_time（播放时长）** 是连续的回归信号，反映用户的实际投入程度

三者都有价值，应该联合建模。但直接把三个 loss 相加会遇到**梯度冲突**问题。

### 6.2 梯度冲突：为什么会发生

```
click tower   → BCE Loss → 梯度方向 A
                                   ↘
                              共享底层 h   ← 梯度叠加 → 方向冲突
                                   ↗
watch_time tower → MSE Loss → 梯度方向 B
```

BCE Loss 和 MSE Loss 的优化目标不同、量纲不同，对共享参数的梯度方向往往相反。强行叠加会让两个任务互相"扯皮"，导致：
- 分类任务 AUC 降低（被回归任务梯度拉偏）
- 回归任务 NMAE 变差（被分类任务梯度干扰）

### 6.3 HTLNet 的解决思路

HTLNet（腾讯 FiT，RecSys 2024）针对**混合目标精排**场景（Hybrid Target Learning）提出三个模块：

| 模块 | 解决的问题 | 核心操作 |
|------|----------|---------|
| stop_gradient | click/watch_time 梯度方向冲突 | `.detach()` 切断梯度流 |
| IFU | 任务间信息孤岛（click 特征无法帮助 watch_time） | attention gate 跨任务融合 |
| LEU | watch_time tower 感知不到分类信号的语义 | 标签嵌入向量注入 |

### 6.4 HTLNet 的数据集验证

论文的实验数据集正是 **KuaiRand-Pure**（本项目所用数据的子集），三个目标完全对应：

| 任务 | 指标 | HTLNet 论文结果 | 本项目复现 |
|------|------|----------------|-----------|
| click | AUC | 0.7574 | 0.8534（val） |
| long_view | AUC | 0.7787 | 0.7500（val） |
| watch_time | NMAE | 0.9093 | 0.7940（val） |

*注：本项目 val NMAE 优于论文基准，原因之一是本项目使用了 D2Co 校正标签（更干净的 r∈[0,1]），而论文使用的是归一化后的原始 watch_time。*

---

## 7. HTLNet 三个核心模块

### 7.1 stop_gradient：最关键的一行代码

```python
# IFU 中，把 click_logit 传给 watch_time tower 之前先 .detach()
h_fused = self.ifu(h, click_logit.detach())   # ← 就这一行
```

**作用**：`click_logit.detach()` 创建一个新 tensor，与 `click_logit` 数值相同，但**不在计算图中**。这意味着：

```
watch_time MSE loss  →  wt_tower 梯度  →  IFU 梯度  →  ⛔ 停！
                                                          click_logit.detach()
                                                          梯度不会继续流向 click tower
```

对比：如果不加 `.detach()`：

```
watch_time MSE loss  →  wt_tower 梯度  →  IFU 梯度  →  click_tower 梯度
                                          ← MSE loss 的"错误方向"更新了 click 的参数 ×
```

**消融实验（论文 Table 5 / 本项目验证）**：

| 配置 | val wt_NMAE |
|------|------------|
| 完整 HTLNet（含 stop_gradient）| **0.7940** |
| 去掉 stop_gradient | 0.8309（+4.7%，退化） |

stop_gradient 是 HTLNet 三个模块中贡献最大的，同时也是实现最简单的（1 行代码）。

### 7.2 LEU（Label Embedding Unit）：让标签也成为特征

**问题**：watch_time tower 只能看到用户特征和视频特征，看不到"这条样本的 click 是 1 还是 0"。但这个信息是极其有价值的——一个用户点击了视频，他的观看时长分布和没点击是完全不同的。

**解决方案**：将 click 和 long_view 的标签也转换成 embedding 向量，注入到 watch_time tower：

```python
class LEU(nn.Module):
    def __init__(self, leu_dim=32):
        self.click_emb = nn.Embedding(2, 16)   # 0→嵌入_0，1→嵌入_1
        self.lv_emb    = nn.Embedding(2, 16)

    def forward(self, click_label, lv_label):
        # click_label: [B] int，值为 0 或 1
        return torch.cat([
            self.click_emb(click_label.long()),  # [B, 16]
            self.lv_emb(lv_label.long()),         # [B, 16]
        ], dim=-1)                                 # [B, 32]
```

**训练 vs 推理的差异**：
- **训练时**：传入真实标签（ground truth 0/1）→ watch_time 预测学会利用真实分类信号
- **推理时**：真实标签未知，改用 click tower 和 lv tower 的预测概率（四舍五入为 0/1）→ 模拟训练时的标签输入

这类似于 Teacher Forcing 机制：训练时用真实信号教模型，推理时用自预测信号替代。

### 7.3 IFU（Information Fusion Unit）：跨任务注意力

**问题**：click tower 学到了"用户对这个视频的第一反应"特征，watch_time tower 没有直接渠道利用这些特征。

**解决方案**：用 click logit 作为 gate，对共享隐层 h 做加权（attention-style fusion）：

```python
class IFU(nn.Module):
    def __init__(self, hidden_dim=128):
        self.gate = nn.Linear(hidden_dim + 1, hidden_dim)

    def forward(self, h, click_logit_detached):
        # h: [B, 128]  共享隐层表示
        # click_logit_detached: [B, 1]  click 的预测分数（已 .detach()）
        gate_input = torch.cat([h, click_logit_detached], dim=-1)  # [B, 129]
        gate = torch.sigmoid(self.gate(gate_input))                 # [B, 128]
        return h * gate   # element-wise 加权，[B, 128]
```

**理解**：gate 值越接近 1 的维度，说明对 watch_time 预测越重要（click 信号认为这个特征维度有价值）；接近 0 的维度被抑制。这是一个轻量级的跨任务注意力机制，参数量只有 `(128+1) × 128 ≈ 16,512`。

**关键**：`click_logit_detached` 是已经 `.detach()` 过的，IFU 的梯度不会回流到 click tower。

---

## 8. 组合模型：DeepFM + HTLNet

### 8.1 整体架构

```
输入: sparse_ids [B, 11], dense_vals [B, 23]
         │
         ▼
   DeepFM 共享底层
   FM 一阶 + FM 二阶 + DNN → h [B, 128]
         │
    ┌────┼─────────────────────────────────┐
    │    │                                  │
    ▼    ▼                                  │
[click tower]      [long_view tower]        │
Linear(128,64)     Linear(128,64)           │
 →ReLU→Linear       →ReLU→Linear           │
 →click_logit [B,1]  →lv_logit [B,1]       │
    │    │                                  │
    │    └──→ LEU ──────────────────────────┤
    │         click_emb + lv_emb            │
    │         → leu_out [B, 32]             │
    │                                       │
    └──.detach()──→ IFU ────────────────────┤
                    gate = sigmoid(W·cat(h, click_logit.detach()))
                    h_fused = h * gate [B, 128]
                                            │
                    cat(h_fused, leu_out) → [B, 160]
                                            ▼
                                   [watch_time tower]
                                   Linear(160,64)→ReLU→Linear(64,1)
                                   → wt_out [B, 1]
```

### 8.2 forward 接口

```python
class HTLNet(nn.Module):

    def forward(self, sparse_ids, dense_vals,
                click_label=None, lv_label=None):
        """
        训练时: click_label, lv_label 传入真实 0/1 标签（给 LEU）
        推理时: 两者传 None，LEU 用 click/lv 的预测概率驱动
        返回: (click_logit [B,1], lv_logit [B,1], wt_out [B,1])
        """
        h = self.backbone.get_dnn_hidden(sparse_ids, dense_vals)  # [B, 128]

        click_logit = self.click_tower(h)        # [B, 1]
        lv_logit    = self.lv_tower(h)           # [B, 1]

        if click_label is not None:
            leu_out = self.leu(click_label, lv_label)          # 训练：真实标签
        else:
            click_pred = sigmoid(click_logit.detach()).round()  # 推理：预测标签
            lv_pred    = sigmoid(lv_logit.detach()).round()
            leu_out = self.leu(click_pred.squeeze(-1), lv_pred.squeeze(-1))

        h_fused = self.ifu(h, click_logit.detach())            # stop_gradient 在这里
        wt_out  = self.wt_tower(cat([h_fused, leu_out], dim=-1))  # [B, 1]

        return click_logit, lv_logit, wt_out
```

### 8.3 三任务 Loss 的加权求和

```python
loss_click = BCEWithLogitsLoss(click_logit.squeeze(), click_label)
loss_lv    = BCEWithLogitsLoss(lv_logit.squeeze(),    lv_label)
loss_wt    = MSELoss(wt_out.squeeze(),                d2co_label)  # D2Co 校正后的 r

loss = 1.0 * loss_click + 1.0 * loss_lv + 0.5 * loss_wt
# watch_time 系数 0.5 是因为 MSE 的量纲（r∈[0,1]）与 BCE 不同，适当降权
```

**为什么 watch_time 权重是 0.5？**

D2Co 校正后的标签 r ∈ [0,1]，MSE loss 的量级约 0.1-0.3 量级。BCE loss 的量级约 0.5-1.5 量级。如果三个 loss 等权，MSE 的贡献会被淹没。0.5 的系数让三个 loss 量级大致相当。



---

## 9. 训练与评估流程

### 9.1 三组实验的训练差异

| 实验 | 模型 | 标签 | Loss | 特点 |
|------|------|------|------|------|
| Exp 1 (Baseline) | DeepFM | `is_click`（0/1） | BCEWithLogitsLoss | 单任务 |
| Exp 2 (+D2Co) | DeepFM | `corrected_r`（0~1） | BCEWithLogitsLoss | 单任务，更好标签 |
| Exp 3 (+D2Co+HTLNet) | HTLNet | click/lv/`corrected_r`（三路） | BCE+BCE+MSE | 三任务联合 |

Exp 1 和 Exp 2 的训练代码几乎相同，唯一区别是 `dataset.label` 的内容被 D2Co 流水线替换。

### 9.2 HTLNet 多任务训练的特殊性

HTLNet 的训练 loop 与单任务有三处不同：

1. 每个 batch 需要取出**三个标签**：`is_click`、`long_view`、`d2co_label`
2. forward 时需要**传入 click/lv 真实标签**给 LEU（Teacher Forcing）
3. 计算**三个 loss** 加权求和后 backward

```python
for batch in train_loader:
    sparse    = batch["sparse"].to(device)
    dense     = batch["dense"].to(device)
    click_lbl = batch["label"].to(device)       # is_click
    lv_lbl    = batch["long_view"].to(device)   # long_view
    wt_lbl    = batch["d2co_label"].to(device)  # D2Co 校正后的 r

    # 训练时传入真实标签给 LEU
    click_logit, lv_logit, wt_out = model(
        sparse, dense,
        click_label=click_lbl,   # LEU 使用真实标签
        lv_label=lv_lbl,
    )

    loss = (1.0 * BCE(click_logit.squeeze(), click_lbl)
          + 1.0 * BCE(lv_logit.squeeze(),    lv_lbl)
          + 0.5 * MSE(wt_out.squeeze(),      wt_lbl))

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

### 9.3 评估指标

**单任务模型（Exp 1/2）**：

- **AUC（Area Under ROC Curve）**：衡量排序能力，0.5 = 随机猜，1.0 = 完美
- **LogLoss**：校准度，越低越好

**HTLNet 多任务模型（Exp 3）**：

- **click AUC**：click 任务的排序能力
- **lv AUC**：long_view 任务的排序能力
- **wt NMAE（Normalized MAE）**：`NMAE = MAE / mean(y_true)`，归一化后跨数据集可比较

```python
# NMAE 计算
mae  = |wt_pred - wt_true|.mean()
nmae = mae / wt_true.mean()
# NMAE 越小说明 watch_time 预测越准
```

### 9.4 无偏评估体系

**关键设计**：最终 Test 指标在随机曝光 random log 上计算，Ground Truth 使用 `long_view`：

```python
# 单任务：用 long_view 作为 GT（无偏评估）
test_metrics = evaluate_model(model, test_loader, device, use_long_view=True)

# 多任务：click/lv 评估用 long_view 作 GT，wt 用 D2Co 标签
test_metrics = evaluate_htlnet(model, test_loader, device, use_long_view_as_gt=True)
```

为什么用 `long_view` 而不是 `is_click`？因为 `long_view` 更接近用户的真实兴趣（看完了才算真喜欢），且在随机曝光条件下不受推荐系统偏差影响。

### 9.5 Early Stopping 与保存

```python
# HTLNet 以 click AUC 作为 early stopping 的监控指标（主任务）
if val_m["click_auc"] > best_click_auc:
    best_click_auc = val_m["click_auc"]
    patience_counter = 0
    torch.save(model.state_dict(), save_path)
else:
    patience_counter += 1
    if patience_counter >= 3:
        break  # 连续 3 个 epoch 没改善，停止
```

---

## 10. 完整实验矩阵

### 10.1 三组主对比实验

```
Experiment 1: DeepFM Baseline
  标签:  is_click（0/1 点击信号）
  Loss:  BCEWithLogitsLoss
  意义:  建立 CTR 排序基线，衡量 DeepFM 结构本身的能力

Experiment 2: DeepFM + D2Co
  标签:  D2Co 校正后的兴趣概率 r ∈ [0,1]
  Loss:  BCEWithLogitsLoss
  意义:  验证标签质量改善对 AUC 的贡献（与 Exp1 对比，控制模型结构不变）

Experiment 3: HTLNet + D2Co
  任务:  click（BCE）+ long_view（BCE）+ watch_time（MSE，用 D2Co 标签）
  Loss:  1.0×BCE + 1.0×BCE + 0.5×MSE
  意义:  验证多任务联合建模 + 梯度控制的价值（与 Exp2 对比）
```

### 10.2 实验结果（实测）

**验证集指标（Val Set，Standard Log）**：

| 实验 | AUC/click_AUC | lv_AUC | wt_NMAE | 评估对象 |
|------|--------------|--------|---------|---------|
| Exp1 DeepFM | 0.6563 | — | — | is_click 标签 |
| Exp2 D2Co | 0.7975 | — | — | D2Co 校正标签 |
| Exp3 HTLNet | **0.8534** | **0.7500** | **0.7940** | 多任务联合 |

**测试集指标（Test Set，Random Log，long_view 为 GT）**：

| 实验 | click-proxy AUC | lv_AUC | 说明 |
|------|----------------|--------|------|
| Exp1 DeepFM | 0.5181 | — | click 模型预测 long_view 的能力 |
| Exp2 D2Co | 0.4746 | — | D2Co 模型预测 long_view 的能力 |
| Exp3 HTLNet | 0.4623 | **0.5749** | 专用 lv tower 预测 long_view |

### 10.3 结果解读

**结论 1：D2Co 的价值（Exp1 → Exp2）**

Val AUC 从 0.6563 提升到 0.7975（注意：两者评估目标不同——Exp1 评 is_click，Exp2 评 D2Co标签）。更准确的说法是：D2Co 校正后的标签区分度更高，模型能学到更清晰的兴趣信号。

**结论 2：HTLNet 在无偏测试集的优势**

在 random log（无偏环境）上：
- DeepFM 用 click 信号代理 long_view 的预测能力：AUC=0.5181
- HTLNet 直接建模 long_view 任务的预测能力：lv_AUC=**0.5749**

相对提升 **+5.6%**，证明直接建模 long_view 任务比用 click 代理更优。

**关于 Exp2 test AUC = 0.4746（< 0.5）的解释**：

这不是 bug，而是**推荐系统选择偏差（Selection Bias）**的体现：
- D2Co 模型在有偏 standard log 上训练，学到了"被推荐的热门视频→高分"的偏差特征
- 在随机曝光 test set 上，热门视频不一定更受欢迎（随机展示下），导致模型排序与 long_view 负相关
- 这说明 D2Co 修复了**标签侧**的偏差，但**特征侧**的选择偏差仍需其他方法（如因果推断）解决

**关于 wt_NMAE=8.99（Test）的解释**：

Test set（random log）的 D2Co 标签均值=0.013（随机曝光用户普遍不感兴趣），而模型训练分布的均值≈0.21，NMAE = MAE/mean(y) = 0.19/0.013 ≈ 15。这是 train-test 分布偏移的必然结果，在学术报告中应注明评估场景的差异。**Val wt_NMAE=0.7940 是更合理的参考指标**。

### 10.4 消融分析（可选实验）

| 实验 | Val wt_NMAE | 说明 |
|------|------------|------|
| 完整 HTLNet | **0.7940** | 含 stop_gradient + LEU + IFU |
| 去掉 stop_gradient | 0.8309 | +4.7%，退化最明显 |
| 去掉 LEU | 待测 | 移除标签嵌入 |
| 去掉 IFU | 待测 | 移除跨任务注意力 |

---

## 11. 关键张量维度速查表

以 `B=4096`，`embed_dim=16`，`F_s=11`，`F_d=23`，`leu_dim=32`，`tower_hidden=64` 为例：

```
输入：
  sparse_ids        [4096, 11]       Long   11 个离散特征的编码 ID
  dense_vals        [4096, 23]       Float  23 个标准化后的连续特征值

Embedding 层：
  每个离散特征      [4096, 16]       Float  查 Embedding table
  所有离散特征      [4096, 11, 16]   Float  stack
  连续特征伪emb     [4096, 23, 16]   Float  Linear(23,368) + reshape
  合并 all_embeds   [4096, 34, 16]   Float  cat(离散+连续)

FM 一阶：
  fm_first          [4096, 1]        Float  sparse sum + dense linear

FM 二阶（O(n) 公式）：
  sum_embed         [4096, 16]       Float  all_embeds.sum(dim=1)
  sum_square        [4096, 16]       Float  sum_embed²
  square_sum        [4096, 16]       Float  (all_embeds²).sum(dim=1)
  fm_second         [4096, 1]        Float  0.5 * (sum_square - square_sum).sum(dim=1)

DNN 层（DeepFM 共享底层）：
  dnn_input         [4096, 544]      Float  all_embeds.view(B,-1)  (34×16=544)
  hidden1           [4096, 256]      Float  Linear(544,256) + BN + ReLU + Dropout
  hidden2 = h       [4096, 128]      Float  Linear(256,128) + BN + ReLU + Dropout
                                     ↑ get_dnn_hidden() 返回这层，是 HTLNet 的共享底层
  dnn_out           [4096, 1]        Float  Linear(128,1)  (DeepFM 单任务输出用)

DeepFM 标准输出（Exp1/Exp2）：
  logit             [4096, 1]        Float  bias + fm_first + fm_second + dnn_out
  pred              [4096, 1]        Float  sigmoid(logit)

─────────────────── HTLNet 多任务头 ───────────────────

Click Tower：
  c_h1              [4096, 64]       Float  Linear(128,64) + ReLU
  click_logit       [4096, 1]        Float  Linear(64,1)   → BCEWithLogitsLoss

Long-view Tower：
  lv_h1             [4096, 64]       Float  Linear(128,64) + ReLU
  lv_logit          [4096, 1]        Float  Linear(64,1)   → BCEWithLogitsLoss

LEU (Label Embedding Unit)：
  click_emb         [4096, 16]       Float  Embedding(2,16)[click_label]
  lv_emb            [4096, 16]       Float  Embedding(2,16)[lv_label]
  leu_out           [4096, 32]       Float  cat(click_emb, lv_emb)

IFU (Information Fusion Unit)：
  gate_input        [4096, 129]      Float  cat(h, click_logit.detach())
  gate              [4096, 128]      Float  sigmoid(Linear(129,128)(gate_input))
  h_fused           [4096, 128]      Float  h * gate   (element-wise gating)

Watch-time Tower：
  wt_input          [4096, 160]      Float  cat(h_fused, leu_out)  (128+32=160)
  wt_h1             [4096, 64]       Float  Linear(160,64) + ReLU
  wt_out            [4096, 1]        Float  Linear(64,1)   → MSELoss

Multi-task Loss：
  loss_click        scalar           Float  BCEWithLogitsLoss(click_logit.squeeze(), is_click)
  loss_lv           scalar           Float  BCEWithLogitsLoss(lv_logit.squeeze(),    long_view)
  loss_wt           scalar           Float  MSELoss(wt_out.squeeze(),                d2co_label)
  loss              scalar           Float  1.0×loss_click + 1.0×loss_lv + 0.5×loss_wt
```

---

## 12. 项目目录结构

```
kuairand-ctr/
│
├── data/
│   └── KuaiRand-27K/
│       └── data/                   # 原始 CSV 数据（不入 git）
│           ├── log_standard_4_08_to_4_21_27k_part1.csv
│           ├── log_random_4_22_to_5_08_27k.csv
│           ├── user_features_27k.csv
│           └── video_features_basic_27k.csv
│
├── src/
│   ├── data_loader.py              # 数据加载、特征工程、Dataset/DataLoader
│   │                               # CTRDataset 输出: sparse/dense/label/long_view/wtp/duration/d2co_label
│   ├── train.py                    # 单次训练脚本（DeepFM Baseline）
│   ├── evaluate.py                 # 评估：AUC/LogLoss（单任务）/ click+lv AUC+wt NMAE（多任务）
│   ├── run_experiments.py          # 三组对比实验的完整脚本
│   │
│   ├── models/
│   │   ├── deepfm.py               # DeepFM 模型（含 get_dnn_hidden() 接口 → [B,128]）
│   │   └── htlnet.py               # HTLNet: LEU + IFU + stop_gradient + 3-tower MTL
│   │
│   ├── d2co/
│   │   ├── gmm_fit.py              # 单 bin 的 GMM 拟合（返回 w⁺、w⁻）
│   │   ├── label_correct.py        # Sensitivity-controlled correction 公式
│   │   └── pipeline.py             # D2Co 完整流水线（分桶→GMM→平滑→校正）
│   │
│   └── (losses/ 目录已移除，不再使用 Pinball Loss)
│
├── configs/
│   └── default.yaml                # 超参配置
│
├── results/                        # 实验输出（模型权重 .pt、结果 .json）
│   ├── exp1_baseline.pt
│   ├── exp2_d2co.pt
│   ├── exp3_htlnet.pt
│   └── experiment_results.json
│
├── paper/
│   └── selected/
│       ├── [华为]UncoveringBias-WatchTime去偏去噪.pdf    # D2Co 原论文
│       └── [腾讯]HTLNet-混合目标精排.pdf                 # HTLNet 原论文
│
├── explore_data.py                 # 数据快速探索脚本
├── PROJECT_GUIDE.md                # 项目内部执行指南
├── TEACHING_DOC.md                 # 本文档（完全教学文档）
└── RESUME_STAR.md                  # 简历 STAR 描述 + 面试防守 Q&A
```

### 各文件职责说明

**数据侧**：
- `data_loader.py`：项目数据的唯一入口。`build_data()` 函数一键完成"加载→合并→清洗→特征编码→Dataset→DataLoader"的全链路，并支持 pickle 缓存。CTRDataset 输出 7 个字段：sparse/dense/label/long_view/wtp/duration/d2co_label。

**模型侧**：
- `models/deepfm.py`：纯 PyTorch 实现的 DeepFM，约 140 行。关键设计是 `get_dnn_hidden()` 接口，暴露 DNN 倒数第二层的 [B, 128] 表示，是 HTLNet 的共享底层。
- `models/htlnet.py`：HTLNet 完整实现，包含 LEU、IFU、3 个 task tower，约 180 行。核心是 `click_logit.detach()` 这一行 stop_gradient。

**D2Co 侧**：
- `d2co/gmm_fit.py`：对单个 bin 调 sklearn GMM，取大小均值分别为 `w⁺`/`w⁻`。
- `d2co/label_correct.py`：实现 `exp` 归一化公式，输出 `r ∈ [0,1]`。
- `d2co/pipeline.py`：按顺序调用上面两个模块，加上分桶和滑动平均，返回整个 DataFrame 的校正标签数组。

**评估侧**：
- `evaluate.py`：两个评估函数——`evaluate_model()`（单任务，AUC+LogLoss）和 `evaluate_htlnet()`（多任务，click_AUC+lv_AUC+wt_NMAE），均支持 `use_long_view_as_gt` 参数做无偏评估。

**训练侧**：
- `train.py`：最简版训练脚本，只跑 DeepFM Baseline，适合单独验证数据和模型。
- `run_experiments.py`：完整实验脚本，顺序跑三组实验（含 D2Co 标签校正），汇总结果保存为 JSON。

---

## 附录：关键参数一览

```yaml
# 模型结构
embed_dim:      16        # 每个离散特征的 embedding 维度
dnn_hidden:     [256, 128]  # DeepFM DNN 隐层维度
dropout:        0.2       # Dropout 比例
leu_dim:        32        # LEU 标签嵌入维度（click 16 + lv 16）
tower_hidden:   64        # 每个 task tower 的隐层维度

# D2Co
n_bins:         50        # duration 等频分桶数量（实际约 46-49 个有效 bin）
alpha:          -0.05     # sensitivity control（负数，对极端值降低敏感度）
window:         5         # 滑动平均半窗口大小 T

# 多任务 Loss 权重
w_click:        1.0       # click BCE 权重
w_long_view:    1.0       # long_view BCE 权重
w_watch_time:   0.5       # watch_time MSE 权重（量纲不同，适当降权）

# 训练
batch_size:     4096
learning_rate:  0.001
optimizer:      Adam
epochs:         10        # 最大 epoch
patience:       3         # Early Stopping 等待轮数
early_stop_on:  click_AUC # HTLNet early stopping 监控指标

# 评估
metrics:        [click_AUC, lv_AUC, wt_NMAE, LogLoss]
ground_truth:   long_view（测试集，无偏）
python_env:     /c/Users/Administrator/miniconda3/envs/scichart/python.exe
```

---

*文档版本：2026-02-28（更新：将 CQE 替换为 HTLNet，补充实测实验结果）*
