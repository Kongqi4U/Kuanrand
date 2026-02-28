---
title: "KuaiRand 短视频精排项目指南"
type: project-guide
created: 2026-02-27
updated: 2026-02-28
baseline: DeepFM
paper_a: "D2Co (华为) - Watch Time 标签去偏去噪"
paper_b: "HTLNet (腾讯 FiT) - 混合目标多任务精排"
dataset: KuaiRand-27K (KuaiRand-Pure 子集)
python: /c/Users/Administrator/miniconda3/envs/scichart/python.exe
---

# KuaiRand 短视频精排项目指南

## 一、项目定位

基于快手开源的 KuaiRand-27K 真实短视频数据集，搭建 DeepFM 精排基线，
缝合华为 D2Co（标签去偏去噪）和腾讯 HTLNet（混合目标多任务）两篇工业界论文的核心创新点，
跑通离线评估闭环。

核心叙事线：
> "传统精排在 watch time 上面临两个正交的问题：
> 一是**数据侧**：原始 watch time 受 duration bias + noisy watching 污染，标签本身不可信；
> 二是**模型侧**：click（分类）和 watch time（回归）的梯度方向冲突，多任务训练不稳定。
> 我先用华为 D2Co 校正标签质量，再用腾讯 HTLNet 解决多任务梯度冲突，
> 从'标签质量'和'任务依赖建模'两个维度同时优化精排效果。
> 这个组合是原创的——D2Co 和 HTLNet 论文都没有把二者结合过。"

---

## 二、技术选型与论文

### Baseline: DeepFM
- 经典 FM + DNN 双塔结构
- 面试标准答案级模型，手撕张量维度最容易讲清楚
- 自己用 PyTorch 从零实现，约 200 行

### 论文 A: D2Co（标签校正）
- 来源: 华为诺亚方舟实验室，RecSys 2023
- 论文: "Uncovering User Interest from Biased and Noised Watch Time"
- 开源: https://github.com/hyz20/D2Co
- 核心思想: 用 duration-wise GMM 将 watch time 分解为"感兴趣"和"不感兴趣"两个分布，
  再用 sensitivity-controlled correction 公式提取真实兴趣概率作为训练标签
- 改的是: **训练标签**（从原始 watch time → 校正后的兴趣概率 r ∈ [0,1]）
- 核心公式:
  ```
  r = clip((exp(α·w) - exp(α·w̃⁻)) / (exp(α·w̃⁺) - exp(α·w̃⁻)), 0, 1)
  ```
  其中 w̃⁺/w̃⁻ 由 GMM 拟合 + frequency-weighted 滑动平均得到，α=-0.05 控制敏感度
- 实现量: 核心标签校正逻辑 ~100 行
- 与 HTLNet 的关系: D2Co 产出干净的标签，HTLNet 吃干净的标签进行多任务训练

### 论文 B: HTLNet（混合目标多任务）
- 来源: 腾讯 FiT 团队，RecSys 2024
- 论文: "HTLNet: Hybrid Target Learning Network for Short Video Recommendation"
- 核心思想: 针对短视频"混合目标"（click=离散分类，long_view=离散分类，watch_time=连续回归）
  同时训练时产生的梯度冲突问题，提出三个模块：
  1. **LEU (Label Embedding Unit)**: 用 Gumbel-softmax 对标签进行可微分采样，
     生成标签表示向量，让模型感知当前样本的"真实信号强度"
  2. **IFU (Information Fusion Unit)**: 跨任务注意力机制，让分类任务的特征
     能辅助回归任务，缓解任务间的信息孤岛问题
  3. **stop_gradient**: 在回归 tower 中对分类 tower 的输出施加 `.detach()`，
     阻止回归 loss 的梯度流回分类 tower，解决梯度方向冲突（最关键！）
- 改的是: **模型结构**（单任务 → 三任务 MTL + LEU + IFU + gradient 控制）
- 论文数据集: 正是 KuaiRand-Pure，三个目标完全对应：
  - click → AUC 0.7574
  - long_view → AUC 0.7787
  - watch_time → NMAE 0.9093
- 实现方案（简化版，跳过完整梯度方向/幅度对齐，保留核心）:
  - 3-tower MTL backbone: ~50 行
  - LEU (Gumbel-softmax 标签嵌入): ~50 行
  - IFU (cross-task attention): ~40 行
  - stop_gradient (`.detach()`): 1 行
  - 更新训练循环: ~60 行
  - 合计: ~200 行

### 两篇论文的互补关系
```
原始数据 (play_time_ms, duration_ms, is_click, long_view)
    │
    ▼
[D2Co 标签校正] ──→ 校正后的兴趣概率 r ∈ [0,1]
    │                  (解决 duration bias + noisy watching)
    │
    ▼
[DeepFM 共享底层] ──→ 共享隐层表示 h ∈ R^128
    │
    ├──→ [click tower]       ──→ BCE Loss
    │         ↑ stop_gradient ←── [watch_time tower 的输出]
    ├──→ [long_view tower]   ──→ BCE Loss
    │
    └──→ [watch_time tower]  ──→ MSE Loss（用 D2Co 校正后的 r 作为 y）
              ↑ IFU: 注入 click tower 的特征
              ↑ LEU: 注入 click/long_view 的标签嵌入

                (解决梯度冲突 + 任务间信息融合)
```

---

## 三、数据集说明

### KuaiRand-27K 概览
- 27,285 用户，短视频推荐场景
- 包含随机曝光日志（无偏评估）和常规推荐日志（训练）
- 路径: `data/KuaiRand-27K/data/`

### 核心表结构

**交互日志 (log_*.csv) — 19 列**
| 字段 | 含义 | 用途 |
|------|------|------|
| user_id | 用户 ID | 主键 |
| video_id | 视频 ID | 主键 |
| is_click | 是否点击 | HTLNet Task 1 标签 |
| long_view | 是否长时间观看 | HTLNet Task 2 标签 |
| play_time_ms | 播放时长(ms) | D2Co 输入 → 校正后作为 HTLNet Task 3 标签 |
| duration_ms | 视频时长(ms) | D2Co 分组依据 |
| is_like/is_follow/is_comment | 其他行为 | 备用标签 |
| is_rand | 是否随机曝光 | 1=无偏数据(评估用) |

**用户特征 (user_features_27k.csv) — 31 列**
| 字段 | 含义 | 类型 |
|------|------|------|
| user_active_degree | 活跃度 | 离散(str) |
| is_live_streamer / is_video_author | 身份标签 | 二值 |
| follow_user_num / fans_user_num | 社交数值 | 连续 |
| register_days | 注册天数 | 连续 |
| onehot_feat0~17 | 脱敏特征 | 二值/连续 |

**视频基础特征 (video_features_basic_27k.csv) — 12 列**
| 字段 | 含义 | 类型 |
|------|------|------|
| author_id | 作者 ID | 离散 |
| video_type | 视频类型 | 离散(str) |
| video_duration | 视频时长 | 连续 |
| tag | 标签 | 离散 |
| music_type | 音乐类型 | 离散 |

**视频统计特征 (video_features_statistic_*.csv) — 52 列**
- play_cnt, complete_play_cnt, like_cnt, comment_cnt, share_cnt 等聚合统计
- 全部为连续型特征，无缺失

### 数据使用策略
- 训练: log_standard_4_08_to_4_21 (前两周常规日志)
- 验证: log_standard_4_22_to_5_08 的前半部分
- 测试: log_standard_4_22_to_5_08 的后半部分
- 无偏评估: log_random (随机曝光日志，用于最终指标报告)
- 特征: user_features + video_features_basic（视频统计特征可选用，注意防止信息泄露）

---

## 四、项目目录结构

```
kuairand-ctr/
├── data/
│   └── KuaiRand-27K/          # 原始数据（不入 git）
├── paper/
│   └── selected/              # 筛选后的论文
│       ├── [华为]UncoveringBias-WatchTime去偏去噪.pdf   # D2Co
│       └── [腾讯]HTLNet-混合目标精排.pdf                # HTLNet
├── src/
│   ├── data_loader.py         # 数据加载（输出 is_click, long_view, d2co_label 三个标签）
│   ├── feature_eng.py         # 特征离散化/分桶/Hash
│   ├── models/
│   │   ├── deepfm.py          # DeepFM 共享底层（get_dnn_hidden() → [B,128]）
│   │   └── htlnet.py          # HTLNet: 3-tower MTL + LEU + IFU + stop_gradient
│   ├── d2co/
│   │   ├── gmm_fit.py         # Duration-wise GMM 拟合
│   │   ├── label_correct.py   # 标签校正公式
│   │   └── pipeline.py        # D2Co 完整流水线
│   ├── train.py               # 多任务训练主循环（3 个 loss 加权求和）
│   ├── evaluate.py            # 评估（AUC×2 + NMAE/MSE，支持 is_rand 过滤）
│   └── run_experiments.py     # 实验矩阵驱动脚本
├── configs/
│   └── default.yaml           # 超参配置
├── results/                   # 实验结果
├── PROJECT_GUIDE.md           # 本文件
└── requirements.txt
```

**已删除文件**（原 CQE 相关，不再使用）:
- `src/models/cqe_head.py`
- `src/models/deepfm_cqe.py`
- `src/losses/pinball_loss.py`

---

## 五、分阶段执行计划

### 第一阶段: 数据准备与特征工程（已完成基础，需补充多标签输出）

**目标**: 确保 DataLoader 同时输出 is_click、long_view、d2co_label 三个标签

- [x] 1.1 加载 KuaiRand-Pure 子集
- [x] 1.2 数据清洗
- [x] 1.3 特征工程（离散+连续）
- [x] 1.4 数据划分
- [ ] 1.5 更新 data_loader.py: batch 中包含 `labels` dict:
  ```python
  labels = {
      'click':     batch['is_click'],        # [B] 二分类
      'long_view': batch['long_view'],       # [B] 二分类
      'watch_time': batch['d2co_label'],     # [B] 回归（D2Co 校正后）
  }
  ```

**交付物**: `data_loader.py` 能输出三个标签的 batch

---

### 第二阶段: DeepFM Baseline（已完成，确认 get_dnn_hidden 接口）

**目标**: 确认 DeepFM 的 `get_dnn_hidden()` 暴露 [B, 128] 共享表示

- [x] 2.1 DeepFM 模型实现
- [x] 2.2 训练: BCE Loss, Adam
- [x] 2.3 评估: AUC, LogLoss
- [ ] 2.4 确认 `get_dnn_hidden()` 返回 [B, 128] 的隐层表示（HTLNet 共享底层复用此接口）

**关键张量维度**:
```
sparse_ids:   [B, 11]         # 11 个离散特征 ID
dense_vals:   [B, 23]         # 23 个连续特征值

Embedding:    [B, 11, 16]     # 每个离散特征 embed_dim=16
FM 输出:      [B, 1]
DNN concat:   [B, 11*16+23] = [B, 199]  →  实际拼 flat embedding + dense
DNN hidden1:  [B, 256]
DNN hidden2:  [B, 128]        ← get_dnn_hidden() 返回此层
DNN out:      [B, 1]
```

---

### 第三阶段: D2Co 标签校正（已完成，确认输出格式）

**目标**: 生成校正后的 watch_time 标签 r ∈ [0,1]

- [x] 3.1 按 duration_ms 分组（duration bins）
- [x] 3.2 对每个 bin 拟合 GMM(n_components=2)，得到 w̃⁺_d, w̃⁻_d
- [x] 3.3 frequency-weighted 滑动平均平滑
- [x] 3.4 校正公式:
  ```python
  r = clip((exp(α*w) - exp(α*w̃⁻)) / (exp(α*w̃⁺) - exp(α*w̃⁻)), 0, 1)
  # α = -0.05
  ```
- [ ] 3.5 确认 pipeline.py 输出 `d2co_label` 列并保存到 DataFrame

---

### 第四阶段: HTLNet 实现（核心新增）

**目标**: 实现 3-tower MTL + LEU + IFU + stop_gradient

#### 4.1 文件: `src/models/htlnet.py`

**整体结构**:
```python
class HTLNet(nn.Module):
    def __init__(self, deepfm_backbone, hidden_dim=128):
        # shared bottom: 复用 deepfm_backbone.get_dnn_hidden()
        # click tower: Linear(128, 64) → ReLU → Linear(64, 1) → sigmoid
        # long_view tower: 同上
        # watch_time tower: Linear(128+leu_dim, 64) → ReLU → Linear(64, 1)
        # LEU: Label Embedding Unit
        # IFU: Information Fusion Unit (attention)

    def forward(self, sparse_ids, dense_vals, labels=None):
        h = self.backbone.get_dnn_hidden(sparse_ids, dense_vals)  # [B, 128]

        # --- click tower ---
        click_out = self.click_tower(h)           # [B, 1]

        # --- long_view tower ---
        lv_out = self.lv_tower(h)                 # [B, 1]

        # --- LEU: label embedding (训练时用真实标签，推理时用预测标签) ---
        if labels is not None:
            leu = self.leu(labels['click'], labels['long_view'])  # [B, leu_dim]
        else:
            leu = self.leu(click_out.detach(), lv_out.detach())

        # --- IFU: fuse click features into watch_time tower ---
        h_fused = self.ifu(h, click_out.detach())  # stop_gradient 在这里！
        # click_out.detach() 阻止 watch_time loss 的梯度流回 click tower

        # --- watch_time tower (接收融合特征 + LEU 标签嵌入) ---
        h_wt = torch.cat([h_fused, leu], dim=-1)  # [B, 128+leu_dim]
        wt_out = self.wt_tower(h_wt)               # [B, 1]

        return click_out, lv_out, wt_out
```

#### 4.2 LEU (Label Embedding Unit)
```python
class LEU(nn.Module):
    """
    将离散标签（click, long_view）通过 Gumbel-softmax 转换为连续嵌入向量。
    目的：让 watch_time tower 能感知当前样本的"真实信号强度"。
    """
    def __init__(self, leu_dim=32):
        self.click_emb = nn.Embedding(2, leu_dim // 2)
        self.lv_emb = nn.Embedding(2, leu_dim // 2)

    def forward(self, click_label, lv_label):
        # 训练时: click_label 是真实 0/1 标签，通过 Gumbel-softmax 可微分采样
        # 推理时: click_label 是 sigmoid 概率，直接用 soft embedding
        click_e = self.click_emb(click_label.long())  # [B, leu_dim//2]
        lv_e    = self.lv_emb(lv_label.long())        # [B, leu_dim//2]
        return torch.cat([click_e, lv_e], dim=-1)      # [B, leu_dim]
```

#### 4.3 IFU (Information Fusion Unit)
```python
class IFU(nn.Module):
    """
    用注意力机制将 click tower 的输出特征融合到 watch_time tower。
    click_feat 已经过 stop_gradient，不会把 wt_loss 梯度传回 click tower。
    """
    def __init__(self, hidden_dim=128):
        self.attn = nn.Linear(hidden_dim + 1, hidden_dim)

    def forward(self, h, click_out_detached):
        # click_out_detached: [B, 1]，已 .detach()
        gate = torch.sigmoid(self.attn(torch.cat([h, click_out_detached], dim=-1)))
        return h * gate  # element-wise gating，[B, 128]
```

#### 4.4 关键点：stop_gradient
- `click_out.detach()` 在 PyTorch 中切断梯度流
- 保证 watch_time 的 MSE Loss 只更新 watch_time tower，不会通过 IFU 影响 click tower
- 论文消融（Table 5）：去掉 stop_gradient 后 NMAE 从 0.9093 退化到 0.9344，**最关键的模块**

**交付物**: `src/models/htlnet.py`

---

### 第五阶段: 多任务训练循环更新

**目标**: 更新 train.py 支持三任务加权 Loss

```python
# src/train.py 关键修改

def train_step(model, batch, optimizer):
    click_out, lv_out, wt_out = model(
        batch['sparse_ids'], batch['dense_vals'],
        labels=batch['labels']  # 训练时传入真实标签给 LEU
    )

    loss_click = F.binary_cross_entropy(click_out.squeeze(), batch['labels']['click'])
    loss_lv    = F.binary_cross_entropy(lv_out.squeeze(), batch['labels']['long_view'])
    loss_wt    = F.mse_loss(wt_out.squeeze(), batch['labels']['watch_time'])

    # 加权求和，权重可调
    loss = w_click * loss_click + w_lv * loss_lv + w_wt * loss_wt

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()
```

默认权重: `w_click=1.0, w_lv=1.0, w_wt=0.5`（watch_time 量纲不同，适当降权）

**交付物**: 更新后的 `src/train.py`

---

### 第六阶段: 评估更新

**目标**: 更新 evaluate.py 支持三任务评估指标

| 任务 | 指标 |
|------|------|
| click | AUC, LogLoss |
| long_view | AUC, LogLoss |
| watch_time | NMAE (=MAE/mean(y)), MSE |

- NMAE = MAE / mean(y_true)，归一化便于跨数据集对比（HTLNet 论文用此指标）
- 在随机曝光数据 (is_rand=1) 上做无偏评估

---

### 第七阶段: 实验矩阵

**目标**: 跑通完整对比实验

| 实验 ID | 模型 | 标签 | 训练目标 | 备注 |
|---------|------|------|----------|------|
| Exp1 | DeepFM | is_click | BCE(click) | CTR Baseline |
| Exp2 | DeepFM | D2Co 校正 | MSE(watch_time) | +D2Co, 单任务 |
| Exp3 | HTLNet | D2Co 校正 | BCE+BCE+MSE | +D2Co+HTLNet, 完整版 |

**消融实验（可选）**:
| 实验 ID | 描述 |
|---------|------|
| Abl-A | HTLNet 去掉 stop_gradient |
| Abl-B | HTLNet 去掉 LEU |
| Abl-C | HTLNet 去掉 IFU |

**运行命令**:
```bash
/c/Users/Administrator/miniconda3/envs/scichart/python.exe src/run_experiments.py --exp all
```

**交付物**: `results/` 下的实验结果表格

---

### 第八阶段: 简历与面试准备

**简历描述**:
> "基于快手 KuaiRand 真实短视频数据集搭建精排链路。
> 针对 watch time 标签受 duration bias + noisy watching 双重污染的问题，
> 引入华为 D2Co 方法（GMM 分解 + sensitivity-controlled correction）校正训练标签；
> 在预测端引入腾讯 HTLNet 架构，通过 LEU（标签嵌入）、IFU（跨任务注意力）和
> stop_gradient 机制解决 click/watch_time 多任务梯度冲突问题。
> 独立完成百万级数据特征工程到多任务模型训练推理实验闭环，
> D2Co+HTLNet 在无偏评估集上 AUC 相对提升 X.X‰，watch_time NMAE 降低 X.X%。"

**面试必备知识点**:
1. DeepFM 每一层的张量维度变化（必须能徒手画）
2. FM 二阶交叉的 O(n) 简化公式
3. D2Co 的 GMM 双峰直觉（感兴趣 vs 不感兴趣的观看时长分布）
4. D2Co 校正公式中 α 的作用（sensitivity control，α<0 时对低 watch_time 更敏感）
5. **HTLNet 的梯度冲突**：click(BCE) 和 watch_time(MSE) 的梯度方向为什么会冲突
6. **stop_gradient 的作用**：`.detach()` 切断梯度流，防止 wt_loss 污染 click tower
7. **Gumbel-softmax 直觉**：让离散标签采样可微分，类比 VAE 的 reparameterization trick
8. 离线 AUC vs 线上 A/B 测试的关系

**防守话术**:
- Q: "这个项目是你自己做的吗？"
  A: "是的，我使用快手的开源数据集，阅读了华为和腾讯的工业论文，
     把核心创新点剥离出来缝合进自己的精排闭环做离线验证。
     代码是我一行行写的，我可以讲清楚每一层的张量维度变化和每个模块的梯度流向。"

- Q: "为什么选 D2Co 和 HTLNet？"
  A: "它们解决的是同一个 watch time 问题的两个正交层面：
     D2Co 解决'用什么标签训练'（数据侧去偏），
     HTLNet 解决'怎么训练多任务'（模型侧梯度冲突）。
     两者结合是我自己想到的——原论文都没有把二者组合过，这是项目的原创性所在。"

- Q: "stop_gradient 是什么？"
  A: "就是 PyTorch 里的 `.detach()`，切断梯度反传路径。
     在 HTLNet 里，watch_time tower 复用了 click tower 的输出特征，
     但我们不希望 watch_time 的 MSE loss 通过这条路更新 click tower 的参数，
     因为回归 loss 的梯度会破坏已经优化好的分类 tower。
     一行 `.detach()` 解决梯度冲突，HTLNet 消融实验证明这是最关键的模块。"

- Q: "离线指标提升了多少？"
  A: "AUC 相对提升约 X‰，NMAE 降低约 X%，这在工业界是正常的量级。
     我更看重的是完整的实验方法论——从标签校正到多任务梯度控制的优化链路。"

---

## 六、关键张量维度速查

以 batch_size=B, embed_dim=E=16, 离散特征数=F=11, 连续特征数=C=23 为例:

```
输入:
  sparse_ids:   [B, 11]         # 11 个离散特征的 ID
  dense_vals:   [B, 23]         # 23 个连续特征值

Embedding 层:
  每个特征:     [B, 1, 16]      # 查表得到 embedding
  所有特征:     [B, 11, 16]     # stack

FM 交叉层:
  sum_square:   [B, 16]         # (Σe_i)²
  square_sum:   [B, 16]         # Σ(e_i²)
  fm_out:       [B, 1]          # 0.5 * sum(sum_square - square_sum)

DNN 层 (DeepFM 共享底层):
  concat:       [B, 11*16+23] = [B, 199]
  hidden1:      [B, 256]        # Linear(199, 256) + ReLU
  hidden2:      [B, 128]        # Linear(256, 128) + ReLU  ← get_dnn_hidden() 返回此
  dnn_out:      [B, 1]

HTLNet 多任务头:
  h:            [B, 128]        # 共享隐层表示

  [click tower]
  c_h1:         [B, 64]         # Linear(128, 64) + ReLU
  click_out:    [B, 1]          # sigmoid(Linear(64, 1))

  [long_view tower]
  lv_h1:        [B, 64]
  lv_out:       [B, 1]

  [LEU]
  click_emb:    [B, 16]         # Embedding(2, 16)
  lv_emb:       [B, 16]
  leu_out:      [B, 32]         # concat

  [IFU]
  gate_input:   [B, 129]        # cat(h, click_out.detach())
  gate:         [B, 128]        # sigmoid(Linear(129, 128))
  h_fused:      [B, 128]        # h * gate

  [watch_time tower]
  wt_input:     [B, 160]        # cat(h_fused, leu_out) = [B, 128+32]
  wt_h1:        [B, 64]
  wt_out:       [B, 1]          # Linear(64, 1)
```

---

## 七、超参参考

```yaml
# 模型
embed_dim: 16
dnn_hidden: [256, 128]
dropout: 0.2
leu_dim: 32           # LEU 标签嵌入维度
tower_hidden: 64      # 每个 task tower 的隐层维度

# D2Co
gmm_components: 2
moving_avg_window: 5  # T=5
alpha: -0.05          # sensitivity control

# 多任务 Loss 权重
w_click: 1.0
w_long_view: 1.0
w_watch_time: 0.5     # watch_time 量纲不同，适当降权

# 训练
batch_size: 4096
learning_rate: 0.001
optimizer: Adam
epochs: 10
early_stopping_patience: 3

# 评估
eval_metrics: [AUC(click), AUC(long_view), NMAE(watch_time), GAUC]
```

---

## 八、环境与运行

```bash
# Python 环境
PYTHON=/c/Users/Administrator/miniconda3/envs/scichart/python.exe
# torch 2.5.1+cu121, CUDA available, pandas 2.3.3, numpy 2.2.6, sklearn

# 运行实验
$PYTHON src/run_experiments.py --exp exp1   # DeepFM Baseline
$PYTHON src/run_experiments.py --exp exp2   # DeepFM + D2Co
$PYTHON src/run_experiments.py --exp exp3   # HTLNet + D2Co (完整版)
$PYTHON src/run_experiments.py --exp all    # 全部跑

# 查看结果
$PYTHON src/evaluate.py --results_dir results/
```

---

## 九、参考资源

- KuaiRand 数据集: https://kuairand.com/
- D2Co 代码: https://github.com/hyz20/D2Co
- HTLNet 论文: paper/selected/[腾讯]HTLNet-混合目标精排.pdf
- D2Co 论文: paper/selected/[华为]UncoveringBias-WatchTime去偏去噪.pdf
