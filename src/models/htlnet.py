# -*- coding: utf-8 -*-
"""
HTLNet: Hybrid Target Learning Network (简化版)
来源: 腾讯 FiT, RecSys 2024

三个核心模块:
  LEU  - Label Embedding Unit: 将离散标签转换为可微分嵌入向量
  IFU  - Information Fusion Unit: 跨任务注意力, click 特征辅助 watch_time 预测
  stop_gradient - .detach() 阻断 watch_time loss 对 click tower 的梯度污染

三个任务 tower:
  click     -> BCE Loss
  long_view -> BCE Loss
  watch_time -> MSE Loss (使用 D2Co 校正后的标签)

张量维度 (以 hidden_dim=128, leu_dim=32, tower_hidden=64 为例):
  backbone → h:           [B, 128]
  click_tower → logit:    [B, 1]
  lv_tower   → logit:     [B, 1]
  LEU        → leu_out:   [B, 32]
  IFU        → h_fused:   [B, 128]
  wt_tower input:         [B, 160]  (= 128 + 32)
  wt_tower   → wt_out:    [B, 1]
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LEU(nn.Module):
    """
    Label Embedding Unit

    将 click (0/1) 和 long_view (0/1) 两个离散标签映射为连续嵌入向量,
    让 watch_time tower 感知当前样本的分类信号强度。

    训练时: 使用真实标签 (整数 0/1)
    推理时: 使用预测概率四舍五入后的 0/1

    输出: [B, leu_dim]  (leu_dim = click_dim + lv_dim)
    """

    def __init__(self, leu_dim=32):
        super().__init__()
        half = leu_dim // 2
        self.click_emb = nn.Embedding(2, half)
        self.lv_emb    = nn.Embedding(2, half)

    def forward(self, click_label, lv_label):
        """
        Args:
            click_label:  [B] float or int, 值为 0 或 1
            lv_label:     [B] float or int, 值为 0 或 1
        Returns:
            [B, leu_dim]
        """
        c_idx = click_label.long().clamp(0, 1)
        l_idx = lv_label.long().clamp(0, 1)
        return torch.cat([self.click_emb(c_idx), self.lv_emb(l_idx)], dim=-1)


class IFU(nn.Module):
    """
    Information Fusion Unit

    用 click tower 的输出作为 gate, 对共享隐层 h 进行加权,
    让 watch_time tower 利用 click 信号。

    关键: 传入的 click_logit 必须已经 .detach(),
    这样 watch_time 的 MSE loss 梯度不会回流到 click tower。

    输出: [B, hidden_dim]
    """

    def __init__(self, hidden_dim=128):
        super().__init__()
        self.gate = nn.Linear(hidden_dim + 1, hidden_dim)

    def forward(self, h, click_logit_detached):
        """
        Args:
            h:                    [B, hidden_dim]  共享隐层
            click_logit_detached: [B, 1]           已 .detach() 的 click logit
        Returns:
            [B, hidden_dim]
        """
        gate_input = torch.cat([h, click_logit_detached], dim=-1)  # [B, hidden_dim+1]
        gate = torch.sigmoid(self.gate(gate_input))                 # [B, hidden_dim]
        return h * gate


class HTLNet(nn.Module):
    """
    HTLNet 完整模型

    Args:
        backbone:      DeepFM 实例, 使用 backbone.get_dnn_hidden() 获取共享表示
        hidden_dim:    共享隐层维度 (对应 DeepFM DNN 倒数第二层, 默认 128)
        leu_dim:       LEU 标签嵌入维度 (默认 32)
        tower_hidden:  每个 task tower 的隐层维度 (默认 64)
    """

    def __init__(self, backbone, hidden_dim=128, leu_dim=32, tower_hidden=64):
        super().__init__()
        self.backbone = backbone

        # Click tower: [B,128] → [B,64] → [B,1]
        self.click_tower = nn.Sequential(
            nn.Linear(hidden_dim, tower_hidden),
            nn.ReLU(),
            nn.Linear(tower_hidden, 1),
        )

        # Long-view tower: 结构同 click
        self.lv_tower = nn.Sequential(
            nn.Linear(hidden_dim, tower_hidden),
            nn.ReLU(),
            nn.Linear(tower_hidden, 1),
        )

        # LEU + IFU
        self.leu = LEU(leu_dim)
        self.ifu = IFU(hidden_dim)

        # Watch-time tower: 接收融合特征 [B,128] + LEU嵌入 [B,32] = [B,160]
        self.wt_tower = nn.Sequential(
            nn.Linear(hidden_dim + leu_dim, tower_hidden),
            nn.ReLU(),
            nn.Linear(tower_hidden, 1),
        )

    def forward(self, sparse_ids, dense_vals, click_label=None, lv_label=None):
        """
        Args:
            sparse_ids:   [B, F_s]
            dense_vals:   [B, F_d]
            click_label:  [B] float, 训练时传入真实标签; 推理时传 None
            lv_label:     [B] float, 同上
        Returns:
            click_logit:  [B, 1]  (未经 sigmoid)
            lv_logit:     [B, 1]  (未经 sigmoid)
            wt_out:       [B, 1]  (回归值, 无激活)
        """
        # --- 共享底层 ---
        h = self.backbone.get_dnn_hidden(sparse_ids, dense_vals)  # [B, 128]

        # --- Click tower ---
        click_logit = self.click_tower(h)   # [B, 1]

        # --- Long-view tower ---
        lv_logit = self.lv_tower(h)         # [B, 1]

        # --- LEU: 标签嵌入 ---
        if click_label is not None and lv_label is not None:
            # 训练时: 使用真实 0/1 标签
            leu_out = self.leu(click_label, lv_label)
        else:
            # 推理时: 用预测概率四舍五入
            click_pred = torch.sigmoid(click_logit.detach()).squeeze(-1).round()
            lv_pred    = torch.sigmoid(lv_logit.detach()).squeeze(-1).round()
            leu_out = self.leu(click_pred, lv_pred)
        # leu_out: [B, leu_dim]

        # --- IFU: 融合 click 特征到 watch_time 路径 ---
        # stop_gradient: click_logit.detach() 切断梯度, 这是 HTLNet 最关键的 trick
        h_fused = self.ifu(h, click_logit.detach())  # [B, 128]

        # --- Watch-time tower ---
        wt_input = torch.cat([h_fused, leu_out], dim=-1)  # [B, 160]
        wt_out   = self.wt_tower(wt_input)                 # [B, 1]

        return click_logit, lv_logit, wt_out
