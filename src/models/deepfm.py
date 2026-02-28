# -*- coding: utf-8 -*-
"""
DeepFM: Factorization Machine + Deep Neural Network
张量维度注释见每一层
"""

import torch
import torch.nn as nn


class DeepFM(nn.Module):
    """
    DeepFM for CTR prediction.

    输入:
        sparse_ids: [B, F_s]   F_s 个离散特征的编码 ID
        dense_vals: [B, F_d]   F_d 个连续特征值

    输出:
        logit: [B, 1]  (未经 sigmoid)
    """

    def __init__(self, sparse_nuniques, embed_dim=16,
                 num_dense=23, dnn_hidden=(256, 128), dropout=0.2):
        """
        Args:
            sparse_nuniques: dict, {feat_name: num_unique_values}
            embed_dim: embedding 维度
            num_dense: 连续特征数量
            dnn_hidden: DNN 隐层维度
            dropout: dropout 比例
        """
        super().__init__()
        self.sparse_feat_names = list(sparse_nuniques.keys())
        self.num_sparse = len(self.sparse_feat_names)
        self.num_dense = num_dense
        self.embed_dim = embed_dim

        # --- Embedding 层 ---
        # 每个离散特征一个 Embedding table
        self.embeddings = nn.ModuleList([
            nn.Embedding(num_unique + 1, embed_dim, padding_idx=0)
            for num_unique in sparse_nuniques.values()
        ])

        # --- FM 一阶 ---
        # 每个离散特征的一阶权重
        self.fm_first_order = nn.ModuleList([
            nn.Embedding(num_unique + 1, 1, padding_idx=0)
            for num_unique in sparse_nuniques.values()
        ])
        # 连续特征的一阶权重
        self.fm_first_dense = nn.Linear(num_dense, 1, bias=False)

        # --- FM 二阶 (通过 embedding 隐式计算) ---
        # 连续特征也需要 embedding 参与二阶交叉
        self.dense_embed = nn.Linear(num_dense, num_dense * embed_dim, bias=False)

        # --- DNN 层 ---
        dnn_input_dim = self.num_sparse * embed_dim + num_dense * embed_dim
        layers = []
        in_dim = dnn_input_dim
        for h_dim in dnn_hidden:
            layers.append(nn.Linear(in_dim, h_dim))
            layers.append(nn.BatchNorm1d(h_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            in_dim = h_dim
        layers.append(nn.Linear(in_dim, 1))
        self.dnn = nn.Sequential(*layers)

        # --- 全局 bias ---
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, sparse_ids, dense_vals):
        """
        Args:
            sparse_ids: [B, F_s]  离散特征 ID
            dense_vals: [B, F_d]  连续特征值
        Returns:
            logit: [B, 1]
        """
        B = sparse_ids.size(0)

        # ========== FM 一阶 ==========
        # 离散特征一阶: 每个特征查表得到 [B, 1], 求和
        fm_first = sum(
            emb(sparse_ids[:, i]) for i, emb in enumerate(self.fm_first_order)
        )  # [B, 1]
        # 连续特征一阶
        fm_first = fm_first + self.fm_first_dense(dense_vals)  # [B, 1]

        # ========== Embedding ==========
        # 离散特征 embedding: 每个 [B, E], stack -> [B, F_s, E]
        sparse_embeds = torch.stack([
            emb(sparse_ids[:, i]) for i, emb in enumerate(self.embeddings)
        ], dim=1)  # [B, F_s, E]

        # 连续特征 embedding: [B, F_d] -> [B, F_d * E] -> [B, F_d, E]
        dense_embeds = self.dense_embed(dense_vals).view(B, self.num_dense, self.embed_dim)
        # [B, F_d, E]

        # 所有特征 embedding 拼接: [B, F_s + F_d, E]
        all_embeds = torch.cat([sparse_embeds, dense_embeds], dim=1)
        # [B, F_s + F_d, E]

        # ========== FM 二阶 (O(n) 简化公式) ==========
        # sum_of_square: (Σ e_i)^2
        sum_embed = all_embeds.sum(dim=1)       # [B, E]
        sum_square = sum_embed.pow(2)            # [B, E]
        # square_of_sum: Σ (e_i^2)
        square_sum = all_embeds.pow(2).sum(dim=1)  # [B, E]
        # FM 二阶输出: 0.5 * Σ (sum_square - square_sum)
        fm_second = 0.5 * (sum_square - square_sum).sum(dim=1, keepdim=True)
        # [B, 1]

        # ========== DNN ==========
        # 将所有 embedding flatten 作为 DNN 输入
        dnn_input = all_embeds.view(B, -1)  # [B, (F_s + F_d) * E]
        dnn_out = self.dnn(dnn_input)       # [B, 1]

        # ========== 输出 ==========
        logit = self.bias + fm_first + fm_second + dnn_out  # [B, 1]
        return logit

    def get_dnn_hidden(self, sparse_ids, dense_vals):
        """获取 DNN 倒数第二层的隐层表示 (CQE 用)"""
        B = sparse_ids.size(0)
        sparse_embeds = torch.stack([
            emb(sparse_ids[:, i]) for i, emb in enumerate(self.embeddings)
        ], dim=1)
        dense_embeds = self.dense_embed(dense_vals).view(B, self.num_dense, self.embed_dim)
        all_embeds = torch.cat([sparse_embeds, dense_embeds], dim=1)
        dnn_input = all_embeds.view(B, -1)
        # 跑到 DNN 倒数第二层 (去掉最后的 Linear(128,1))
        for layer in list(self.dnn)[:-1]:
            dnn_input = layer(dnn_input)
        return dnn_input  # [B, 128]
