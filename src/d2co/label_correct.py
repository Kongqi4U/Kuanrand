# -*- coding: utf-8 -*-
"""
D2Co 标签校正: Sensitivity-Controlled Correction
"""

import numpy as np


def correct_labels(play_times, w_plus_smooth, w_minus_smooth, alpha=-0.05):
    """
    D2Co(S) 校正公式 (论文 Eq. 12):
    r = (exp(α·w) - exp(α·w̃⁻)) / (exp(α·w̃⁺) - exp(α·w̃⁻))

    Args:
        play_times: array, 原始播放时长
        w_plus_smooth: float, 平滑后的感兴趣组均值
        w_minus_smooth: float, 平滑后的不感兴趣组均值
        alpha: float, 敏感度控制参数 (< 0 降低对 w+ 的敏感度)

    Returns:
        r: array, 校正后的兴趣概率 ∈ [0, 1]
    """
    numerator = np.exp(alpha * play_times) - np.exp(alpha * w_minus_smooth)
    denominator = np.exp(alpha * w_plus_smooth) - np.exp(alpha * w_minus_smooth)

    # 避免除零
    denominator = np.where(np.abs(denominator) < 1e-8, 1e-8, denominator)

    r = numerator / denominator
    r = np.clip(r, 0.0, 1.0)
    return r
