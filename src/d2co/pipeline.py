# -*- coding: utf-8 -*-
"""
D2Co 完整流水线: GMM 拟合 → 平滑 → 标签校正
"""

import numpy as np
import pandas as pd
from .gmm_fit import fit_duration_gmm
from .label_correct import correct_labels


def frequency_weighted_moving_average(values, counts, window=5):
    """
    频率加权滑动平均 (论文 Eq. 10):
    w̃_di = Σ_{j=i-T}^{i+T} |D_j| · ŵ_dj / Σ_{j=i-T}^{i+T} |D_j|

    Args:
        values: array, 每个 bin 的 GMM 估计值
        counts: array, 每个 bin 的样本数
        window: int, 半窗口大小 T
    Returns:
        smoothed: array, 平滑后的值
    """
    n = len(values)
    smoothed = np.zeros(n)
    for i in range(n):
        lo = max(0, i - window)
        hi = min(n, i + window + 1)
        w = counts[lo:hi].astype(float)
        if w.sum() > 0:
            smoothed[i] = np.average(values[lo:hi], weights=w)
        else:
            smoothed[i] = values[i]
    return smoothed


def d2co_pipeline(df, play_col="play_time_ms", duration_col="duration_ms",
                  n_bins=50, alpha=-0.05, window=5):
    """
    D2Co 完整流水线

    Args:
        df: DataFrame, 必须包含 play_col 和 duration_col
        n_bins: int, duration 分桶数量
        alpha: float, sensitivity control
        window: int, 滑动平均半窗口

    Returns:
        corrected_labels: array, 校正后的兴趣概率 ∈ [0, 1]
    """
    play_times = df[play_col].values.astype(float)
    durations = df[duration_col].values.astype(float)

    # Step 1: Duration 分桶 (等频分桶)
    duration_bins = pd.qcut(durations, q=n_bins, labels=False, duplicates="drop")
    unique_bins = np.sort(np.unique(duration_bins))
    n_actual_bins = len(unique_bins)
    print(f"  D2Co: {n_actual_bins} duration bins")

    # Step 2: 对每个 bin 做 GMM 拟合
    w_plus_raw = np.zeros(n_actual_bins)
    w_minus_raw = np.zeros(n_actual_bins)
    bin_counts = np.zeros(n_actual_bins)

    for idx, b in enumerate(unique_bins):
        mask = duration_bins == b
        pts = play_times[mask]
        bin_counts[idx] = len(pts)
        w_plus_raw[idx], w_minus_raw[idx] = fit_duration_gmm(pts)

    # Step 3: 频率加权滑动平均平滑
    w_plus_smooth = frequency_weighted_moving_average(w_plus_raw, bin_counts, window)
    w_minus_smooth = frequency_weighted_moving_average(w_minus_raw, bin_counts, window)

    # Step 4: 对每条样本计算校正标签
    corrected = np.zeros(len(df))
    for idx, b in enumerate(unique_bins):
        mask = duration_bins == b
        corrected[mask] = correct_labels(
            play_times[mask], w_plus_smooth[idx], w_minus_smooth[idx], alpha
        )

    print(f"  D2Co: corrected label stats: "
          f"mean={corrected.mean():.4f}, std={corrected.std():.4f}, "
          f"min={corrected.min():.4f}, max={corrected.max():.4f}")

    return corrected
