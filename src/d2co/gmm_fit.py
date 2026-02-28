# -*- coding: utf-8 -*-
"""
D2Co: Duration-wise GMM 拟合 + 标签校正
论文: Uncovering User Interest from Biased and Noised Watch Time (RecSys 2023)
"""

import numpy as np
from sklearn.mixture import GaussianMixture


def fit_duration_gmm(play_times, n_components=2):
    """
    对单个 duration bin 内的 play_time 拟合 2-component GMM
    返回: (w_plus, w_minus) 即感兴趣/不感兴趣的均值
    """
    if len(play_times) < 10:
        median = np.median(play_times)
        return median * 1.2, median * 0.5

    X = play_times.reshape(-1, 1)
    gmm = GaussianMixture(n_components=n_components, random_state=42,
                           max_iter=100)
    gmm.fit(X)

    means = gmm.means_.flatten()
    # 较大均值 = 感兴趣组, 较小均值 = 不感兴趣组
    w_plus = means.max()
    w_minus = means.min()

    # 安全检查: 避免 w_plus == w_minus
    if w_plus - w_minus < 1e-6:
        w_plus = w_minus + 1.0

    return w_plus, w_minus
