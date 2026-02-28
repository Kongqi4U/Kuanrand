# -*- coding: utf-8 -*-
"""KuaiRand-27K 数据探索脚本"""

import pandas as pd

DATA_DIR = "data/KuaiRand-27K/data"

def peek(name, path, nrows=5000):
    """快速预览一张表"""
    print(f"\n{'='*60}")
    print(f"[{name}]: {path}")
    print('='*60)
    df = pd.read_csv(f"{DATA_DIR}/{path}", nrows=nrows)
    print(f"shape (前{nrows}行): {df.shape}")
    print(f"\n列名 ({len(df.columns)}个):\n{df.columns.tolist()}")
    print(f"\n数据类型:\n{df.dtypes}")
    print(f"\n前3行:\n{df.head(3)}")
    print(f"\n基本统计:\n{df.describe()}")
    print(f"\n缺失值:\n{df.isnull().sum()}")
    return df

# 1. 随机曝光日志（小，全量可读）
df_rand = peek("随机曝光日志", "log_random_4_22_to_5_08_27k.csv")

# 2. 常规推荐日志（只读前5000行）
df_std = peek("常规推荐日志", "log_standard_4_08_to_4_21_27k_part1.csv")

# 3. 用户特征（小，全量可读）
df_user = peek("用户特征", "user_features_27k.csv", nrows=None)

# 4. 视频基础特征
df_video = peek("视频基础特征", "video_features_basic_27k.csv")

# 5. 视频统计特征
df_video_stat = peek("视频统计特征", "video_features_statistic_27k_part1.csv")
