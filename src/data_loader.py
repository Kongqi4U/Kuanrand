# -*- coding: utf-8 -*-
"""
KuaiRand-27K 数据加载与特征工程
"""

import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import torch
from torch.utils.data import Dataset, DataLoader
import pickle

# ============================================================
# 路径配置
# ============================================================
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_DIR, "data", "KuaiRand-27K", "data")
CACHE_DIR = os.path.join(PROJECT_DIR, "data", "cache")
os.makedirs(CACHE_DIR, exist_ok=True)


# ============================================================
# 1. 原始数据加载
# ============================================================
def load_interactions(sample_std_n=3_000_000, seed=42):
    """加载交互日志: standard log 采样 + random log 全量"""
    print("[1/4] Loading interaction logs...")

    # random log 全量加载 (约 120 万行, 用于无偏测试)
    df_rand = pd.read_csv(os.path.join(DATA_DIR, "log_random_4_22_to_5_08_27k.csv"))
    print(f"  random log: {df_rand.shape}")

    # standard log 采样 (从 part1 取前 N 行, 用于训练+验证)
    df_std = pd.read_csv(
        os.path.join(DATA_DIR, "log_standard_4_08_to_4_21_27k_part1.csv"),
        nrows=sample_std_n,
    )
    print(f"  standard log (sampled): {df_std.shape}")

    return df_std, df_rand


def load_user_features():
    """加载用户特征 (27K 行, 全量)"""
    print("[2/4] Loading user features...")
    df = pd.read_csv(os.path.join(DATA_DIR, "user_features_27k.csv"))
    print(f"  user features: {df.shape}")
    return df


def load_video_features(video_ids):
    """加载视频基础特征, 只保留出现在交互日志中的视频"""
    print("[3/4] Loading video features (chunked)...")
    chunks = []
    video_id_set = set(video_ids)
    n_chunks = 0
    for chunk in pd.read_csv(
        os.path.join(DATA_DIR, "video_features_basic_27k.csv"),
        chunksize=2_000_000,
        usecols=["video_id", "author_id", "video_type", "video_duration",
                 "tag", "music_type"],
    ):
        filtered = chunk[chunk["video_id"].isin(video_id_set)]
        if len(filtered) > 0:
            chunks.append(filtered)
        n_chunks += 1
        if n_chunks % 5 == 0:
            print(f"    ... processed {n_chunks} chunks")
    df = pd.concat(chunks, ignore_index=True).drop_duplicates(subset=["video_id"])
    print(f"  video features (filtered): {df.shape}")
    return df


# ============================================================
# 2. 特征工程
# ============================================================

# 离散特征 (LabelEncode -> Embedding)
SPARSE_FEATURES = [
    "user_id", "video_id", "author_id",
    "video_type", "tag", "music_type",
    "user_active_degree",
    "follow_user_num_range", "fans_user_num_range",
    "friend_user_num_range", "register_days_range",
]

# 连续特征 (标准化)
DENSE_FEATURES = [
    "follow_user_num", "fans_user_num", "friend_user_num",
    "register_days", "video_duration",
    "onehot_feat0", "onehot_feat1", "onehot_feat2", "onehot_feat3",
    "onehot_feat4", "onehot_feat5", "onehot_feat6", "onehot_feat7",
    "onehot_feat8", "onehot_feat9", "onehot_feat10", "onehot_feat11",
    "onehot_feat12", "onehot_feat13", "onehot_feat14", "onehot_feat15",
    "onehot_feat16", "onehot_feat17",
]

# 标签
LABEL_CTR = "is_click"
LABEL_WTP = "play_time_ms"
LABEL_LONGVIEW = "long_view"


def merge_features(df_log, df_user, df_video):
    """将交互日志与用户/视频特征表 join"""
    df = df_log.merge(df_user, on="user_id", how="left")
    df = df.merge(df_video, on="video_id", how="left")
    return df


def process_features(df_train, df_val, df_test):
    """
    特征处理: 离散特征 LabelEncode, 连续特征填充+标准化
    在 train 上 fit, 在 val/test 上 transform
    返回: (df_train, df_val, df_test, feature_info)
    """
    print("[4/4] Processing features...")
    label_encoders = {}
    sparse_nuniques = {}

    # --- 离散特征 ---
    for feat in SPARSE_FEATURES:
        le = LabelEncoder()
        # 合并所有数据 fit, 未知类别统一编为 0
        all_vals = pd.concat([
            df_train[feat].astype(str),
            df_val[feat].astype(str),
            df_test[feat].astype(str),
        ]).fillna("__MISSING__")
        le.fit(all_vals)
        label_encoders[feat] = le

        for df in [df_train, df_val, df_test]:
            df[feat] = le.transform(df[feat].astype(str).fillna("__MISSING__"))

        sparse_nuniques[feat] = len(le.classes_)

    # --- 连续特征 ---
    # 填充缺失值
    for feat in DENSE_FEATURES:
        fill_val = df_train[feat].median()
        for df in [df_train, df_val, df_test]:
            df[feat] = df[feat].fillna(fill_val)

    # 标准化 (train 上计算 mean/std)
    dense_stats = {}
    for feat in DENSE_FEATURES:
        mean = df_train[feat].mean()
        std = df_train[feat].std() + 1e-8
        dense_stats[feat] = (mean, std)
        for df in [df_train, df_val, df_test]:
            df[feat] = (df[feat] - mean) / std

    feature_info = {
        "sparse_features": SPARSE_FEATURES,
        "dense_features": DENSE_FEATURES,
        "sparse_nuniques": sparse_nuniques,
        "label_encoders": label_encoders,
        "dense_stats": dense_stats,
    }
    print(f"  Sparse features: {len(SPARSE_FEATURES)}, "
          f"Dense features: {len(DENSE_FEATURES)}")
    print(f"  Sparse nuniques: {sparse_nuniques}")

    return df_train, df_val, df_test, feature_info


# ============================================================
# 3. 数据划分
# ============================================================
def split_data(df_std, df_rand, val_ratio=0.15):
    """
    按时间戳划分:
    - train: standard log 的前 85%
    - val: standard log 的后 15%
    - test: random log 全量 (无偏评估)
    """
    df_std = df_std.sort_values("time_ms").reset_index(drop=True)
    split_idx = int(len(df_std) * (1 - val_ratio))

    df_train = df_std.iloc[:split_idx].copy()
    df_val = df_std.iloc[split_idx:].copy()
    df_test = df_rand.copy()

    print(f"  Split: train={len(df_train)}, val={len(df_val)}, test={len(df_test)}")
    return df_train, df_val, df_test


# ============================================================
# 4. PyTorch Dataset
# ============================================================
class CTRDataset(Dataset):
    """CTR/WTP 数据集"""

    def __init__(self, df, sparse_features, dense_features,
                 label_col="is_click", wtp_col="play_time_ms",
                 duration_col="duration_ms"):
        self.sparse = torch.LongTensor(df[sparse_features].values.copy())
        self.dense = torch.FloatTensor(df[dense_features].values.copy())
        self.label = torch.FloatTensor(df[label_col].values.copy())

        # WTP 相关 (D2Co 用)
        if wtp_col in df.columns:
            self.wtp = torch.FloatTensor(df[wtp_col].values.copy())
        else:
            self.wtp = torch.zeros(len(df))

        if duration_col in df.columns:
            self.duration = torch.FloatTensor(df[duration_col].values.copy())
        else:
            self.duration = torch.zeros(len(df))

        # long_view ground truth (HTLNet Task 2 标签)
        if LABEL_LONGVIEW in df.columns:
            self.long_view = torch.FloatTensor(df[LABEL_LONGVIEW].values.copy())
        else:
            self.long_view = torch.zeros(len(df))

        # D2Co 校正后的 watch_time 标签 (初始与原始 wtp 相同, D2Co pipeline 会覆盖)
        if "d2co_label" in df.columns:
            self.d2co_label = torch.FloatTensor(df["d2co_label"].values.copy())
        else:
            self.d2co_label = self.wtp.clone()

    def __len__(self):
        return len(self.label)

    def __getitem__(self, idx):
        return {
            "sparse": self.sparse[idx],
            "dense": self.dense[idx],
            "label": self.label[idx],          # is_click (HTLNet Task 1)
            "long_view": self.long_view[idx],  # long_view (HTLNet Task 2)
            "d2co_label": self.d2co_label[idx], # D2Co watch_time (HTLNet Task 3)
            "wtp": self.wtp[idx],
            "duration": self.duration[idx],
        }


# ============================================================
# 5. 主流程: 一键构建数据
# ============================================================
def build_data(sample_std_n=3_000_000, batch_size=4096, seed=42,
               use_cache=True):
    """
    一键构建数据 pipeline, 返回 DataLoader 和 feature_info
    """
    cache_path = os.path.join(CACHE_DIR, f"data_cache_n{sample_std_n}.pkl")

    if use_cache and os.path.exists(cache_path):
        print(f"Loading cached data from {cache_path}")
        with open(cache_path, "rb") as f:
            cached = pickle.load(f)
        feature_info = cached["feature_info"]
        train_tensors = cached["train_tensors"]
        val_tensors = cached["val_tensors"]
        test_tensors = cached["test_tensors"]

        train_ds = CTRDataset.__new__(CTRDataset)
        val_ds = CTRDataset.__new__(CTRDataset)
        test_ds = CTRDataset.__new__(CTRDataset)
        for ds, tensors in [(train_ds, train_tensors), (val_ds, val_tensors),
                            (test_ds, test_tensors)]:
            for k, v in tensors.items():
                setattr(ds, k, v)
            # 兼容旧缓存: 若无 d2co_label 则用 wtp 初始化
            if not hasattr(ds, 'd2co_label'):
                ds.d2co_label = ds.wtp.clone()
    else:
        # 加载原始数据
        df_std, df_rand = load_interactions(sample_std_n, seed)
        df_user = load_user_features()

        # 收集所有 video_id
        all_video_ids = pd.concat([df_std["video_id"], df_rand["video_id"]]).unique()
        df_video = load_video_features(all_video_ids)

        # 划分
        df_train, df_val, df_test = split_data(df_std, df_rand)

        # 合并特征
        df_train = merge_features(df_train, df_user, df_video)
        df_val = merge_features(df_val, df_user, df_video)
        df_test = merge_features(df_test, df_user, df_video)

        # 数据清洗: 过滤异常 play_time
        for df in [df_train, df_val, df_test]:
            mask = (df["play_time_ms"] >= 0)
            bad = (~mask).sum()
            if bad > 0:
                print(f"  Filtered {bad} rows with invalid play_time_ms")
            df.drop(df[~mask].index, inplace=True)

        # 特征处理
        df_train, df_val, df_test, feature_info = process_features(
            df_train, df_val, df_test
        )

        # 构建 Dataset
        train_ds = CTRDataset(df_train, SPARSE_FEATURES, DENSE_FEATURES)
        val_ds = CTRDataset(df_val, SPARSE_FEATURES, DENSE_FEATURES)
        test_ds = CTRDataset(df_test, SPARSE_FEATURES, DENSE_FEATURES)

        # 缓存 (存 tensor 字典, 避免 pickle 反序列化问题)
        def _ds_to_dict(ds):
            return {k: getattr(ds, k) for k in
                    ["sparse", "dense", "label", "wtp", "duration", "long_view", "d2co_label"]}

        with open(cache_path, "wb") as f:
            pickle.dump({
                "feature_info": feature_info,
                "train_tensors": _ds_to_dict(train_ds),
                "val_tensors": _ds_to_dict(val_ds),
                "test_tensors": _ds_to_dict(test_ds),
            }, f)
        print(f"Data cached to {cache_path}")

    # DataLoader
    pin = torch.cuda.is_available()
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=0, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=0, pin_memory=pin)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             num_workers=0, pin_memory=pin)

    print(f"\nDataLoaders ready:")
    print(f"  train: {len(train_ds)} samples, {len(train_loader)} batches")
    print(f"  val:   {len(val_ds)} samples, {len(val_loader)} batches")
    print(f"  test:  {len(test_ds)} samples, {len(test_loader)} batches")

    return train_loader, val_loader, test_loader, feature_info


if __name__ == "__main__":
    train_loader, val_loader, test_loader, feature_info = build_data(
        sample_std_n=3_000_000, batch_size=4096
    )
    # 验证一个 batch
    batch = next(iter(train_loader))
    print(f"\nSample batch:")
    for k, v in batch.items():
        print(f"  {k}: {v.shape}, dtype={v.dtype}")
