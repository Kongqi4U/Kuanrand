# -*- coding: utf-8 -*-
"""
评估模块: AUC, LogLoss (单任务), click/lv AUC + watch_time NMAE (多任务)
"""

import torch
import numpy as np
from sklearn.metrics import roc_auc_score, log_loss


@torch.no_grad()
def evaluate_model(model, loader, device, use_long_view=False):
    """
    单任务模型评估 (DeepFM Baseline / +D2Co)

    Args:
        use_long_view: True 时用 long_view 作为 ground truth (无偏评估)
                       False 时用 batch["label"] (is_click 或 D2Co 校正标签)
    Returns:
        {"auc": float, "logloss": float}
    """
    model.eval()
    all_preds = []
    all_labels = []

    for batch in loader:
        sparse = batch["sparse"].to(device)
        dense  = batch["dense"].to(device)

        label = batch["long_view"] if use_long_view else batch["label"]

        logit = model(sparse, dense).squeeze(-1).cpu()
        pred  = torch.sigmoid(logit).numpy()

        all_preds.append(pred)
        all_labels.append(label.numpy())

    all_preds  = np.clip(np.concatenate(all_preds), 1e-7, 1 - 1e-7)
    all_labels = np.concatenate(all_labels)

    # D2Co 标签是连续的, 用 0.5 阈值二值化
    binary_labels = (all_labels > 0.5).astype(float)

    if binary_labels.sum() == 0 or binary_labels.sum() == len(binary_labels):
        return {"auc": 0.5, "logloss": 1.0}

    return {
        "auc":     roc_auc_score(binary_labels, all_preds),
        "logloss": log_loss(binary_labels, all_preds),
    }


@torch.no_grad()
def evaluate_htlnet(model, loader, device, use_long_view_as_gt=False):
    """
    HTLNet 多任务评估

    Args:
        use_long_view_as_gt: True 时用 long_view 作为 click 和 lv 的 ground truth
                             （在随机曝光 test set 上做无偏评估时使用）
    Returns:
        {
            "click_auc":  float,  # click 任务 AUC
            "lv_auc":     float,  # long_view 任务 AUC
            "wt_nmae":    float,  # watch_time NMAE = MAE / mean(y_true)
            "wt_mae":     float,  # watch_time MAE
        }
    """
    model.eval()
    all_click_preds, all_click_labels = [], []
    all_lv_preds,    all_lv_labels    = [], []
    all_wt_preds,    all_wt_labels    = [], []

    for batch in loader:
        sparse = batch["sparse"].to(device)
        dense  = batch["dense"].to(device)

        # 推理时不传 click_label/lv_label (用预测概率驱动 LEU)
        click_logit, lv_logit, wt_out = model(sparse, dense)

        click_pred = torch.sigmoid(click_logit).squeeze(-1).cpu().numpy()
        lv_pred    = torch.sigmoid(lv_logit).squeeze(-1).cpu().numpy()
        wt_pred    = wt_out.squeeze(-1).cpu().numpy()

        all_click_preds.append(click_pred)
        # 无偏评估时用 long_view 作 GT，否则用 is_click
        click_gt = batch["long_view"] if use_long_view_as_gt else batch["label"]
        all_click_labels.append(click_gt.numpy())

        all_lv_preds.append(lv_pred)
        all_lv_labels.append(batch["long_view"].numpy())

        all_wt_preds.append(wt_pred)
        all_wt_labels.append(batch["d2co_label"].numpy())     # D2Co 校正标签

    all_click_preds  = np.clip(np.concatenate(all_click_preds), 1e-7, 1 - 1e-7)
    all_click_labels = np.concatenate(all_click_labels)
    all_lv_preds     = np.clip(np.concatenate(all_lv_preds), 1e-7, 1 - 1e-7)
    all_lv_labels    = np.concatenate(all_lv_labels)
    all_wt_preds     = np.concatenate(all_wt_preds)
    all_wt_labels    = np.concatenate(all_wt_labels)

    # Click AUC
    click_bin = (all_click_labels > 0.5).astype(float)
    if click_bin.sum() == 0 or click_bin.sum() == len(click_bin):
        click_auc = 0.5
    else:
        click_auc = roc_auc_score(click_bin, all_click_preds)

    # Long-view AUC
    lv_bin = (all_lv_labels > 0.5).astype(float)
    if lv_bin.sum() == 0 or lv_bin.sum() == len(lv_bin):
        lv_auc = 0.5
    else:
        lv_auc = roc_auc_score(lv_bin, all_lv_preds)

    # Watch-time NMAE (归一化 MAE, 与 HTLNet 论文一致)
    mae  = np.abs(all_wt_preds - all_wt_labels).mean()
    nmae = mae / (all_wt_labels.mean() + 1e-8)

    return {
        "click_auc": click_auc,
        "lv_auc":    lv_auc,
        "wt_nmae":   nmae,
        "wt_mae":    mae,
    }
