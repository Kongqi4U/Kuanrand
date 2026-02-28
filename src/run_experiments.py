# -*- coding: utf-8 -*-
"""
完整实验矩阵: Exp1 Baseline / Exp2 +D2Co / Exp3 +D2Co+HTLNet

使用方法:
  python src/run_experiments.py           # 全部跑
  EPOCHS=3 python src/run_experiments.py  # 快速调试
"""

import os
import sys
import time
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_loader import (build_data, SPARSE_FEATURES, DENSE_FEATURES,
                          DATA_DIR, CACHE_DIR)
from models.deepfm import DeepFM
from models.htlnet import HTLNet
from d2co.pipeline import d2co_pipeline
from evaluate import evaluate_model, evaluate_htlnet


RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


# ============================================================
# 单任务训练 (DeepFM Baseline / +D2Co)
# ============================================================
def train_single(model, train_loader, val_loader, optimizer, criterion,
                 device, epochs=10, patience=3, save_name="model"):
    save_path = os.path.join(RESULTS_DIR, f"{save_name}.pt")
    best_auc = 0
    patience_counter = 0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        t0 = time.time()
        total_loss, n_batches = 0, 0

        for batch in train_loader:
            sparse = batch["sparse"].to(device)
            dense  = batch["dense"].to(device)
            label  = batch["label"].to(device)

            logit = model(sparse, dense).squeeze(-1)
            loss  = criterion(logit, label)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n_batches  += 1

        elapsed  = time.time() - t0
        avg_loss = total_loss / n_batches
        val_m    = evaluate_model(model, val_loader, device)

        print(f"  [{save_name}] Epoch {epoch}/{epochs} | "
              f"loss={avg_loss:.4f} | "
              f"val_AUC={val_m['auc']:.4f} | "
              f"val_LogLoss={val_m['logloss']:.4f} | "
              f"{elapsed:.1f}s")

        history.append({"epoch": epoch, "train_loss": avg_loss, **val_m})

        if val_m["auc"] > best_auc:
            best_auc = val_m["auc"]
            patience_counter = 0
            torch.save(model.state_dict(), save_path)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"  Early stopping at epoch {epoch}")
                break

    model.load_state_dict(torch.load(save_path, weights_only=True))
    return model, history


# ============================================================
# 多任务训练 (HTLNet)
# ============================================================
def train_htlnet(model, train_loader, val_loader, optimizer,
                 device, epochs=10, patience=3, save_name="model_htlnet",
                 w_click=1.0, w_lv=1.0, w_wt=0.5):
    """
    HTLNet 多任务训练

    三个 Loss:
        click     → BCEWithLogitsLoss
        long_view → BCEWithLogitsLoss
        watch_time → MSELoss (用 D2Co 校正后的 d2co_label)

    Early stopping 基于 click AUC (主任务)
    """
    save_path = os.path.join(RESULTS_DIR, f"{save_name}.pt")
    criterion_bce = nn.BCEWithLogitsLoss()
    criterion_mse = nn.MSELoss()

    best_click_auc = 0
    patience_counter = 0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        t0 = time.time()
        total_loss, n_batches = 0, 0

        for batch in train_loader:
            sparse     = batch["sparse"].to(device)
            dense      = batch["dense"].to(device)
            click_lbl  = batch["label"].to(device)        # is_click [B]
            lv_lbl     = batch["long_view"].to(device)    # long_view [B]
            wt_lbl     = batch["d2co_label"].to(device)   # D2Co 校正标签 [B]

            # 训练时传入真实标签给 LEU
            click_logit, lv_logit, wt_out = model(
                sparse, dense,
                click_label=click_lbl,
                lv_label=lv_lbl,
            )

            loss_click = criterion_bce(click_logit.squeeze(-1), click_lbl)
            loss_lv    = criterion_bce(lv_logit.squeeze(-1), lv_lbl)
            loss_wt    = criterion_mse(wt_out.squeeze(-1), wt_lbl)

            loss = w_click * loss_click + w_lv * loss_lv + w_wt * loss_wt

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n_batches  += 1

        elapsed  = time.time() - t0
        avg_loss = total_loss / n_batches

        # 评估三个任务
        val_m = evaluate_htlnet(model, val_loader, device)

        print(f"  [{save_name}] Epoch {epoch}/{epochs} | "
              f"loss={avg_loss:.4f} | "
              f"click_AUC={val_m['click_auc']:.4f} | "
              f"lv_AUC={val_m['lv_auc']:.4f} | "
              f"wt_NMAE={val_m['wt_nmae']:.4f} | "
              f"{elapsed:.1f}s")

        history.append({"epoch": epoch, "train_loss": avg_loss, **val_m})

        if val_m["click_auc"] > best_click_auc:
            best_click_auc = val_m["click_auc"]
            patience_counter = 0
            torch.save(model.state_dict(), save_path)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"  Early stopping at epoch {epoch}")
                break

    model.load_state_dict(torch.load(save_path, weights_only=True))
    return model, history


# ============================================================
# 主实验
# ============================================================
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    SAMPLE_N   = int(os.environ.get("SAMPLE_N", 3_000_000))
    EPOCHS     = int(os.environ.get("EPOCHS", 10))
    BATCH_SIZE = int(os.environ.get("BATCH_SIZE", 4096))
    LR         = float(os.environ.get("LR", 1e-3))

    print(f"Config: SAMPLE_N={SAMPLE_N}, EPOCHS={EPOCHS}, "
          f"BATCH_SIZE={BATCH_SIZE}, LR={LR}")

    # ========== 数据 ==========
    train_loader, val_loader, test_loader, feature_info = build_data(
        sample_std_n=SAMPLE_N, batch_size=BATCH_SIZE
    )
    model_kwargs = dict(
        sparse_nuniques=feature_info["sparse_nuniques"],
        embed_dim=16,
        num_dense=len(DENSE_FEATURES),
        dnn_hidden=(256, 128),
        dropout=0.2,
    )

    all_results = {}

    # ========== Exp 1: DeepFM Baseline ==========
    print("\n" + "=" * 60)
    print("Experiment 1: DeepFM Baseline (BCE + is_click)")
    print("=" * 60)

    model1 = DeepFM(**model_kwargs).to(device)
    opt1   = torch.optim.Adam(model1.parameters(), lr=LR)
    model1, _ = train_single(
        model1, train_loader, val_loader, opt1,
        nn.BCEWithLogitsLoss(), device,
        epochs=EPOCHS, patience=3, save_name="exp1_baseline",
    )
    # 无偏测试: 用 long_view 作 ground truth
    test1 = evaluate_model(model1, test_loader, device, use_long_view=True)
    all_results["exp1_baseline"] = test1
    print(f"  [Test] click_AUC={test1['auc']:.4f}, LogLoss={test1['logloss']:.4f}")

    # ========== D2Co 标签校正 ==========
    print("\n--- Applying D2Co label correction ---")
    train_ds = train_loader.dataset
    val_ds   = val_loader.dataset

    df_train_d2co = pd.DataFrame({
        "play_time_ms": train_ds.wtp.numpy(),
        "duration_ms":  train_ds.duration.numpy(),
    })
    df_val_d2co = pd.DataFrame({
        "play_time_ms": val_ds.wtp.numpy(),
        "duration_ms":  val_ds.duration.numpy(),
    })

    corrected_train = d2co_pipeline(df_train_d2co, alpha=-0.05, n_bins=50)
    corrected_val   = d2co_pipeline(df_val_d2co,   alpha=-0.05, n_bins=50)

    # 也对 test set 做 D2Co (用于 HTLNet watch_time NMAE 评估)
    test_ds = test_loader.dataset
    df_test_d2co = pd.DataFrame({
        "play_time_ms": test_ds.wtp.numpy(),
        "duration_ms":  test_ds.duration.numpy(),
    })
    corrected_test = d2co_pipeline(df_test_d2co, alpha=-0.05, n_bins=50)
    test_ds.d2co_label = torch.FloatTensor(corrected_test)

    # 更新 label (单任务 BCE 用) 和 d2co_label (HTLNet watch_time 用)
    train_ds.label      = torch.FloatTensor(corrected_train)
    train_ds.d2co_label = torch.FloatTensor(corrected_train)
    val_ds.label        = torch.FloatTensor(corrected_val)
    val_ds.d2co_label   = torch.FloatTensor(corrected_val)
    print("  D2Co label correction done.")

    # ========== Exp 2: DeepFM + D2Co ==========
    print("\n" + "=" * 60)
    print("Experiment 2: DeepFM + D2Co (BCE + corrected labels)")
    print("=" * 60)

    model2 = DeepFM(**model_kwargs).to(device)
    opt2   = torch.optim.Adam(model2.parameters(), lr=LR)
    model2, _ = train_single(
        model2, train_loader, val_loader, opt2,
        nn.BCEWithLogitsLoss(), device,
        epochs=EPOCHS, patience=3, save_name="exp2_d2co",
    )
    test2 = evaluate_model(model2, test_loader, device, use_long_view=True)
    all_results["exp2_d2co"] = test2
    print(f"  [Test] click_AUC={test2['auc']:.4f}, LogLoss={test2['logloss']:.4f}")

    # ========== Exp 3: HTLNet + D2Co ==========
    print("\n" + "=" * 60)
    print("Experiment 3: HTLNet + D2Co (3-task: BCE + BCE + MSE)")
    print("=" * 60)

    backbone3 = DeepFM(**model_kwargs).to(device)
    model3    = HTLNet(backbone3, hidden_dim=128, leu_dim=32, tower_hidden=64).to(device)
    opt3      = torch.optim.Adam(model3.parameters(), lr=LR)

    model3, _ = train_htlnet(
        model3, train_loader, val_loader, opt3, device,
        epochs=EPOCHS, patience=3, save_name="exp3_htlnet",
        w_click=1.0, w_lv=1.0, w_wt=0.5,
    )
    test3 = evaluate_htlnet(model3, test_loader, device, use_long_view_as_gt=True)
    all_results["exp3_htlnet"] = test3
    print(f"  [Test] click_AUC={test3['click_auc']:.4f}, "
          f"lv_AUC={test3['lv_auc']:.4f}, "
          f"wt_NMAE={test3['wt_nmae']:.4f}")

    # ========== 汇总 ==========
    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    print(f"{'Model':<25} {'click_AUC':>10} {'lv_AUC':>8} {'wt_NMAE':>9} {'LogLoss':>9}")
    print("-" * 65)

    def fmt(name, m):
        click_auc = m.get("click_auc", m.get("auc", "-"))
        lv_auc    = m.get("lv_auc", "-")
        wt_nmae   = m.get("wt_nmae", "-")
        logloss   = m.get("logloss", "-")
        ca  = f"{click_auc:.4f}" if isinstance(click_auc, float) else click_auc
        la  = f"{lv_auc:.4f}"   if isinstance(lv_auc, float)    else lv_auc
        wn  = f"{wt_nmae:.4f}"  if isinstance(wt_nmae, float)   else wt_nmae
        ll  = f"{logloss:.4f}"  if isinstance(logloss, float)   else logloss
        print(f"{name:<25} {ca:>10} {la:>8} {wn:>9} {ll:>9}")

    fmt("DeepFM (Baseline)", all_results["exp1_baseline"])
    fmt("DeepFM + D2Co",     all_results["exp2_d2co"])
    fmt("HTLNet + D2Co",     all_results["exp3_htlnet"])

    results_path = os.path.join(RESULTS_DIR, "experiment_results.json")

    def to_serializable(obj):
        if isinstance(obj, dict):
            return {k: to_serializable(v) for k, v in obj.items()}
        if hasattr(obj, 'item'):  # numpy scalar
            return obj.item()
        return float(obj) if isinstance(obj, (np.floating,)) else obj

    with open(results_path, "w") as f:
        json.dump(to_serializable(all_results), f, indent=2)
    print(f"\nResults saved to {results_path}")


if __name__ == "__main__":
    main()
