# -*- coding: utf-8 -*-
"""
训练主循环: 支持 DeepFM Baseline / +D2Co / +D2Co+CQE
"""

import os
import sys
import time
import torch
import torch.nn as nn
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_loader import build_data, SPARSE_FEATURES, DENSE_FEATURES
from models.deepfm import DeepFM
from evaluate import evaluate_model


def train_one_epoch(model, loader, optimizer, criterion, device, epoch):
    model.train()
    total_loss = 0
    n_batches = 0

    for batch in loader:
        sparse = batch["sparse"].to(device)
        dense = batch["dense"].to(device)
        label = batch["label"].to(device)

        logit = model(sparse, dense).squeeze(-1)  # [B]
        loss = criterion(logit, label)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    avg_loss = total_loss / n_batches
    return avg_loss


def train(model, train_loader, val_loader, test_loader,
          device, epochs=10, lr=1e-3, patience=3,
          save_path="results/best_model.pt"):
    """完整训练流程"""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()
    model.to(device)

    best_auc = 0
    patience_counter = 0

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion,
                                     device, epoch)
        elapsed = time.time() - t0

        # 验证
        val_metrics = evaluate_model(model, val_loader, device)
        print(f"Epoch {epoch}/{epochs} | "
              f"train_loss={train_loss:.4f} | "
              f"val_AUC={val_metrics['auc']:.4f} | "
              f"val_LogLoss={val_metrics['logloss']:.4f} | "
              f"time={elapsed:.1f}s")

        # Early stopping
        if val_metrics["auc"] > best_auc:
            best_auc = val_metrics["auc"]
            patience_counter = 0
            torch.save(model.state_dict(), save_path)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch}")
                break

    # 加载最优模型, 在 test set 上评估
    model.load_state_dict(torch.load(save_path, weights_only=True))
    test_metrics = evaluate_model(model, test_loader, device)
    print(f"\n=== Test Results (unbiased) ===")
    for k, v in test_metrics.items():
        print(f"  {k}: {v:.4f}")

    return test_metrics


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # 构建数据
    train_loader, val_loader, test_loader, feature_info = build_data(
        sample_std_n=3_000_000, batch_size=4096
    )

    # 构建模型
    model = DeepFM(
        sparse_nuniques=feature_info["sparse_nuniques"],
        embed_dim=16,
        num_dense=len(DENSE_FEATURES),
        dnn_hidden=(256, 128),
        dropout=0.2,
    )
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {n_params:,}")

    # 训练
    test_metrics = train(
        model, train_loader, val_loader, test_loader,
        device=device, epochs=10, lr=1e-3, patience=3,
        save_path="results/deepfm_baseline.pt",
    )


if __name__ == "__main__":
    main()
