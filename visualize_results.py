# -*- coding: utf-8 -*-
"""
可视化实验结果
"""

import json
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # 无 GUI 后端

# 读取结果
with open('results/experiment_results.json', 'r') as f:
    results = json.load(f)

# 绘制对比图
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

models = list(results.keys())
aucs = [results[m]['auc'] for m in models]
logloss = [results[m]['logloss'] for m in models]

# AUC 对比
ax1.bar(models, aucs, color=['#3498db', '#e74c3c', '#2ecc71'])
ax1.set_ylabel('AUC', fontsize=12)
ax1.set_title('Test AUC Comparison', fontsize=14, fontweight='bold')
ax1.set_ylim([0.45, 0.55])
ax1.grid(axis='y', alpha=0.3)
for i, v in enumerate(aucs):
    ax1.text(i, v + 0.002, f'{v:.4f}', ha='center', fontsize=10)

# LogLoss 对比
ax2.bar(models, logloss, color=['#3498db', '#e74c3c', '#2ecc71'])
ax2.set_ylabel('LogLoss', fontsize=12)
ax2.set_title('Test LogLoss Comparison (Lower is Better)', fontsize=14, fontweight='bold')
ax2.grid(axis='y', alpha=0.3)
for i, v in enumerate(logloss):
    ax2.text(i, v + 0.1, f'{v:.4f}', ha='center', fontsize=10)

plt.tight_layout()
plt.savefig('results/experiment_comparison.png', dpi=150, bbox_inches='tight')
print('Saved to results/experiment_comparison.png')

# 打印改进幅度
print("\n=== Improvement Analysis ===")
baseline_auc = results['baseline']['auc']
baseline_ll = results['baseline']['logloss']

for model in ['d2co', 'd2co_cqe']:
    auc_delta = results[model]['auc'] - baseline_auc
    ll_delta = results[model]['logloss'] - baseline_ll
    ll_improve = (baseline_ll - results[model]['logloss']) / baseline_ll * 100
    print(f"\n{model}:")
    print(f"  AUC: {results[model]['auc']:.4f} ({auc_delta:+.4f})")
    print(f"  LogLoss: {results[model]['logloss']:.4f} ({ll_delta:+.4f}, {ll_improve:.1f}% better)")
