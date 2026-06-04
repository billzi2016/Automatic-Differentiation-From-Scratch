"""
examples/03_mnist_lite.py
在 sklearn 手写数字数据集（Digits）上训练多层感知器。

数据集说明：
  - sklearn.datasets.load_digits()
  - 1797 张 8×8 灰度图（64 个特征），共 10 类（数字 0-9）
  - 无需下载，sklearn 内置

网络结构：Linear(64→128) → ReLU → Linear(128→64) → ReLU → Linear(64→10)
损失函数：交叉熵（从 logits 直接计算）
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from autograd.tensor import Tensor
from nn.layers import Linear, ReLU, Sequential
from nn.loss import cross_entropy_loss
from autograd.optim import Adam

np.random.seed(42)

# ── 数据准备 ──────────────────────────────────────────────────
digits = load_digits()
X_raw, y_raw = digits.data, digits.target  # (1797, 64), (1797,)

# 标准化：均值为 0，方差为 1（加速收敛）
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_raw)

# 划分训练集/测试集（80% / 20%）
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_raw, test_size=0.2, random_state=42, stratify=y_raw
)

print(f"数据集：Digits（sklearn 内置）")
print(f"  训练集：{X_train.shape[0]} 样本，测试集：{X_test.shape[0]} 样本")
print(f"  特征维度：{X_train.shape[1]}，类别数：10")

# ── 模型定义 ──────────────────────────────────────────────────
model = Sequential([
    Linear(64, 128),
    ReLU(),
    Linear(128, 64),
    ReLU(),
    Linear(64, 10),   # 输出为 logits，不加 Softmax（cross_entropy_loss 内部处理）
])

optimizer = Adam(model.parameters(), lr=0.001)

# ── 训练 ──────────────────────────────────────────────────────
EPOCHS = 100
BATCH_SIZE = 64

print(f"\n开始训练（epochs={EPOCHS}, batch_size={BATCH_SIZE}）")
print("-" * 50)

n_train = X_train.shape[0]

for epoch in range(1, EPOCHS + 1):
    # 每个 epoch 随机打乱数据
    idx = np.random.permutation(n_train)
    X_shuffled = X_train[idx]
    y_shuffled = y_train[idx]

    epoch_loss = 0.0
    n_batches = 0

    for start in range(0, n_train, BATCH_SIZE):
        X_batch = Tensor(X_shuffled[start:start + BATCH_SIZE])
        y_batch = y_shuffled[start:start + BATCH_SIZE]

        # 前向
        logits = model(X_batch)
        loss = cross_entropy_loss(logits, y_batch)

        # 反向
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()
        n_batches += 1

    # 每 10 个 epoch 打印一次
    if epoch % 10 == 0:
        # 测试集准确率
        X_test_t = Tensor(X_test)
        test_logits = model(X_test_t)
        test_preds = test_logits.data.argmax(axis=1)
        test_acc = (test_preds == y_test).mean() * 100

        # 训练集准确率
        X_train_t = Tensor(X_train)
        train_logits = model(X_train_t)
        train_preds = train_logits.data.argmax(axis=1)
        train_acc = (train_preds == y_train).mean() * 100

        avg_loss = epoch_loss / n_batches
        print(f"Epoch {epoch:3d} | Loss: {avg_loss:.4f} | "
              f"训练准确率: {train_acc:.1f}% | 测试准确率: {test_acc:.1f}%")

# ── 最终评估 ──────────────────────────────────────────────────
X_test_t = Tensor(X_test)
final_logits = model(X_test_t)
final_preds = final_logits.data.argmax(axis=1)
final_acc = (final_preds == y_test).mean() * 100

print(f"\n最终测试准确率：{final_acc:.2f}%")
if final_acc >= 90.0:
    print("✓ 达到目标（≥90%）")
else:
    print(f"✗ 未达到目标（90%），当前 {final_acc:.2f}%")
