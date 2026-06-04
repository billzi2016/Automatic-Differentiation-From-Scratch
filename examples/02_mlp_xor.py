"""
examples/02_mlp_xor.py
用两层 MLP 拟合 XOR 问题。

XOR 真值表：
  x1  x2  y
   0   0  0
   0   1  1
   1   0  1
   1   1  0

XOR 不是线性可分的，需要隐藏层。
网络结构：Linear(2→4) → ReLU → Linear(4→1) → Sigmoid
损失函数：二元交叉熵
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
from autograd.tensor import Tensor
from nn.layers import Linear, ReLU, Sigmoid, Sequential
from nn.loss import binary_cross_entropy
from autograd.optim import Adam

# 固定随机种子保证结果可复现
np.random.seed(0)

# ── 数据集 ────────────────────────────────────────────────────
X = Tensor(np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float64))
y = Tensor(np.array([[0], [1], [1], [0]], dtype=np.float64))

# ── 模型定义 ──────────────────────────────────────────────────
model = Sequential([
    Linear(2, 4),
    ReLU(),
    Linear(4, 1),
    Sigmoid(),
])

optimizer = Adam(model.parameters(), lr=0.05)

print("训练 XOR 问题（MLP，Adam 优化器）")
print("-" * 40)

# ── 训练循环 ──────────────────────────────────────────────────
for epoch in range(2001):
    # 前向传播
    pred = model(X)

    # 计算损失
    loss = binary_cross_entropy(pred, y)

    # 反向传播
    optimizer.zero_grad()
    loss.backward()

    # 参数更新
    optimizer.step()

    if epoch % 200 == 0:
        # 预测类别（> 0.5 → 1）
        correct = ((pred.data > 0.5).astype(float) == y.data).all()
        print(f"Epoch {epoch:4d} | Loss: {loss.item():.4f} | 全部正确: {correct}")

# ── 最终结果 ──────────────────────────────────────────────────
print("\n最终预测：")
final_pred = model(X)
for i, (xi, yi, pi) in enumerate(zip(X.data, y.data, final_pred.data)):
    label = 1 if pi[0] > 0.5 else 0
    print(f"  输入 {xi.astype(int)} → 预测概率 {pi[0]:.4f} → 预测类别 {label}（真实 {int(yi[0])}）")
