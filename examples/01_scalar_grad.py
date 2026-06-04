"""
examples/01_scalar_grad.py
演示最基础的自动微分：标量链式求导。

目标：通过一个简单表达式 z = (x + y) * (x - y)，
观察 ∂z/∂x 和 ∂z/∂y 的计算过程。

手动推导验证：
  z = (x+y)(x-y) = x^2 - y^2
  ∂z/∂x = 2x，∂z/∂y = -2y
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from autograd.tensor import Tensor

print("=" * 50)
print("示例 1：标量链式求导")
print("=" * 50)

# 创建输入张量，requires_grad=True 表示需要计算梯度
x = Tensor(3.0, requires_grad=True)
y = Tensor(2.0, requires_grad=True)

# 前向计算，同时构建计算图
a = x + y        # a = 5.0
b = x - y        # b = 1.0
z = a * b        # z = 5.0（即 x^2 - y^2 = 9 - 4 = 5）

print(f"\n前向计算：")
print(f"  x = {x.item()}, y = {y.item()}")
print(f"  a = x + y = {a.item()}")
print(f"  b = x - y = {b.item()}")
print(f"  z = a * b = {z.item()}")

# 反向传播：从 z 出发，沿计算图逆向传播梯度
z.backward()

print(f"\n反向传播后的梯度：")
print(f"  ∂z/∂x = {x.grad}（理论值：2*x = {2*3.0}）")
print(f"  ∂z/∂y = {y.grad}（理论值：-2*y = {-2*2.0}）")

# ── 示例 2：矩阵运算 ──────────────────────────────────────────

print("\n" + "=" * 50)
print("示例 2：矩阵乘法梯度")
print("=" * 50)

import numpy as np

np.random.seed(42)
W = Tensor(np.array([[1.0, 2.0], [3.0, 4.0]]), requires_grad=True)
x2 = Tensor(np.array([[1.0, 0.5]]))  # shape (1, 2)

# y = x @ W，loss = sum(y)
y2 = x2 @ W          # shape (1, 2)
loss = y2.sum()       # 标量

loss.backward()

print(f"\n输入 x: {x2.data}")
print(f"权重 W:\n{W.data}")
print(f"输出 y = x @ W: {y2.data}")
print(f"loss = sum(y) = {loss.item()}")
print(f"\n∂loss/∂W:\n{W.grad}")
print(f"（理论值：x.T 广播到 W 形状，每列应为 x = {x2.data}）")

# ── 示例 3：复合函数 ──────────────────────────────────────────

print("\n" + "=" * 50)
print("示例 3：神经元（单个感知器）")
print("=" * 50)

# 模拟一个神经元：output = sigmoid(w1*x1 + w2*x2 + b)
w1 = Tensor(0.5, requires_grad=True)
w2 = Tensor(-0.3, requires_grad=True)
b  = Tensor(0.1, requires_grad=True)
x1 = Tensor(1.0)
x2_val = Tensor(2.0)

z_neuron = (w1 * x1 + w2 * x2_val + b).sigmoid()
z_neuron.backward()

print(f"\n权重: w1={w1.item()}, w2={w2.item()}, b={b.item()}")
print(f"输入: x1={x1.item()}, x2={x2_val.item()}")
print(f"神经元输出（sigmoid 后）: {z_neuron.item():.6f}")
print(f"∂output/∂w1 = {w1.grad:.6f}")
print(f"∂output/∂w2 = {w2.grad:.6f}")
print(f"∂output/∂b  = {b.grad:.6f}")
