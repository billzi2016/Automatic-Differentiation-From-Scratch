# 从零实现自动微分（Automatic Differentiation From Scratch）

## 一、项目概述

本项目使用纯 Python 从零构建一个自动微分（AutoDiff）引擎，不依赖 PyTorch、TensorFlow 等深度学习框架的自动微分模块。目标是深入理解反向传播和梯度计算的底层原理，最终实现一个能训练简单神经网络的微型框架。

---

## 二、背景与动机

自动微分是现代深度学习框架的核心机制。许多人会用 `loss.backward()`，但不清楚背后发生了什么。本项目通过手动实现：

- 计算图（Computation Graph）的构建
- 前向传播（Forward Pass）
- 反向传播（Backward Pass / Backpropagation）
- 梯度累积与链式法则

来彻底弄清楚自动微分的工作原理。

---

## 三、技术路线

### 3.1 自动微分的两种模式

| 模式 | 说明 | 适用场景 |
|------|------|----------|
| 前向模式（Forward Mode） | 沿计算方向同步计算导数 | 输入维度小、输出维度大 |
| 反向模式（Reverse Mode） | 先完成前向计算，再反向传播梯度 | 输入维度大、输出为标量（神经网络训练） |

**本项目实现反向模式（Reverse Mode AD）**，这也是 PyTorch 所采用的方式。

### 3.2 核心概念

```
前向计算：  x → op1 → op2 → ... → loss
反向传播：  loss → ∂loss/∂op2 → ∂loss/∂op1 → ∂loss/∂x
```

每个节点（Tensor）记录：
- 自身的数值（`data`）
- 产生它的操作（`_op`）
- 参与计算的父节点（`_children`）
- 反向传播函数（`_backward`）
- 累积梯度（`grad`）

---

## 四、项目结构

```
Automatic-Differentiation-From-Scratch/
├── PRD.md                  # 本文档
├── autograd/
│   ├── __init__.py
│   ├── tensor.py           # 核心 Tensor 类（含自动微分）
│   ├── ops.py              # 基本运算（加减乘除、激活函数等）
│   └── optim.py            # 优化器（SGD、Adam）
├── nn/
│   ├── __init__.py
│   ├── module.py           # 神经网络模块基类
│   └── layers.py           # Linear、激活层等
├── examples/
│   ├── 01_scalar_grad.py   # 标量梯度验证
│   ├── 02_mlp_xor.py       # 用 MLP 拟合 XOR 问题
│   └── 03_mnist_lite.py    # 在 MNIST 子集上训练分类器
├── tests/
│   └── test_grads.py       # 与 PyTorch 对比验证梯度正确性
└── requirements.txt        # 仅 numpy（可选）
```

---

## 五、实现计划（分阶段）

### 阶段一：核心 Tensor 与基础运算

**目标**：实现一个支持自动微分的标量/张量类。

#### `autograd/tensor.py` — Tensor 类

```python
class Tensor:
    def __init__(self, data, requires_grad=False, _children=(), _op=''):
        self.data = np.array(data, dtype=float)
        self.grad = np.zeros_like(self.data)
        self.requires_grad = requires_grad
        self._backward = lambda: None   # 默认空操作
        self._children = set(_children)
        self._op = _op
```

需要实现的运算及其反向传播规则：

| 运算 | 前向 | 反向（链式法则） |
|------|------|-----------------|
| `add` | `z = x + y` | `∂L/∂x += ∂L/∂z`，`∂L/∂y += ∂L/∂z` |
| `mul` | `z = x * y` | `∂L/∂x += y * ∂L/∂z`，`∂L/∂y += x * ∂L/∂z` |
| `pow` | `z = x^n` | `∂L/∂x += n * x^(n-1) * ∂L/∂z` |
| `neg` | `z = -x` | `∂L/∂x += -∂L/∂z` |
| `matmul` | `Z = X @ W` | `∂L/∂X = ∂L/∂Z @ W.T`，`∂L/∂W = X.T @ ∂L/∂Z` |
| `relu` | `z = max(0, x)` | `∂L/∂x = ∂L/∂z * (x > 0)` |
| `sigmoid` | `z = 1/(1+e^-x)` | `∂L/∂x = z*(1-z) * ∂L/∂z` |
| `log` | `z = log(x)` | `∂L/∂x = ∂L/∂z / x` |
| `sum` | `z = Σx` | `∂L/∂x = ∂L/∂z * ones` |
| `mean` | `z = Σx/n` | `∂L/∂x = ∂L/∂z / n` |

#### `backward()` 方法 — 拓扑排序反向传播

```python
def backward(self):
    # 1. 拓扑排序，确定节点计算顺序
    topo = []
    visited = set()
    def build_topo(node):
        if node not in visited:
            visited.add(node)
            for child in node._children:
                build_topo(child)
            topo.append(node)
    build_topo(self)

    # 2. 初始化输出节点梯度为 1
    self.grad = np.ones_like(self.data)

    # 3. 反向遍历，调用每个节点的 _backward
    for node in reversed(topo):
        node._backward()
```

---

### 阶段二：神经网络模块

**目标**：基于 Tensor 搭建可复用的网络层。

#### `nn/module.py` — 基类

```python
class Module:
    def parameters(self):
        # 收集所有 requires_grad=True 的 Tensor
        ...

    def zero_grad(self):
        for p in self.parameters():
            p.grad = np.zeros_like(p.data)

    def __call__(self, *args):
        return self.forward(*args)
```

#### `nn/layers.py` — 线性层

```python
class Linear(Module):
    def __init__(self, in_features, out_features):
        # 使用 He/Xavier 初始化
        self.weight = Tensor(np.random.randn(in_features, out_features) * ...)
        self.bias   = Tensor(np.zeros(out_features))

    def forward(self, x):
        return x @ self.weight + self.bias
```

---

### 阶段三：优化器

**目标**：实现参数更新策略。

#### `autograd/optim.py`

```python
class SGD:
    def __init__(self, params, lr=0.01):
        self.params = params
        self.lr = lr

    def step(self):
        for p in self.params:
            p.data -= self.lr * p.grad

class Adam:
    # 实现一阶矩、二阶矩的指数移动平均
    ...
```

---

### 阶段四：完整训练示例

**目标**：用实现的框架端到端训练一个网络。

#### 示例：拟合 XOR 问题

```python
# examples/02_mlp_xor.py
model = Sequential([
    Linear(2, 4),
    ReLU(),
    Linear(4, 1),
    Sigmoid()
])

X = Tensor([[0,0],[0,1],[1,0],[1,1]])
y = Tensor([[0],[1],[1],[0]])

optimizer = SGD(model.parameters(), lr=0.1)

for epoch in range(1000):
    pred = model(X)
    loss = binary_cross_entropy(pred, y)

    model.zero_grad()
    loss.backward()
    optimizer.step()

    if epoch % 100 == 0:
        print(f"Epoch {epoch}, Loss: {loss.data:.4f}")
```

---

### 阶段五：梯度正确性验证

**目标**：与 PyTorch 计算结果对比，确保梯度无误。

```python
# tests/test_grads.py
import torch
from autograd.tensor import Tensor

def test_matmul_grad():
    # 我们的实现
    x = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    w = Tensor([[0.5, -0.5], [1.0, 0.0]], requires_grad=True)
    out = (x @ w).sum()
    out.backward()

    # PyTorch 对照
    xt = torch.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    wt = torch.tensor([[0.5, -0.5], [1.0, 0.0]], requires_grad=True)
    outt = (xt @ wt).sum()
    outt.backward()

    assert np.allclose(x.grad, xt.grad.numpy())
    assert np.allclose(w.grad, wt.grad.numpy())
```

---

## 六、依赖

```
numpy>=1.21        # 矩阵运算
pytest>=7.0        # 单元测试
torch              # 仅用于梯度验证（可选）
```

安装：

```bash
pip install numpy pytest
# 可选（仅验证用）
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

---

## 七、里程碑

| 阶段 | 内容 | 完成标准 |
|------|------|----------|
| M1 | Tensor 类 + 基础运算 + backward | 标量链式求导结果正确 |
| M2 | matmul + sum/mean + 激活函数 | 矩阵梯度与 PyTorch 误差 < 1e-6 |
| M3 | Linear 层 + Module 基类 | 可手动搭一个两层网络 |
| M4 | SGD 优化器 + 训练循环 | XOR 问题 1000 步内收敛 |
| M5 | Adam 优化器 | Loss 曲线优于 SGD |
| M6 | 全量测试 + MNIST 子集验证 | 测试全绿，MNIST 准确率 > 90% |

---

## 八、参考资料

- Andrej Karpathy — [micrograd](https://github.com/karpathy/micrograd)（本项目灵感来源）
- Baydin et al., *Automatic Differentiation in Machine Learning: a Survey*, JMLR 2018
- Colah's Blog — [Calculus on Computational Graphs](https://colah.github.io/posts/2015-08-Backprop/)
- CS231n Lecture Notes — Backpropagation
