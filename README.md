# Automatic Differentiation From Scratch

从零用纯 Python（仅 numpy）实现自动微分引擎，不依赖任何深度学习框架。

## 项目结构

```
.
├── autograd/
│   ├── tensor.py      # 核心 Tensor 类（计算图 + 反向传播）
│   └── optim.py       # 优化器：SGD、Adam
├── nn/
│   ├── module.py      # Module 基类
│   ├── layers.py      # Linear、ReLU、Sigmoid、Tanh、Sequential
│   └── loss.py        # MSE、BCE、CrossEntropy 损失函数
├── examples/
│   ├── 01_scalar_grad.py   # 标量/矩阵梯度演示
│   ├── 02_mlp_xor.py       # MLP 拟合 XOR 问题
│   └── 03_mnist_lite.py    # sklearn Digits 数据集分类
├── tests/
│   ├── test_tensor.py      # Tensor 运算梯度测试（数值对比）
│   ├── test_nn.py          # 层与损失函数测试
│   ├── test_optim.py       # 优化器测试
│   └── test_integration.py # 端到端训练收敛测试
├── PRD.md
├── requirements.txt
└── README.md
```

## 安装

```bash
# 克隆项目
git clone <repo-url>
cd Automatic-Differentiation-From-Scratch

# 安装依赖（仅 numpy + pytest + sklearn）
pip install -r requirements.txt
```

## 快速上手

### 基础梯度计算

```python
from autograd.tensor import Tensor

x = Tensor(3.0, requires_grad=True)
y = Tensor(2.0, requires_grad=True)

# 构建计算图
z = (x + y) * (x - y)   # z = x^2 - y^2

# 反向传播
z.backward()

print(x.grad)   # 2*x = 6.0
print(y.grad)   # -2*y = -4.0
```

### 训练神经网络

```python
import numpy as np
from autograd.tensor import Tensor
from nn.layers import Linear, ReLU, Sigmoid, Sequential
from nn.loss import binary_cross_entropy
from autograd.optim import Adam

# XOR 数据
X = Tensor([[0,0],[0,1],[1,0],[1,1]], dtype=float)
y = Tensor([[0],[1],[1],[0]], dtype=float)

# 定义模型
model = Sequential([
    Linear(2, 8),
    ReLU(),
    Linear(8, 1),
    Sigmoid(),
])
optimizer = Adam(model.parameters(), lr=0.05)

# 训练循环
for epoch in range(2000):
    pred = model(X)
    loss = binary_cross_entropy(pred, y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

## 运行示例

```bash
# 标量梯度演示
python examples/01_scalar_grad.py

# XOR 问题
python examples/02_mlp_xor.py

# Digits 数字分类（需要 scikit-learn）
python examples/03_mnist_lite.py
```

## 运行测试

```bash
# 运行全部测试
pytest tests/ -v

# 运行单个测试文件
pytest tests/test_tensor.py -v

# 显示覆盖率
pytest tests/ -v --tb=short
```

## 核心原理

### 计算图

每个 `Tensor` 是计算图中的一个节点，记录：

| 属性 | 说明 |
|------|------|
| `data` | 数值（numpy 数组） |
| `grad` | 累积梯度 |
| `_children` | 产生该节点的父节点（构成有向无环图） |
| `_backward` | 由创建该节点的运算设置的反向传播函数 |

### 反向传播算法

```
1. 拓扑排序：从损失节点出发，深度优先后序遍历，得到"叶→根"顺序
2. 初始化：loss.grad = 1（标量损失对自身的导数）
3. 逆序遍历：依次调用每个节点的 _backward()，经链式法则传播梯度
```

### 支持的运算

| 运算 | 前向 | 梯度 |
|------|------|------|
| `+` `-` `*` `/` | 标准算术 | 链式法则 + 广播逆运算 |
| `**` | 幂次 | `n * x^(n-1)` |
| `@` | 矩阵乘法 | `dX = dZ @ W.T`，`dW = X.T @ dZ` |
| `relu` | `max(0, x)` | `(x > 0)` |
| `sigmoid` | `1/(1+e^-x)` | `z*(1-z)` |
| `tanh` | `tanh(x)` | `1-z^2` |
| `exp` `log` | 标准 | `e^x`，`1/x` |
| `sum` `mean` | 规约 | 广播回原始形状 |
| `reshape` `.T` | 形状变换 | 逆变换 |

## 依赖

| 包 | 用途 | 是否必须 |
|----|------|----------|
| numpy | 矩阵运算 | 是 |
| pytest | 运行测试 | 是 |
| scikit-learn | examples/03 数据集 | 否 |
| torch | 梯度对比验证 | 否 |

## 参考

- Karpathy, A. — [micrograd](https://github.com/karpathy/micrograd)
- Baydin et al., *Automatic Differentiation in Machine Learning: a Survey*, JMLR 2018
- Colah's Blog — [Calculus on Computational Graphs](https://colah.github.io/posts/2015-08-Backprop/)
