"""
autograd/tensor.py
核心张量类，支持自动微分（反向模式 Reverse-Mode AD）。

每个 Tensor 节点记录：
  data      — 数值（numpy 数组）
  grad      — 累积梯度（与 data 同形状）
  _backward — 反向传播函数（由创建该节点的运算设置）
  _children — 产生该节点的父节点集合（构成计算图）
  _op       — 产生该节点的运算名称（用于调试/可视化）
"""

import numpy as np


# ──────────────────────────────────────────────────────────────
# 工具函数
# ──────────────────────────────────────────────────────────────

def _unbroadcast(grad: np.ndarray, shape: tuple) -> np.ndarray:
    """
    将广播后的梯度收缩回原始 shape。

    numpy 广播规则：
      1. 若 grad 维度 > len(shape)，对多出来的前置轴求和。
      2. 对原始 shape 中大小为 1 的轴（被广播轴），保持维度地求和。
    """
    # 标量特殊处理
    if shape == ():
        return np.array(grad.sum())

    # 步骤 1：消除多余的前置维度
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)

    # 步骤 2：对被广播的维度（原始 shape 中为 1）求和，保持 keepdims
    for i, s in enumerate(shape):
        if s == 1 and grad.shape[i] > 1:
            grad = grad.sum(axis=i, keepdims=True)

    return grad.reshape(shape)


# ──────────────────────────────────────────────────────────────
# Tensor 类
# ──────────────────────────────────────────────────────────────

class Tensor:
    """支持自动微分的多维数组（仅用 numpy 实现）。"""

    def __init__(self, data, requires_grad: bool = False, _children=(), _op: str = ''):
        # 若传入另一个 Tensor，取其 data
        if isinstance(data, Tensor):
            data = data.data
        self.data: np.ndarray = np.array(data, dtype=np.float64)
        self.grad: np.ndarray = np.zeros_like(self.data, dtype=np.float64)
        self.requires_grad: bool = requires_grad
        self._backward = lambda: None   # 叶节点默认无反传操作
        self._children: set = set(_children)
        self._op: str = _op             # 调试标记

    # ──────────────────────────────────────────────────────────
    # 属性
    # ──────────────────────────────────────────────────────────

    @property
    def shape(self) -> tuple:
        return self.data.shape

    @property
    def ndim(self) -> int:
        return self.data.ndim

    # ──────────────────────────────────────────────────────────
    # 基础算术运算
    # ──────────────────────────────────────────────────────────

    def __add__(self, other):
        """加法：z = x + y → ∂L/∂x = ∂L/∂z，∂L/∂y = ∂L/∂z"""
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(self.data + other.data, _children=(self, other), _op='+')

        def _backward():
            self.grad  += _unbroadcast(out.grad, self.data.shape)
            other.grad += _unbroadcast(out.grad, other.data.shape)

        out._backward = _backward
        return out

    def __radd__(self, other):
        return self + other

    def __mul__(self, other):
        """逐元素乘法：z = x * y → ∂L/∂x = ∂L/∂z * y，∂L/∂y = ∂L/∂z * x"""
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(self.data * other.data, _children=(self, other), _op='*')

        def _backward():
            self.grad  += _unbroadcast(out.grad * other.data, self.data.shape)
            other.grad += _unbroadcast(out.grad * self.data,  other.data.shape)

        out._backward = _backward
        return out

    def __rmul__(self, other):
        return self * other

    def __pow__(self, exponent):
        """幂次：z = x^n → ∂L/∂x = ∂L/∂z * n * x^(n-1)"""
        assert isinstance(exponent, (int, float)), "指数必须是数值类型"
        out = Tensor(self.data ** exponent, _children=(self,), _op=f'**{exponent}')

        def _backward():
            self.grad += out.grad * exponent * (self.data ** (exponent - 1))

        out._backward = _backward
        return out

    def __neg__(self):
        """取负：z = -x → ∂L/∂x = -∂L/∂z"""
        return self * -1.0

    def __sub__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        return self + (-other)

    def __rsub__(self, other):
        return Tensor(other) + (-self)

    def __truediv__(self, other):
        """除法：z = x / y = x * y^(-1)"""
        other = other if isinstance(other, Tensor) else Tensor(other)
        return self * (other ** -1)

    def __rtruediv__(self, other):
        return Tensor(other) * (self ** -1)

    def __matmul__(self, other):
        """
        矩阵乘法：Z = X @ W
          ∂L/∂X = ∂L/∂Z @ W.T
          ∂L/∂W = X.T @ ∂L/∂Z
        兼容：矩阵×矩阵、矩阵×向量、向量×矩阵、向量点积
        """
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(self.data @ other.data, _children=(self, other), _op='@')

        def _backward():
            a, b, g = self.data, other.data, out.grad
            if a.ndim == 1 and b.ndim == 1:
                # 向量点积：标量梯度直接乘
                self.grad  += g * b
                other.grad += g * a
            elif a.ndim == 2 and b.ndim == 1:
                # 矩阵×向量：(m,) grad → (m,n) 和 (n,)
                self.grad  += np.outer(g, b)
                other.grad += a.T @ g
            elif a.ndim == 1 and b.ndim == 2:
                # 向量×矩阵：(p,) grad → (n,) 和 (n,p)
                self.grad  += g @ b.T
                other.grad += np.outer(a, g)
            else:
                # 矩阵×矩阵（通用情况）
                self.grad  += g @ b.T
                other.grad += a.T @ g

        out._backward = _backward
        return out

    # ──────────────────────────────────────────────────────────
    # 激活函数
    # ──────────────────────────────────────────────────────────

    def relu(self):
        """ReLU：z = max(0, x) → ∂L/∂x = ∂L/∂z * (x > 0)"""
        out = Tensor(np.maximum(0.0, self.data), _children=(self,), _op='relu')

        def _backward():
            self.grad += out.grad * (self.data > 0)

        out._backward = _backward
        return out

    def sigmoid(self):
        """Sigmoid：z = 1/(1+e^-x) → ∂L/∂x = ∂L/∂z * z*(1-z)"""
        # 数值稳定版本：对正负值分别处理避免 exp 溢出
        z = np.where(
            self.data >= 0,
            1.0 / (1.0 + np.exp(-self.data)),
            np.exp(self.data) / (1.0 + np.exp(self.data))
        )
        out = Tensor(z, _children=(self,), _op='sigmoid')

        def _backward():
            self.grad += out.grad * z * (1.0 - z)

        out._backward = _backward
        return out

    def tanh(self):
        """tanh：∂L/∂x = ∂L/∂z * (1 - tanh(x)^2)"""
        t = np.tanh(self.data)
        out = Tensor(t, _children=(self,), _op='tanh')

        def _backward():
            self.grad += out.grad * (1.0 - t ** 2)

        out._backward = _backward
        return out

    def exp(self):
        """指数：z = e^x → ∂L/∂x = ∂L/∂z * e^x"""
        z = np.exp(self.data)
        out = Tensor(z, _children=(self,), _op='exp')

        def _backward():
            self.grad += out.grad * z

        out._backward = _backward
        return out

    def log(self):
        """自然对数：z = ln(x) → ∂L/∂x = ∂L/∂z / x（加小量防 log(0)）"""
        _eps = 1e-15
        out = Tensor(np.log(self.data + _eps), _children=(self,), _op='log')

        def _backward():
            self.grad += out.grad / (self.data + _eps)

        out._backward = _backward
        return out

    # ──────────────────────────────────────────────────────────
    # 聚合与规约
    # ──────────────────────────────────────────────────────────

    def sum(self, axis=None, keepdims: bool = False):
        """
        求和：z = Σx
        反向：将梯度广播回原始形状
        """
        out = Tensor(self.data.sum(axis=axis, keepdims=keepdims), _children=(self,), _op='sum')

        def _backward():
            grad = out.grad
            # 如果指定了轴但没 keepdims，需要先恢复被消除的维度再广播
            if axis is not None and not keepdims:
                grad = np.expand_dims(grad, axis=axis)
            self.grad += np.broadcast_to(grad, self.data.shape)

        out._backward = _backward
        return out

    def mean(self, axis=None, keepdims: bool = False):
        """均值：z = mean(x) = sum(x)/n → 梯度除以 n"""
        n = self.data.size if axis is None else self.data.shape[axis]
        return self.sum(axis=axis, keepdims=keepdims) * (1.0 / n)

    # ──────────────────────────────────────────────────────────
    # 形状操作
    # ──────────────────────────────────────────────────────────

    def reshape(self, *shape):
        """重塑形状：反向时还原为原始形状"""
        original_shape = self.data.shape
        out = Tensor(self.data.reshape(*shape), _children=(self,), _op='reshape')

        def _backward():
            self.grad += out.grad.reshape(original_shape)

        out._backward = _backward
        return out

    @property
    def T(self):
        """二维转置：Z = X.T → ∂L/∂X = (∂L/∂Z).T"""
        out = Tensor(self.data.T, _children=(self,), _op='T')

        def _backward():
            self.grad += out.grad.T

        out._backward = _backward
        return out

    # ──────────────────────────────────────────────────────────
    # 反向传播（核心算法）
    # ──────────────────────────────────────────────────────────

    def backward(self):
        """
        从当前节点（通常是标量损失）出发，反向传播梯度。

        算法：
          1. 对计算图进行拓扑排序（深度优先后序遍历），得到从叶→根的顺序。
          2. 初始化输出节点梯度为全 1（标量损失对自身求导 = 1）。
          3. 按逆拓扑序（从根到叶）依次调用每个节点的 _backward()。
             每个 _backward() 把梯度经由链式法则传给其子节点。
        """
        topo = []
        visited = set()

        def build_topo(node: 'Tensor'):
            if id(node) not in visited:
                visited.add(id(node))
                for child in node._children:
                    build_topo(child)
                topo.append(node)

        build_topo(self)

        # 输出节点（loss）的梯度初始化为 1
        self.grad = np.ones_like(self.data)

        # 反向遍历，链式传播梯度
        for node in reversed(topo):
            node._backward()

    def zero_grad(self):
        """清零梯度，训练循环每步开始前调用"""
        self.grad = np.zeros_like(self.data)

    # ──────────────────────────────────────────────────────────
    # 工具方法
    # ──────────────────────────────────────────────────────────

    def item(self) -> float:
        """返回标量值（Python float）"""
        return float(self.data.flat[0])

    def numpy(self) -> np.ndarray:
        """返回底层 numpy 数组（只读副本）"""
        return self.data.copy()

    def __repr__(self) -> str:
        return (f"Tensor(shape={self.data.shape}, op='{self._op}',\n"
                f"  data={self.data},\n  grad={self.grad})")
