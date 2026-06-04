"""
nn/layers.py
常用神经网络层：线性层、激活函数层、容器层等。
"""

import numpy as np
from autograd.tensor import Tensor
from nn.module import Module


class Linear(Module):
    """
    全连接线性层：y = x @ W + b

    参数初始化采用 He 初始化（适合 ReLU 激活）：
      W ~ N(0, sqrt(2/fan_in))
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        # He 初始化：保持各层方差稳定，防止梯度消失/爆炸
        scale = np.sqrt(2.0 / in_features)
        self.weight = Tensor(
            np.random.randn(in_features, out_features) * scale,
            requires_grad=True
        )
        self.bias = (
            Tensor(np.zeros(out_features), requires_grad=True) if bias else None
        )
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x: Tensor) -> Tensor:
        out = x @ self.weight
        if self.bias is not None:
            out = out + self.bias
        return out

    def __repr__(self) -> str:
        return f"Linear(in={self.in_features}, out={self.out_features})"


class ReLU(Module):
    """ReLU 激活函数层：z = max(0, x)"""

    def forward(self, x: Tensor) -> Tensor:
        return x.relu()

    def parameters(self) -> list:
        return []  # 无可训练参数


class Sigmoid(Module):
    """Sigmoid 激活函数层：z = 1/(1+e^-x)，输出范围 (0,1)"""

    def forward(self, x: Tensor) -> Tensor:
        return x.sigmoid()

    def parameters(self) -> list:
        return []


class Tanh(Module):
    """Tanh 激活函数层：z = tanh(x)，输出范围 (-1,1)"""

    def forward(self, x: Tensor) -> Tensor:
        return x.tanh()

    def parameters(self) -> list:
        return []


class Sequential(Module):
    """
    按顺序串联多个层的容器。

    用法：
      model = Sequential([Linear(2, 4), ReLU(), Linear(4, 1)])
      out = model(x)
    """

    def __init__(self, layers: list):
        self.layers = layers

    def forward(self, x: Tensor) -> Tensor:
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self) -> list:
        """收集所有子层的参数"""
        params = []
        for layer in self.layers:
            if isinstance(layer, Module):
                params.extend(layer.parameters())
        return params

    def __repr__(self) -> str:
        layers_str = '\n  '.join(repr(l) for l in self.layers)
        return f"Sequential(\n  {layers_str}\n)"
