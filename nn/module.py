"""
nn/module.py
神经网络模块基类，类似 PyTorch 的 nn.Module。

所有自定义层都应继承 Module，并实现 forward() 方法。
"""

import numpy as np
from autograd.tensor import Tensor


class Module:
    """
    所有神经网络层的抽象基类。

    核心功能：
      - parameters()：递归收集该模块及其子模块的所有可训练参数
      - zero_grad()：将所有参数梯度清零
      - __call__()：调用 forward()，使实例可像函数一样使用
    """

    def parameters(self) -> list:
        """
        递归遍历 self.__dict__，收集所有 requires_grad=True 的 Tensor。

        支持：
          - 直接挂载的 Tensor 属性（如 Linear 的 weight、bias）
          - 直接挂载的子 Module（如嵌套模块）
          - 包含 Tensor 或 Module 的列表属性
        """
        params = []
        for attr in self.__dict__.values():
            if attr is None:
                continue
            if isinstance(attr, Tensor) and attr.requires_grad:
                params.append(attr)
            elif isinstance(attr, Module):
                params.extend(attr.parameters())
            elif isinstance(attr, list):
                for item in attr:
                    if item is None:
                        continue
                    if isinstance(item, Tensor) and item.requires_grad:
                        params.append(item)
                    elif isinstance(item, Module):
                        params.extend(item.parameters())
        return params

    def zero_grad(self):
        """清零所有参数的梯度，在每次反向传播前调用"""
        for p in self.parameters():
            p.zero_grad()

    def forward(self, *args, **kwargs):
        """子类必须实现此方法，定义前向计算逻辑"""
        raise NotImplementedError(f"{self.__class__.__name__} 未实现 forward()")

    def __call__(self, *args, **kwargs):
        """使模块实例可以像函数一样调用"""
        return self.forward(*args, **kwargs)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(params={len(self.parameters())})"
