"""
autograd/optim.py
优化器：负责根据梯度更新参数。
"""

import numpy as np


class SGD:
    """
    随机梯度下降（Stochastic Gradient Descent）。

    支持：
      - 基础 SGD：param -= lr * grad
      - 动量（Momentum）：用指数移动平均平滑梯度方向
      - L2 权重衰减（Weight Decay）：在梯度上叠加 weight_decay * param
    """

    def __init__(self, params, lr: float = 0.01,
                 momentum: float = 0.0, weight_decay: float = 0.0):
        self.params = list(params)
        self.lr = lr
        self.momentum = momentum
        self.weight_decay = weight_decay
        # 动量缓冲区（每个参数一个，形状与参数相同）
        self.velocity = [np.zeros_like(p.data) for p in self.params]

    def step(self):
        """执行一步参数更新"""
        for i, p in enumerate(self.params):
            grad = p.grad.copy()

            # L2 正则化：等价于在损失函数中加 0.5 * wd * ||w||^2
            if self.weight_decay != 0.0:
                grad += self.weight_decay * p.data

            # 动量更新：v = momentum * v + grad
            if self.momentum != 0.0:
                self.velocity[i] = self.momentum * self.velocity[i] + grad
                grad = self.velocity[i]

            p.data -= self.lr * grad

    def zero_grad(self):
        """清零所有参数梯度"""
        for p in self.params:
            p.zero_grad()


class Adam:
    """
    Adam 优化器（Adaptive Moment Estimation）。

    同时维护一阶矩（梯度均值）和二阶矩（梯度方差）的指数移动平均，
    并做偏差修正，实现自适应学习率。

    更新规则：
      m_t = β1 * m_{t-1} + (1-β1) * g
      v_t = β2 * v_{t-1} + (1-β2) * g^2
      m̂_t = m_t / (1 - β1^t)      ← 偏差修正
      v̂_t = v_t / (1 - β2^t)
      θ_t = θ_{t-1} - lr * m̂_t / (√v̂_t + ε)
    """

    def __init__(self, params, lr: float = 0.001,
                 betas=(0.9, 0.999), eps: float = 1e-8,
                 weight_decay: float = 0.0):
        self.params = list(params)
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.t = 0  # 时间步（用于偏差修正）

        # 一阶矩缓冲（梯度的指数移动均值）
        self.m = [np.zeros_like(p.data) for p in self.params]
        # 二阶矩缓冲（梯度平方的指数移动均值）
        self.v = [np.zeros_like(p.data) for p in self.params]

    def step(self):
        """执行一步参数更新"""
        self.t += 1

        for i, p in enumerate(self.params):
            grad = p.grad.copy()

            # L2 正则化
            if self.weight_decay != 0.0:
                grad += self.weight_decay * p.data

            # 更新一阶矩
            self.m[i] = self.beta1 * self.m[i] + (1.0 - self.beta1) * grad
            # 更新二阶矩
            self.v[i] = self.beta2 * self.v[i] + (1.0 - self.beta2) * (grad ** 2)

            # 偏差修正（训练初期矩估计偏向零，需修正）
            m_hat = self.m[i] / (1.0 - self.beta1 ** self.t)
            v_hat = self.v[i] / (1.0 - self.beta2 ** self.t)

            # 参数更新
            p.data -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

    def zero_grad(self):
        """清零所有参数梯度"""
        for p in self.params:
            p.zero_grad()
