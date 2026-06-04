"""
nn/loss.py
常用损失函数。

所有损失函数都返回标量 Tensor，可直接调用 .backward()。
"""

import numpy as np
from autograd.tensor import Tensor


def mse_loss(pred: Tensor, target) -> Tensor:
    """
    均方误差损失（Mean Squared Error）。
      L = mean((pred - target)^2)
    适用：回归任务。
    """
    target = target if isinstance(target, Tensor) else Tensor(target)
    diff = pred - target
    return (diff ** 2).mean()


def binary_cross_entropy(pred: Tensor, target) -> Tensor:
    """
    二元交叉熵损失（Binary Cross Entropy）。
      L = -mean(y * log(p) + (1-y) * log(1-p))
    注意：pred 应为 sigmoid 输出（范围 0~1）。
    适用：二分类任务。
    """
    target = target if isinstance(target, Tensor) else Tensor(target)
    # Tensor.log() 内部已添加 1e-15 防 log(0)
    return -(target * pred.log() + (Tensor(1.0) - target) * (Tensor(1.0) - pred).log()).mean()


def cross_entropy_loss(logits: Tensor, targets: np.ndarray) -> Tensor:
    """
    多分类交叉熵损失（Cross Entropy，从 logits 直接计算）。
      L = -mean(log_softmax(logits)[n, targets[n]])

    使用 log-sum-exp trick 保证数值稳定性：
      log_softmax(z)_i = z_i - (max_j(z_j) + log Σ_j exp(z_j - max_j(z_j)))

    适用：多分类任务，logits 为未归一化的原始输出。

    参数：
      logits  : shape (N, C)，N 为批大小，C 为类别数
      targets : shape (N,) 的整数数组，取值 0 ~ C-1
    """
    N = logits.data.shape[0]

    # log-sum-exp trick（数值稳定）
    m = logits.data.max(axis=1, keepdims=True)                        # (N, 1)
    log_sum_exp = np.log(np.exp(logits.data - m).sum(axis=1, keepdims=True)) + m  # (N, 1)
    log_probs = logits.data - log_sum_exp                             # (N, C) = log softmax

    # 取各样本对应类别的 log 概率，求均值取负
    nll = -log_probs[np.arange(N), targets].mean()
    out = Tensor(nll, _children=(logits,), _op='cross_entropy')

    def _backward():
        # ∂L/∂z_i = (softmax_i - 1[i==target]) / N
        softmax = np.exp(log_probs)          # (N, C)
        grad = softmax.copy()
        grad[np.arange(N), targets] -= 1.0
        grad /= N
        logits.grad += out.grad * grad

    out._backward = _backward
    return out
