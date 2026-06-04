"""
tests/test_integration.py
端到端集成测试：训练完整神经网络，验证收敛性。
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pytest
from autograd.tensor import Tensor
from nn.layers import Linear, ReLU, Sigmoid, Sequential
from nn.loss import mse_loss, binary_cross_entropy, cross_entropy_loss
from autograd.optim import SGD, Adam


# ──────────────────────────────────────────────────────────────
# 线性回归
# ──────────────────────────────────────────────────────────────

class TestLinearRegression:

    def test_sgd_converges(self):
        """单层线性网络 + SGD 能拟合 y = 2x + 1"""
        np.random.seed(0)
        N = 50
        X = np.random.randn(N, 1)
        y_true = 2.0 * X + 1.0

        model = Linear(1, 1)
        opt = SGD(model.parameters(), lr=0.05)

        for _ in range(500):
            pred = model(Tensor(X))
            loss = mse_loss(pred, Tensor(y_true))
            opt.zero_grad()
            loss.backward()
            opt.step()

        # 权重应接近 2，偏置应接近 1
        w = model.weight.data[0, 0]
        b = model.bias.data[0]
        assert abs(w - 2.0) < 0.1, f"权重应接近 2，实际 {w:.4f}"
        assert abs(b - 1.0) < 0.1, f"偏置应接近 1，实际 {b:.4f}"

    def test_final_loss_small(self):
        """训练后损失应足够小"""
        np.random.seed(1)
        N = 100
        X = np.random.randn(N, 2)
        W_true = np.array([[1.5], [-0.5]])
        y_true = X @ W_true + 0.3

        model = Linear(2, 1)
        opt = Adam(model.parameters(), lr=0.01)

        for _ in range(1000):
            loss = mse_loss(model(Tensor(X)), Tensor(y_true))
            opt.zero_grad()
            loss.backward()
            opt.step()

        assert loss.item() < 0.01, f"最终 MSE 应 < 0.01，实际 {loss.item():.4f}"


# ──────────────────────────────────────────────────────────────
# XOR 二分类
# ──────────────────────────────────────────────────────────────

class TestXOR:

    def _make_xor_data(self):
        X = Tensor(np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float64))
        y = Tensor(np.array([[0], [1], [1], [0]], dtype=np.float64))
        return X, y

    def test_adam_converges(self):
        """Adam 优化器 2000 步内解决 XOR，损失应 < 0.05"""
        np.random.seed(42)
        X, y = self._make_xor_data()
        model = Sequential([Linear(2, 8), ReLU(), Linear(8, 1), Sigmoid()])
        opt = Adam(model.parameters(), lr=0.05)

        for _ in range(2000):
            loss = binary_cross_entropy(model(X), y)
            opt.zero_grad()
            loss.backward()
            opt.step()

        final_loss = binary_cross_entropy(model(X), y).item()
        assert final_loss < 0.05, f"XOR 损失应 < 0.05，实际 {final_loss:.4f}"

    def test_all_correct(self):
        """训练后 4 个 XOR 样本全部分类正确"""
        np.random.seed(42)
        X, y = self._make_xor_data()
        model = Sequential([Linear(2, 8), ReLU(), Linear(8, 1), Sigmoid()])
        opt = Adam(model.parameters(), lr=0.05)

        for _ in range(2000):
            loss = binary_cross_entropy(model(X), y)
            opt.zero_grad()
            loss.backward()
            opt.step()

        pred = model(X).data
        pred_labels = (pred > 0.5).astype(float)
        accuracy = (pred_labels == y.data).mean()
        assert accuracy == 1.0, f"XOR 4 个样本应全部正确，准确率 {accuracy:.2f}"


# ──────────────────────────────────────────────────────────────
# 多分类（合成数据）
# ──────────────────────────────────────────────────────────────

class TestMulticlass:

    def test_3class_converges(self):
        """MLP 在 3 类合成数据上 500 步内收敛，准确率 > 90%"""
        np.random.seed(7)
        N, C = 150, 3   # 每类 50 个样本

        # 生成易线性可分的数据（三个高斯簇）
        centers = np.array([[0, 0], [3, 0], [1.5, 3]], dtype=np.float64)
        X_list, y_list = [], []
        for c in range(C):
            X_list.append(np.random.randn(N // C, 2) * 0.5 + centers[c])
            y_list.append(np.full(N // C, c, dtype=int))
        X_np = np.vstack(X_list)
        y_np = np.concatenate(y_list)

        # 打乱
        perm = np.random.permutation(N)
        X_np, y_np = X_np[perm], y_np[perm]

        model = Sequential([Linear(2, 16), ReLU(), Linear(16, C)])
        opt = Adam(model.parameters(), lr=0.01)

        for _ in range(500):
            logits = model(Tensor(X_np))
            loss = cross_entropy_loss(logits, y_np)
            opt.zero_grad()
            loss.backward()
            opt.step()

        # 评估
        preds = model(Tensor(X_np)).data.argmax(axis=1)
        acc = (preds == y_np).mean()
        assert acc > 0.90, f"3 类分类准确率应 > 90%，实际 {acc * 100:.1f}%"


# ──────────────────────────────────────────────────────────────
# 梯度累积正确性（与 PyTorch 对比，若可用）
# ──────────────────────────────────────────────────────────────

class TestGradVsPyTorch:
    """
    若 PyTorch 可用，则进行逐元素梯度对比。
    若不可用，自动跳过这些测试。
    """

    @pytest.fixture(autouse=True)
    def check_torch(self):
        torch = pytest.importorskip('torch', reason="PyTorch 未安装，跳过对比测试")
        self.torch = torch

    def test_linear_backward(self):
        """Linear 层梯度与 PyTorch 对比（误差 < 1e-6）"""
        torch = self.torch
        np.random.seed(0)

        W_np = np.random.randn(3, 4)
        b_np = np.random.randn(4)
        x_np = np.random.randn(2, 3)

        # ── 我们的实现 ──
        W  = Tensor(W_np.copy(), requires_grad=True)
        b  = Tensor(b_np.copy(), requires_grad=True)
        x  = Tensor(x_np.copy())
        out = (x @ W + b).relu().sum()
        out.backward()

        # ── PyTorch ──
        W_t = torch.tensor(W_np, dtype=torch.float64, requires_grad=True)
        b_t = torch.tensor(b_np, dtype=torch.float64, requires_grad=True)
        x_t = torch.tensor(x_np, dtype=torch.float64)
        out_t = (x_t @ W_t + b_t).relu().sum()
        out_t.backward()

        np.testing.assert_allclose(W.grad, W_t.grad.numpy(), rtol=1e-5, atol=1e-7)
        np.testing.assert_allclose(b.grad, b_t.grad.numpy(), rtol=1e-5, atol=1e-7)

    def test_sigmoid_backward(self):
        """Sigmoid 梯度与 PyTorch 对比"""
        torch = self.torch
        x_np = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])

        x  = Tensor(x_np.copy())
        x.sigmoid().sum().backward()

        x_t = torch.tensor(x_np, dtype=torch.float64, requires_grad=True)
        x_t.sigmoid().sum().backward()

        np.testing.assert_allclose(x.grad, x_t.grad.numpy(), rtol=1e-6, atol=1e-8)

    def test_cross_entropy_backward(self):
        """交叉熵梯度与 PyTorch 对比"""
        torch = self.torch
        import torch.nn.functional as F

        np.random.seed(3)
        logits_np = np.random.randn(4, 5)
        targets_np = np.array([0, 3, 2, 4])

        logits = Tensor(logits_np.copy(), requires_grad=True)
        loss = cross_entropy_loss(logits, targets_np)
        loss.backward()

        logits_t = torch.tensor(logits_np, dtype=torch.float64, requires_grad=True)
        targets_t = torch.tensor(targets_np, dtype=torch.long)
        loss_t = F.cross_entropy(logits_t, targets_t)
        loss_t.backward()

        np.testing.assert_allclose(
            logits.grad, logits_t.grad.numpy(), rtol=1e-6, atol=1e-8
        )


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
