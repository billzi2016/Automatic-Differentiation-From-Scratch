"""
tests/test_nn.py
验证神经网络层（Linear、激活层、Sequential）和损失函数的正确性。
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pytest
from autograd.tensor import Tensor
from nn.layers import Linear, ReLU, Sigmoid, Tanh, Sequential
from nn.loss import mse_loss, binary_cross_entropy, cross_entropy_loss


# ──────────────────────────────────────────────────────────────
# Linear 层
# ──────────────────────────────────────────────────────────────

class TestLinear:

    def setup_method(self):
        """每个测试前固定随机种子"""
        np.random.seed(0)

    def test_forward_shape(self):
        """输出形状正确"""
        layer = Linear(4, 3)
        x = Tensor(np.random.randn(2, 4))
        out = layer(x)
        assert out.shape == (2, 3), f"期望 (2,3)，得到 {out.shape}"

    def test_forward_value(self):
        """手动计算 y = x @ W + b，验证前向输出"""
        layer = Linear(2, 2, bias=True)
        # 手动设置权重和偏置
        layer.weight.data = np.array([[1.0, 0.0], [0.0, 1.0]])
        layer.bias.data = np.array([1.0, 2.0])
        x = Tensor(np.array([[3.0, 4.0]]))
        out = layer(x)
        np.testing.assert_allclose(out.data, [[4.0, 6.0]])

    def test_no_bias(self):
        """bias=False 时输出正确（无偏置项）"""
        layer = Linear(3, 2, bias=False)
        assert layer.bias is None
        x = Tensor(np.random.randn(5, 3))
        out = layer(x)
        assert out.shape == (5, 2)

    def test_parameters_count(self):
        """参数数量：in*out（权重）+ out（偏置）"""
        layer = Linear(4, 3)
        params = layer.parameters()
        assert len(params) == 2
        assert params[0].shape == (4, 3)   # weight
        assert params[1].shape == (3,)      # bias

    def test_parameters_no_bias(self):
        """无偏置时只有 1 个参数"""
        layer = Linear(4, 3, bias=False)
        assert len(layer.parameters()) == 1

    def test_backward(self):
        """反向传播后参数有非零梯度"""
        layer = Linear(3, 2)
        x = Tensor(np.random.randn(4, 3))
        loss = layer(x).sum()
        loss.backward()
        assert not np.all(layer.weight.grad == 0), "权重梯度不应全为 0"
        assert not np.all(layer.bias.grad == 0),   "偏置梯度不应全为 0"

    def test_zero_grad(self):
        """zero_grad 后梯度清零"""
        layer = Linear(3, 2)
        x = Tensor(np.random.randn(2, 3))
        layer(x).sum().backward()
        layer.zero_grad()
        np.testing.assert_allclose(layer.weight.grad, np.zeros((3, 2)))
        np.testing.assert_allclose(layer.bias.grad, np.zeros(2))


# ──────────────────────────────────────────────────────────────
# 激活层
# ──────────────────────────────────────────────────────────────

class TestActivationLayers:

    def test_relu_zeros_negative(self):
        """ReLU 层将负值置 0"""
        layer = ReLU()
        x = Tensor(np.array([[-1.0, 2.0], [3.0, -4.0]]))
        out = layer(x)
        np.testing.assert_allclose(out.data, [[0.0, 2.0], [3.0, 0.0]])

    def test_sigmoid_output_range(self):
        """Sigmoid 输出必须在 (0, 1) 内"""
        layer = Sigmoid()
        x = Tensor(np.linspace(-10, 10, 100))
        out = layer(x)
        assert out.data.min() > 0.0
        assert out.data.max() < 1.0

    def test_sigmoid_midpoint(self):
        """Sigmoid(0) = 0.5"""
        layer = Sigmoid()
        np.testing.assert_allclose(layer(Tensor([0.0])).data, [0.5])

    def test_tanh_output_range(self):
        """tanh 输出在 (-1, 1) 内"""
        layer = Tanh()
        x = Tensor(np.linspace(-10, 10, 100))
        out = layer(x)
        assert out.data.min() > -1.0
        assert out.data.max() < 1.0

    def test_activation_no_params(self):
        """激活层无可训练参数"""
        for LayerClass in [ReLU, Sigmoid, Tanh]:
            assert LayerClass().parameters() == []


# ──────────────────────────────────────────────────────────────
# Sequential 容器
# ──────────────────────────────────────────────────────────────

class TestSequential:

    def setup_method(self):
        np.random.seed(1)

    def test_forward_shape(self):
        """Sequential 输出形状正确"""
        model = Sequential([
            Linear(4, 8),
            ReLU(),
            Linear(8, 2),
        ])
        x = Tensor(np.random.randn(3, 4))
        out = model(x)
        assert out.shape == (3, 2)

    def test_parameters_collected(self):
        """参数从所有子层中收集"""
        model = Sequential([
            Linear(4, 8),
            ReLU(),
            Linear(8, 2),
        ])
        params = model.parameters()
        # 两个 Linear 各有 weight 和 bias → 共 4 个参数
        assert len(params) == 4

    def test_end_to_end_backward(self):
        """端到端反向传播，所有 Linear 参数都有梯度"""
        model = Sequential([Linear(3, 4), ReLU(), Linear(4, 1)])
        x = Tensor(np.random.randn(5, 3))
        loss = model(x).sum()
        loss.backward()
        for p in model.parameters():
            assert not np.all(p.grad == 0), f"参数 {p.shape} 的梯度全为 0"


# ──────────────────────────────────────────────────────────────
# 损失函数
# ──────────────────────────────────────────────────────────────

class TestLoss:

    def test_mse_zero(self):
        """预测与目标完全相同时 MSE = 0"""
        pred = Tensor([1.0, 2.0, 3.0])
        target = np.array([1.0, 2.0, 3.0])
        np.testing.assert_allclose(mse_loss(pred, target).data, 0.0, atol=1e-10)

    def test_mse_value(self):
        """MSE 值手动验证：((1-3)^2 + (2-4)^2) / 2 = 4.0"""
        pred = Tensor([1.0, 2.0])
        target = Tensor([3.0, 4.0])
        np.testing.assert_allclose(mse_loss(pred, target).data, 4.0)

    def test_mse_backward(self):
        """MSE 梯度：∂L/∂pred = 2*(pred-target)/N"""
        pred = Tensor([1.0, 2.0, 3.0], requires_grad=True)
        target = Tensor([2.0, 2.0, 2.0])
        loss = mse_loss(pred, target)
        loss.backward()
        # ∂L/∂pred = 2*(pred-target)/N = [2*(-1)/3, 0, 2*(1)/3]
        expected = np.array([-2/3, 0.0, 2/3])
        np.testing.assert_allclose(pred.grad, expected, atol=1e-10)

    def test_bce_range(self):
        """BCE 损失值 >= 0"""
        pred = Tensor(np.array([0.2, 0.7, 0.5]))
        target = Tensor(np.array([0.0, 1.0, 1.0]))
        loss = binary_cross_entropy(pred, target)
        assert float(loss.data) >= 0.0

    def test_bce_perfect_prediction(self):
        """完美预测时 BCE ≈ 0"""
        pred = Tensor(np.array([1.0 - 1e-7, 1.0 - 1e-7]))
        target = Tensor(np.array([1.0, 1.0]))
        loss = binary_cross_entropy(pred, target)
        assert float(loss.data) < 1e-5

    def test_cross_entropy_shape(self):
        """交叉熵返回标量"""
        logits = Tensor(np.random.randn(4, 5))
        targets = np.array([0, 2, 4, 1])
        loss = cross_entropy_loss(logits, targets)
        assert loss.data.ndim == 0, "交叉熵应返回标量"

    def test_cross_entropy_backward(self):
        """交叉熵的梯度：softmax - one_hot（除以 N）"""
        np.random.seed(42)
        N, C = 3, 4
        logits = Tensor(np.random.randn(N, C), requires_grad=True)
        targets = np.array([0, 2, 1])
        loss = cross_entropy_loss(logits, targets)
        loss.backward()

        # 手动计算期望梯度
        z = logits.data
        z = z - z.max(axis=1, keepdims=True)
        softmax = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
        expected_grad = softmax.copy()
        expected_grad[np.arange(N), targets] -= 1
        expected_grad /= N

        np.testing.assert_allclose(logits.grad, expected_grad, atol=1e-8)

    def test_cross_entropy_value(self):
        """交叉熵对均匀分布的输入，损失接近 log(C)"""
        C = 5
        logits = Tensor(np.zeros((1, C)))   # 均匀 logits
        targets = np.array([0])
        loss = cross_entropy_loss(logits, targets)
        np.testing.assert_allclose(float(loss.data), np.log(C), atol=1e-8)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
