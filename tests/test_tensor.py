"""
tests/test_tensor.py
验证 Tensor 所有运算的前向值和梯度正确性。

梯度验证方法：数值梯度（中心差分法）与解析梯度对比。
  数值梯度：(f(x+ε) - f(x-ε)) / (2ε)
  两者差异应 < 1e-5（rtol=1e-3, atol=1e-5）
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pytest
from autograd.tensor import Tensor


# ──────────────────────────────────────────────────────────────
# 工具函数：数值梯度（中心差分法）
# ──────────────────────────────────────────────────────────────

def numerical_gradient(func, tensor: Tensor, eps: float = 1e-5) -> np.ndarray:
    """
    用中心差分法估计 func 关于 tensor 的数值梯度。
    func 接受 tensor，返回一个 Tensor（其 .data.sum() 即目标标量）。
    """
    orig_data = tensor.data.copy()
    grad_numerical = np.zeros_like(orig_data)

    it = np.nditer(orig_data, flags=['multi_index'])
    while not it.finished:
        idx = it.multi_index

        # f(x + ε)
        tensor.data[idx] = orig_data[idx] + eps
        val_plus = float(np.sum(func(tensor).data))

        # f(x - ε)
        tensor.data[idx] = orig_data[idx] - eps
        val_minus = float(np.sum(func(tensor).data))

        grad_numerical[idx] = (val_plus - val_minus) / (2.0 * eps)
        tensor.data[idx] = orig_data[idx]   # 还原原始值
        it.iternext()

    return grad_numerical


def check_grad(func, tensor: Tensor, rtol=1e-3, atol=1e-5):
    """
    运行 func(tensor).backward()，并与数值梯度对比。
    自动重置梯度，保证测试独立。
    """
    tensor.zero_grad()
    loss = func(tensor)
    loss.backward() if loss.data.ndim == 0 else loss.sum().backward()
    analytic = tensor.grad.copy()

    # 数值梯度需要在清零梯度后计算（func 内部可能修改 tensor.grad）
    tensor.zero_grad()
    numerical = numerical_gradient(func, tensor)

    np.testing.assert_allclose(
        analytic, numerical, rtol=rtol, atol=atol,
        err_msg=f"\n解析梯度:\n{analytic}\n数值梯度:\n{numerical}"
    )


# ──────────────────────────────────────────────────────────────
# 加法
# ──────────────────────────────────────────────────────────────

class TestAdd:

    def test_forward(self):
        """加法前向值正确"""
        x = Tensor([1.0, 2.0, 3.0])
        y = Tensor([4.0, 5.0, 6.0])
        np.testing.assert_allclose((x + y).data, [5.0, 7.0, 9.0])

    def test_backward_x(self):
        """∂(x+y).sum/∂x = 全 1"""
        y = Tensor([4.0, 5.0, 6.0])
        check_grad(lambda x: x + y, Tensor([1.0, 2.0, 3.0]))

    def test_backward_y(self):
        """∂(x+y).sum/∂y = 全 1"""
        x = Tensor([1.0, 2.0, 3.0])
        check_grad(lambda y: x + y, Tensor([4.0, 5.0, 6.0]))

    def test_scalar_broadcast(self):
        """标量加到矩阵时梯度广播正确"""
        x = Tensor([[1.0, 2.0], [3.0, 4.0]])
        b = Tensor(0.5)
        out = (x + b).sum()
        out.backward()
        np.testing.assert_allclose(b.grad, 4.0)   # 4 个元素的梯度求和

    def test_radd(self):
        x = Tensor([1.0, 2.0])
        result = 3.0 + x
        np.testing.assert_allclose(result.data, [4.0, 5.0])


# ──────────────────────────────────────────────────────────────
# 乘法
# ──────────────────────────────────────────────────────────────

class TestMul:

    def test_forward(self):
        x = Tensor([2.0, 3.0])
        y = Tensor([4.0, 5.0])
        np.testing.assert_allclose((x * y).data, [8.0, 15.0])

    def test_backward_x(self):
        """∂(x*y).sum/∂x = y"""
        y_val = np.array([4.0, 5.0])
        y = Tensor(y_val)
        check_grad(lambda x: x * y, Tensor([2.0, 3.0]))

    def test_backward_y(self):
        """∂(x*y).sum/∂y = x"""
        x = Tensor([2.0, 3.0])
        check_grad(lambda y: x * y, Tensor([4.0, 5.0]))

    def test_rmul(self):
        x = Tensor([1.0, 2.0])
        result = 3.0 * x
        np.testing.assert_allclose(result.data, [3.0, 6.0])


# ──────────────────────────────────────────────────────────────
# 幂次
# ──────────────────────────────────────────────────────────────

class TestPow:

    def test_forward(self):
        x = Tensor([2.0, 3.0])
        np.testing.assert_allclose((x ** 3).data, [8.0, 27.0])

    def test_backward_integer(self):
        """x^3 的梯度 = 3x^2"""
        check_grad(lambda x: x ** 3, Tensor([1.5, 2.0, -1.0]))

    def test_backward_float(self):
        """x^0.5 的梯度 = 0.5 * x^(-0.5)"""
        check_grad(lambda x: x ** 0.5, Tensor([1.0, 4.0, 9.0]))

    def test_backward_negative(self):
        """x^(-1) = 1/x 的梯度"""
        check_grad(lambda x: x ** -1, Tensor([1.0, 2.0, 0.5]))


# ──────────────────────────────────────────────────────────────
# 减法 / 取负
# ──────────────────────────────────────────────────────────────

class TestSubNeg:

    def test_neg_forward(self):
        x = Tensor([1.0, -2.0, 3.0])
        np.testing.assert_allclose((-x).data, [-1.0, 2.0, -3.0])

    def test_neg_backward(self):
        check_grad(lambda x: -x, Tensor([1.0, 2.0, 3.0]))

    def test_sub_backward(self):
        y = Tensor([1.0, 1.0])
        check_grad(lambda x: x - y, Tensor([3.0, 4.0]))

    def test_rsub(self):
        x = Tensor([1.0, 2.0])
        result = 5.0 - x
        np.testing.assert_allclose(result.data, [4.0, 3.0])


# ──────────────────────────────────────────────────────────────
# 除法
# ──────────────────────────────────────────────────────────────

class TestDiv:

    def test_forward(self):
        x = Tensor([6.0, 9.0])
        y = Tensor([2.0, 3.0])
        np.testing.assert_allclose((x / y).data, [3.0, 3.0])

    def test_backward(self):
        """∂(x/y).sum/∂x = 1/y"""
        y = Tensor([2.0, 3.0])
        check_grad(lambda x: x / y, Tensor([6.0, 9.0]))


# ──────────────────────────────────────────────────────────────
# 矩阵乘法
# ──────────────────────────────────────────────────────────────

class TestMatmul:

    def test_forward_2d(self):
        """2D × 2D 矩阵乘法前向"""
        X = Tensor([[1.0, 2.0], [3.0, 4.0]])
        W = Tensor([[1.0, 0.0], [0.0, 1.0]])
        np.testing.assert_allclose((X @ W).data, X.data)

    def test_backward_X(self):
        """∂(X@W).sum/∂X"""
        W = Tensor(np.random.randn(3, 4))
        check_grad(lambda X: X @ W, Tensor(np.random.randn(2, 3)))

    def test_backward_W(self):
        """∂(X@W).sum/∂W"""
        X = Tensor(np.random.randn(2, 3))
        check_grad(lambda W: X @ W, Tensor(np.random.randn(3, 4)))

    def test_matrix_vector(self):
        """矩阵×向量梯度"""
        x_vec = Tensor(np.array([1.0, 2.0]))
        check_grad(lambda W: W @ x_vec, Tensor(np.random.randn(3, 2)))

    def test_dot_product(self):
        """向量点积梯度"""
        b = Tensor(np.array([1.0, 2.0, 3.0]))
        check_grad(lambda a: a @ b, Tensor(np.array([0.5, 1.5, 2.5])))


# ──────────────────────────────────────────────────────────────
# 激活函数
# ──────────────────────────────────────────────────────────────

class TestActivations:

    def test_relu_forward(self):
        x = Tensor([-2.0, -1.0, 0.0, 1.0, 2.0])
        np.testing.assert_allclose(x.relu().data, [0.0, 0.0, 0.0, 1.0, 2.0])

    def test_relu_backward(self):
        """ReLU 梯度：正值为 1，负值为 0"""
        check_grad(lambda x: x.relu(), Tensor([1.5, -0.5, 2.0, -1.0]))

    def test_sigmoid_forward(self):
        x = Tensor([0.0])
        np.testing.assert_allclose(x.sigmoid().data, [0.5])

    def test_sigmoid_backward(self):
        check_grad(lambda x: x.sigmoid(), Tensor([0.0, 1.0, -1.0, 2.0]))

    def test_tanh_forward(self):
        x = Tensor([0.0])
        np.testing.assert_allclose(x.tanh().data, [0.0])

    def test_tanh_backward(self):
        check_grad(lambda x: x.tanh(), Tensor([0.0, 0.5, -0.5, 1.0]))

    def test_exp_forward(self):
        x = Tensor([0.0, 1.0])
        np.testing.assert_allclose(x.exp().data, [1.0, np.e], rtol=1e-6)

    def test_exp_backward(self):
        check_grad(lambda x: x.exp(), Tensor([0.0, 0.5, 1.0, -0.5]))

    def test_log_forward(self):
        x = Tensor([1.0, np.e])
        np.testing.assert_allclose(x.log().data, [0.0, 1.0], atol=1e-10)

    def test_log_backward(self):
        """log(x) 梯度 = 1/x"""
        check_grad(lambda x: x.log(), Tensor([0.5, 1.0, 2.0, 4.0]))


# ──────────────────────────────────────────────────────────────
# 聚合操作
# ──────────────────────────────────────────────────────────────

class TestAggregation:

    def test_sum_all(self):
        x = Tensor([[1.0, 2.0], [3.0, 4.0]])
        np.testing.assert_allclose(x.sum().data, 10.0)

    def test_sum_all_backward(self):
        """全局 sum 的梯度 = 全 1"""
        check_grad(lambda x: x.sum(), Tensor([[1.0, 2.0], [3.0, 4.0]]))

    def test_sum_axis0(self):
        x = Tensor([[1.0, 2.0], [3.0, 4.0]])
        np.testing.assert_allclose(x.sum(axis=0).data, [4.0, 6.0])

    def test_sum_axis0_backward(self):
        check_grad(lambda x: x.sum(axis=0), Tensor([[1.0, 2.0], [3.0, 4.0]]))

    def test_sum_axis1(self):
        x = Tensor([[1.0, 2.0], [3.0, 4.0]])
        np.testing.assert_allclose(x.sum(axis=1).data, [3.0, 7.0])

    def test_sum_axis1_backward(self):
        check_grad(lambda x: x.sum(axis=1), Tensor([[1.0, 2.0], [3.0, 4.0]]))

    def test_mean_backward(self):
        """mean 梯度 = 1/n"""
        x = Tensor([1.0, 2.0, 3.0, 4.0])
        x.zero_grad()
        x.mean().backward()
        np.testing.assert_allclose(x.grad, [0.25, 0.25, 0.25, 0.25])

    def test_mean_matrix_backward(self):
        check_grad(lambda x: x.mean(), Tensor([[1.0, 2.0], [3.0, 4.0]]))


# ──────────────────────────────────────────────────────────────
# 形状操作
# ──────────────────────────────────────────────────────────────

class TestShape:

    def test_reshape_forward(self):
        x = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        np.testing.assert_allclose(x.reshape(3, 2).data, [[1, 2], [3, 4], [5, 6]])

    def test_reshape_backward(self):
        check_grad(lambda x: x.reshape(6).sum(), Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]))

    def test_transpose_forward(self):
        x = Tensor([[1.0, 2.0], [3.0, 4.0]])
        np.testing.assert_allclose(x.T.data, [[1.0, 3.0], [2.0, 4.0]])

    def test_transpose_backward(self):
        check_grad(lambda x: x.T, Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]))


# ──────────────────────────────────────────────────────────────
# 复合表达式（链式法则）
# ──────────────────────────────────────────────────────────────

class TestChainRule:

    def test_quadratic(self):
        """f(x) = x^2 + 3x + 1，∂f/∂x = 2x + 3"""
        def f(x):
            return (x ** 2 + x * 3.0 + Tensor(1.0)).sum()

        x = Tensor([1.0, 2.0, -1.0])
        check_grad(lambda x: x ** 2 + x * 3.0 + Tensor(1.0), x)

    def test_sigmoid_then_log(self):
        """f(x) = log(sigmoid(x))，即 log-sigmoid（log 概率）"""
        check_grad(lambda x: x.sigmoid().log(), Tensor([0.0, 1.0, -1.0, 2.0]))

    def test_linear_then_relu(self):
        """f(x) = relu(x @ W + b)"""
        np.random.seed(1)
        W = Tensor(np.random.randn(3, 2))
        b = Tensor(np.random.randn(2))
        check_grad(lambda x: (x @ W + b).relu(), Tensor(np.random.randn(4, 3)))

    def test_multiple_uses_same_node(self):
        """同一节点被多次使用（梯度应累加）：f(x) = x * x = x^2"""
        x = Tensor([2.0, 3.0])
        check_grad(lambda x: x * x, x)

    def test_deep_chain(self):
        """深层链式：f(x) = relu(tanh(sigmoid(x)))"""
        check_grad(
            lambda x: x.sigmoid().tanh().relu(),
            Tensor([0.5, 1.0, -0.5, 2.0])
        )

    def test_matmul_relu_sum(self):
        """完整神经网络层：relu(x @ W + b).sum()"""
        np.random.seed(2)
        W = Tensor(np.random.randn(4, 3), requires_grad=True)
        b = Tensor(np.random.randn(3), requires_grad=True)
        x = Tensor(np.random.randn(2, 4))

        # 对 W 求梯度
        check_grad(lambda W: (x @ W + b).relu(), W)
        # 对 b 求梯度
        W.zero_grad(); b.zero_grad()
        check_grad(lambda b: (x @ W + b).relu(), b)


# ──────────────────────────────────────────────────────────────
# 广播梯度
# ──────────────────────────────────────────────────────────────

class TestBroadcast:

    def test_add_broadcast_bias(self):
        """模拟全连接层加偏置：矩阵 + 向量"""
        bias = Tensor(np.array([1.0, 2.0, 3.0]))
        x = Tensor(np.random.randn(4, 3))
        check_grad(lambda b: x + b, bias)

    def test_mul_broadcast(self):
        """矩阵 * 向量的梯度"""
        scale = Tensor(np.array([0.5, 2.0]))
        x = Tensor(np.random.randn(3, 2))
        check_grad(lambda s: x * s, scale)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
