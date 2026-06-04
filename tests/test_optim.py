"""
tests/test_optim.py
验证 SGD 和 Adam 优化器的参数更新逻辑正确性。
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pytest
from autograd.tensor import Tensor
from autograd.optim import SGD, Adam


# ──────────────────────────────────────────────────────────────
# SGD
# ──────────────────────────────────────────────────────────────

class TestSGD:

    def test_basic_step(self):
        """SGD 一步更新：param -= lr * grad"""
        param = Tensor(np.array([1.0, 2.0, 3.0]), requires_grad=True)
        param.grad = np.array([0.1, 0.2, 0.3])

        opt = SGD([param], lr=0.5)
        opt.step()

        expected = np.array([1.0 - 0.5 * 0.1,
                              2.0 - 0.5 * 0.2,
                              3.0 - 0.5 * 0.3])
        np.testing.assert_allclose(param.data, expected)

    def test_zero_grad(self):
        """zero_grad 将梯度清零"""
        param = Tensor(np.array([1.0, 2.0]), requires_grad=True)
        param.grad = np.array([0.5, 0.5])

        opt = SGD([param], lr=0.1)
        opt.zero_grad()

        np.testing.assert_allclose(param.grad, [0.0, 0.0])

    def test_multiple_params(self):
        """多个参数时，每个都独立更新"""
        p1 = Tensor(np.array([1.0]), requires_grad=True)
        p2 = Tensor(np.array([2.0]), requires_grad=True)
        p1.grad = np.array([1.0])
        p2.grad = np.array([2.0])

        opt = SGD([p1, p2], lr=0.1)
        opt.step()

        np.testing.assert_allclose(p1.data, [0.9])
        np.testing.assert_allclose(p2.data, [1.8])

    def test_weight_decay(self):
        """L2 正则化：grad_eff = grad + wd * param"""
        param = Tensor(np.array([2.0]), requires_grad=True)
        param.grad = np.array([0.0])   # 原始梯度为 0

        opt = SGD([param], lr=0.1, weight_decay=0.5)
        opt.step()

        # grad_eff = 0 + 0.5 * 2.0 = 1.0
        # new_param = 2.0 - 0.1 * 1.0 = 1.9
        np.testing.assert_allclose(param.data, [1.9])

    def test_momentum(self):
        """动量：v = 0.9*v + grad；param -= lr*v"""
        param = Tensor(np.array([0.0]), requires_grad=True)
        param.grad = np.array([1.0])

        opt = SGD([param], lr=0.1, momentum=0.9)

        # 第一步：v = 0*0.9 + 1 = 1；param = 0 - 0.1*1 = -0.1
        opt.step()
        np.testing.assert_allclose(param.data, [-0.1], atol=1e-10)

        # 第二步：v = 0.9*1 + 1 = 1.9；param = -0.1 - 0.1*1.9 = -0.29
        param.grad = np.array([1.0])
        opt.step()
        np.testing.assert_allclose(param.data, [-0.29], atol=1e-10)

    def test_converges_quadratic(self):
        """SGD 能收敛到 f(x) = x^2 的最小值点 x=0"""
        x = Tensor(np.array([5.0]), requires_grad=True)
        opt = SGD([x], lr=0.1)

        for _ in range(100):
            loss = (x ** 2).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()

        assert abs(x.data[0]) < 1e-3, f"未收敛，x = {x.data[0]}"


# ──────────────────────────────────────────────────────────────
# Adam
# ──────────────────────────────────────────────────────────────

class TestAdam:

    def test_basic_step(self):
        """Adam 第一步更新后参数有变化"""
        param = Tensor(np.array([1.0, 2.0]), requires_grad=True)
        param.grad = np.array([1.0, 1.0])
        orig_data = param.data.copy()

        opt = Adam([param], lr=0.001)
        opt.step()

        assert not np.allclose(param.data, orig_data), "Adam 更新后参数应发生变化"

    def test_zero_grad(self):
        param = Tensor(np.array([1.0]), requires_grad=True)
        param.grad = np.array([0.5])
        opt = Adam([param], lr=0.001)
        opt.zero_grad()
        np.testing.assert_allclose(param.grad, [0.0])

    def test_timestep_increments(self):
        """每次 step 后时间步 t 增加 1"""
        param = Tensor(np.array([1.0]), requires_grad=True)
        param.grad = np.array([0.1])
        opt = Adam([param], lr=0.001)

        for i in range(1, 4):
            opt.step()
            assert opt.t == i, f"时间步应为 {i}，实际为 {opt.t}"
            param.grad = np.array([0.1])

    def test_converges_quadratic(self):
        """Adam 能收敛到 f(x) = x^2 的最小值"""
        x = Tensor(np.array([5.0]), requires_grad=True)
        opt = Adam([x], lr=0.1)

        for _ in range(200):
            loss = (x ** 2).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()

        assert abs(x.data[0]) < 1e-3, f"未收敛，x = {x.data[0]}"

    def test_adam_vs_sgd_rosenbrock(self):
        """Adam 在 Rosenbrock 函数上比 SGD 收敛更快（步数更少）"""
        # Rosenbrock：f(x,y) = (1-x)^2 + 100*(y-x^2)^2，最小值在 (1,1)
        # 用两个独立标量 Tensor 代替向量下标，避免 Tensor 不支持 [] 索引
        def count_to_threshold(OptimizerClass, lr, max_steps=5000, tol=0.01):
            px = Tensor(np.array([-1.0]), requires_grad=True)
            py = Tensor(np.array([ 1.0]), requires_grad=True)
            opt = OptimizerClass([px, py], lr=lr)
            for step in range(max_steps):
                loss = ((Tensor(1.0) - px) ** 2 +
                        Tensor(100.0) * (py - px ** 2) ** 2).sum()
                opt.zero_grad()
                loss.backward()
                opt.step()
                if abs(px.data[0] - 1.0) < tol and abs(py.data[0] - 1.0) < tol:
                    return step
            return max_steps

        sgd_steps  = count_to_threshold(SGD, lr=0.001)
        adam_steps = count_to_threshold(Adam, lr=0.01)
        assert adam_steps < sgd_steps, \
            f"Adam ({adam_steps} 步) 应比 SGD ({sgd_steps} 步) 收敛更快"


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
