"""Checks for the MNIST toy code: hand-written gradients, per-example clipping, the
aggregation-error diagnostic and the training schedules. Run: python -m pytest tests"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'code'))
import toy_mnist as tm  # noqa: E402

torch.set_default_dtype(torch.float64)


def small_problem(K=3, n=2, bs=5, d=7, r=3, c=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    xb = torch.rand(1, n, bs, d, generator=g)
    yb = torch.nn.functional.one_hot(torch.randint(0, c, (1, n, bs), generator=g), c).double()
    a = torch.randn(K, n, d, r, generator=g)
    b = torch.randn(K, n, r, d, generator=g)
    W = torch.randn(d, c, generator=g)
    return xb, yb, a, b, W


def autograd_loss(x, y, a, b, W):  # x (bs, d), y one-hot (bs, c), mean cross-entropy
    return -(torch.log_softmax(torch.relu(x @ a @ b) @ W, -1) * y).sum(-1).mean()


def test_gradients_match_autograd():
    xb, yb, a, b, W = small_problem()
    ones = torch.ones(a.shape[0], 1, 1, 1)
    gA, gB, loss = tm.lora_grads(xb, yb, a, b, W, ones, ones)
    for k in range(a.shape[0]):
        for i in range(a.shape[1]):
            ak, bk = a[k, i].clone().requires_grad_(), b[k, i].clone().requires_grad_()
            lo = autograd_loss(xb[0, i], yb[0, i], ak, bk, W)
            lo.backward()
            assert torch.allclose(loss[k, i], lo)
            assert torch.allclose(gA[k, i], ak.grad, atol=1e-10)
            assert torch.allclose(gB[k, i], bk.grad, atol=1e-10)


def test_per_example_clipping_matches_explicit_loop():
    xb, yb, a, b, W = small_problem(K=2, n=2, bs=6)
    clip = torch.tensor([0.5, 0.0]).view(2, 1, 1)   # config 1 has clipping off
    mA = torch.tensor([1.0, 1.0]).view(2, 1, 1, 1)
    mB = torch.tensor([1.0, 1.0]).view(2, 1, 1, 1)
    gA, gB, _ = tm.lora_grads(xb, yb, a, b, W, mA, mB, clip, torch.zeros_like(clip))
    for k in range(2):
        for i in range(2):
            sA, sB = torch.zeros_like(a[k, i]), torch.zeros_like(b[k, i])
            for j in range(xb.shape[2]):
                ak, bk = a[k, i].clone().requires_grad_(), b[k, i].clone().requires_grad_()
                autograd_loss(xb[0, i, j:j + 1], yb[0, i, j:j + 1], ak, bk, W).backward()
                norm = torch.sqrt(ak.grad.pow(2).sum() + bk.grad.pow(2).sum())
                f = min(1.0, float(clip[k]) / float(norm)) if clip[k] > 0 else 1.0
                sA += f * ak.grad
                sB += f * bk.grad
            assert torch.allclose(gA[k, i], sA / xb.shape[2], atol=1e-10)
            assert torch.allclose(gB[k, i], sB / xb.shape[2], atol=1e-10)


def test_clipping_respects_frozen_matrix():
    # when only B is trained, the clipping norm must ignore A's gradient
    xb, yb, a, b, W = small_problem(K=1, n=1, bs=4)
    clip = torch.tensor([0.3]).view(1, 1, 1)
    mA, mB = torch.zeros(1, 1, 1, 1), torch.ones(1, 1, 1, 1)
    _, gB, _ = tm.lora_grads(xb, yb, a, b, W, mA, mB, clip, torch.zeros_like(clip))
    sB = torch.zeros_like(b[0, 0])
    for j in range(4):
        bk = b[0, 0].clone().requires_grad_()
        autograd_loss(xb[0, 0, j:j + 1], yb[0, 0, j:j + 1], a[0, 0], bk, W).backward()
        sB += min(1.0, 0.3 / float(bk.grad.norm())) * bk.grad
    assert torch.allclose(gB[0, 0], sB / 4, atol=1e-10)


def test_aggregation_error_formula_and_exactness():
    torch.manual_seed(0)
    K, n = 2, 3
    A, B = torch.randn(K, tm.D, tm.R) * 0.05, torch.randn(K, tm.R, tm.D) * 0.05
    a = A.unsqueeze(1) + 0.01 * torch.randn(K, n, tm.D, tm.R)
    b = B.unsqueeze(1) + 0.01 * torch.randn(K, n, tm.R, tm.D)
    err = tm.aggregation_error(a, b, A, B)
    for k in range(K):
        ideal = sum(a[k, i] @ b[k, i] for i in range(n)) / n
        naive = a[k].mean(0) @ b[k].mean(0)
        want = (ideal - naive).norm() / (ideal - A[k] @ B[k]).norm()
        assert abs(err[k] - float(want)) < 1e-8
    # RoLoRA / FFA-LoRA round: every client shares the same A, so averaging B is exact
    a_shared = A.unsqueeze(1).expand(K, n, tm.D, tm.R).clone()
    assert max(tm.aggregation_error(a_shared, b, A, B)) < 1e-6


def test_schedules():
    assert [tm.trains('rolora', t) for t in (1, 2, 3, 4)] == [(0, 1), (1, 0), (0, 1), (1, 0)]
    assert [tm.trains('rolora_block2', t) for t in (1, 2, 3, 4, 5)] == [(0, 1), (0, 1), (1, 0), (1, 0), (0, 1)]
    assert tm.trains('ffa', 2) == (0, 1) and tm.trains('fedavg', 2) == (1, 1)


def test_config_parser():
    cfg = tm.parse_config('rolora:0.05:mom=0.9:cdp=1.5/0.8')
    assert cfg['method'] == 'rolora' and cfg['lr'] == 0.05 and cfg['mom'] == 0.9
    assert cfg['cdp_clip'] == 1.5 and cfg['cdp_z'] == 0.8 and cfg['rdp_clip'] == 0.0
