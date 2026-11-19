"""Sanity checks: are the hand-written gradients correct, and can it learn?
Run:  .venv/bin/python test_cnn.py
"""
import numpy as np
from cnn import CNN


def grad_check():
    rng = np.random.default_rng(1)
    net = CNN(4, f1=3, f2=4, seed=2)
    x = rng.random((3, 1, 28, 28))
    y = np.array([0, 2, 3])
    _, grads, _ = net.loss_and_grads(x, y)
    worst = 0
    for k in net.p:
        for _ in range(6):
            idx = tuple(rng.integers(0, s) for s in net.p[k].shape)
            old = net.p[k][idx]
            net.p[k][idx] = old + 1e-5; lp, _, _ = net.loss_and_grads(x, y)
            net.p[k][idx] = old - 1e-5; lm, _, _ = net.loss_and_grads(x, y)
            net.p[k][idx] = old
            num = (lp - lm) / 2e-5
            ana = grads[k][idx]
            worst = max(worst, abs(num - ana) / max(1e-8, abs(num) + abs(ana)))
    print(f"gradient check: worst relative error = {worst:.2e}")
    assert worst < 1e-4


def overfit_check():
    rng = np.random.default_rng(0)
    net = CNN(3, seed=0)
    x = rng.random((12, 1, 28, 28)); y = rng.integers(0, 3, 12)
    first = None
    for _ in range(80):
        loss, g, _ = net.loss_and_grads(x, y); first = first or loss
        net.step(g, lr=0.01)
    print(f"loss {first:.3f} -> {loss:.3f}")
    assert loss < first * 0.2


if __name__ == "__main__":
    grad_check(); overfit_check(); print("OK")
