"""Checks for the Transformer: is the hand-written backprop right, and does it learn the language?
Run:  .venv/bin/python test_transformer.py
"""
import time
import numpy as np
import transformer as T


def grad_check():
    rng = np.random.default_rng(1)
    net = T.TinyTransformer(10, d=8, heads=2, d_ff=12, n_layers=2, seed=3)
    ids = rng.integers(2, 10, (3, 5)); tg = rng.integers(2, 10, (3, 5)); mask = np.ones((3, 5)); mask[0, 4] = 0
    _, grads, _ = net.loss_and_grads(ids, tg, mask)
    worst = 0
    for k in net.p:
        for _ in range(5):
            idx = tuple(rng.integers(0, s) for s in net.p[k].shape)
            old = net.p[k][idx]
            net.p[k][idx] = old + 1e-5; lp = net.loss_and_grads(ids, tg, mask)[0]
            net.p[k][idx] = old - 1e-5; lm = net.loss_and_grads(ids, tg, mask)[0]
            net.p[k][idx] = old
            num, ana = (lp - lm) / 2e-5, grads[k][idx]
            worst = max(worst, abs(num - ana) / max(1e-7, abs(num) + abs(ana)))
    print(f"gradient check (2 layers, masked): worst relative error = {worst:.2e}")
    assert worst < 1e-4


def learns():
    lab = T.Lab()
    t0 = time.time()
    lab.train(steps=600, lr=0.003, batch=32, delay=0)
    s = lab.status()
    print(f"trained 600 steps in {time.time() - t0:.1f}s  | loss {s['loss'][0]:.2f} -> {np.mean(s['loss'][-20:]):.3f} "
          f"(floor {T.FLOOR_LOSS:.3f}) | test acc {s['test'][-1]['acc']:.2f} (ceiling {T.CEIL_ACC:.2f}) | params {lab.model.n_params()}")
    for pr in ["the cat eats", "the dog eats", "the cat sleeps on the", "the dog sleeps on the", "the cat chases the", "the dog chases the", "the girl plays with the"]:
        p = T.word_probs(lab.model.next_logits(T.words_to_ids(pr.split())))
        top = np.argsort(-p)[:3]
        print(f"  {pr:26s} -> " + ", ".join(f"{T.WORDS[i]} {p[i]:.2f}" for i in top))
    print("  sample:", " ".join(lab.sample(["the"], 0.7, 9, seed=3)))


if __name__ == "__main__":
    grad_check(); learns()
