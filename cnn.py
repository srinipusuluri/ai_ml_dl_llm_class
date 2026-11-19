"""A tiny Convolutional Neural Network written from scratch in NumPy.

Everything a CNN does is spelled out so students can read it:

    image 28x28
      -> Conv 3x3 (8 filters)  -> ReLU      "find small strokes / edges"
      -> MaxPool 2x2                          "keep the strongest response, shrink"
      -> Conv 3x3 (16 filters) -> ReLU      "combine strokes into curves / corners"
      -> MaxPool 2x2
      -> Flatten -> Dense (fully connected)   "vote for each letter"
      -> Softmax                              "turn votes into probabilities"

Training = repeat { forward pass -> loss -> backward pass (gradients) -> update }.
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


# ----------------------------------------------------------------------------
# Layers (forward + backward)
# ----------------------------------------------------------------------------
def conv_forward(x, W, b):
    """x: (N,C,H,W)  W: (F,C,k,k)  b: (F,)  ->  (N,F,H-k+1,W-k+1)

    Slide every filter over the image; at each position multiply the patch
    by the filter weights and add them up (a dot product).
    """
    N, C, H, Wd = x.shape
    F, _, k, _ = W.shape
    oh, ow = H - k + 1, Wd - k + 1
    # every k x k patch of the image, laid out as one row ("im2col")
    cols = sliding_window_view(x, (k, k), axis=(2, 3))          # N,C,oh,ow,k,k
    cols = cols.transpose(0, 2, 3, 1, 4, 5).reshape(N * oh * ow, C * k * k)
    out = cols @ W.reshape(F, -1).T + b                          # all dot products at once
    out = out.reshape(N, oh, ow, F).transpose(0, 3, 1, 2)
    return out, cols


def conv_backward(dout, cols, x_shape, W):
    """Gradients of the loss w.r.t. filters, bias and the layer input."""
    N, C, H, Wd = x_shape
    F, _, k, _ = W.shape
    oh, ow = H - k + 1, Wd - k + 1
    d = dout.transpose(0, 2, 3, 1).reshape(-1, F)
    dW = (d.T @ cols).reshape(W.shape)
    db = d.sum(axis=0)
    dcols = (d @ W.reshape(F, -1)).reshape(N, oh, ow, C, k, k)
    dx = np.zeros(x_shape)
    for i in range(k):
        for j in range(k):
            dx[:, :, i:i + oh, j:j + ow] += dcols[:, :, :, :, i, j].transpose(0, 3, 1, 2)
    return dx, dW, db


def relu_forward(x):
    return np.maximum(x, 0)


def relu_backward(dout, x):
    return dout * (x > 0)


def pool_forward(x):
    """2x2 max pooling: keep the largest value in each 2x2 block."""
    N, C, H, W = x.shape
    H2, W2 = H // 2, W // 2
    xr = x[:, :, :H2 * 2, :W2 * 2].reshape(N, C, H2, 2, W2, 2)
    return xr.max(axis=(3, 5)), xr


def pool_backward(dout, xr, x_shape):
    out = xr.max(axis=(3, 5), keepdims=True)
    mask = (xr == out)
    mask = mask / mask.sum(axis=(3, 5), keepdims=True)           # split ties evenly
    dxr = mask * dout[:, :, :, None, :, None]
    N, C, H2, _, W2, _ = xr.shape
    dx = np.zeros(x_shape)
    dx[:, :, :H2 * 2, :W2 * 2] = dxr.reshape(N, C, H2 * 2, W2 * 2)
    return dx


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


# ----------------------------------------------------------------------------
# The network
# ----------------------------------------------------------------------------
class CNN:
    def __init__(self, n_classes, f1=8, f2=16, seed=0):
        rng = np.random.default_rng(seed)
        self.n_classes, self.f1, self.f2 = n_classes, f1, f2
        # He initialisation: random small numbers -> the untrained net knows nothing
        self.p = {
            "W1": rng.normal(0, np.sqrt(2 / 9), (f1, 1, 3, 3)),
            "b1": np.zeros(f1),
            "W2": rng.normal(0, np.sqrt(2 / (f1 * 9)), (f2, f1, 3, 3)),
            "b2": np.zeros(f2),
            "W3": rng.normal(0, np.sqrt(1 / (f2 * 25)), (f2 * 25, n_classes)),
            "b3": np.zeros(n_classes),
        }
        # Adam optimiser state
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.t = 0

    # -- forward ---------------------------------------------------------
    def forward(self, x):
        """x: (N,1,28,28) in [0,1].  Returns probabilities and a cache of every
        intermediate result (the cache is what the UI visualises)."""
        p, c = self.p, {}
        c["x"] = x
        c["z1"], c["cols1"] = conv_forward(x, p["W1"], p["b1"])
        c["a1"] = relu_forward(c["z1"])
        c["p1"], c["xr1"] = pool_forward(c["a1"])
        c["z2"], c["cols2"] = conv_forward(c["p1"], p["W2"], p["b2"])
        c["a2"] = relu_forward(c["z2"])
        c["p2"], c["xr2"] = pool_forward(c["a2"])
        c["flat"] = c["p2"].reshape(len(x), -1)
        c["logits"] = c["flat"] @ p["W3"] + p["b3"]
        c["probs"] = softmax(c["logits"])
        return c["probs"], c

    def predict(self, x):
        return self.forward(x)[0]

    # -- loss + backward ---------------------------------------------------
    def loss_and_grads(self, x, y):
        probs, c = self.forward(x)
        N = len(x)
        loss = -np.log(probs[np.arange(N), y] + 1e-12).mean()   # cross-entropy
        g = {}
        dlogits = probs.copy()
        dlogits[np.arange(N), y] -= 1                           # softmax + CE gradient
        dlogits /= N
        g["W3"] = c["flat"].T @ dlogits
        g["b3"] = dlogits.sum(0)
        dflat = dlogits @ self.p["W3"].T
        dp2 = dflat.reshape(c["p2"].shape)
        da2 = pool_backward(dp2, c["xr2"], c["a2"].shape)
        dz2 = relu_backward(da2, c["z2"])
        dp1, g["W2"], g["b2"] = conv_backward(dz2, c["cols2"], c["p1"].shape, self.p["W2"])
        da1 = pool_backward(dp1, c["xr1"], c["a1"].shape)
        dz1 = relu_backward(da1, c["z1"])
        _, g["W1"], g["b1"] = conv_backward(dz1, c["cols1"], x.shape, self.p["W1"])
        return loss, g, probs

    # -- update ------------------------------------------------------------
    def step(self, grads, lr=0.003, b1=0.9, b2=0.999, eps=1e-8):
        """Adam: nudge every weight a little against its gradient."""
        self.t += 1
        for k in self.p:
            self.m[k] = b1 * self.m[k] + (1 - b1) * grads[k]
            self.v[k] = b2 * self.v[k] + (1 - b2) * grads[k] ** 2
            mh = self.m[k] / (1 - b1 ** self.t)
            vh = self.v[k] / (1 - b2 ** self.t)
            self.p[k] -= lr * mh / (np.sqrt(vh) + eps)

    # -- persistence -------------------------------------------------------
    def clone(self):
        n = CNN(self.n_classes, self.f1, self.f2)
        n.p = {k: v.copy() for k, v in self.p.items()}
        n.m = {k: v.copy() for k, v in self.m.items()}
        n.v = {k: v.copy() for k, v in self.v.items()}
        n.t = self.t
        return n
