"""Linear Regression and Logistic Regression, written from scratch with NumPy.

These are the simplest "learning machines". Understanding them makes deep learning
much easier: a neural network is built from many tiny pieces just like these.

    Linear regression    : predict a NUMBER        prediction = w*x + b
    Logistic regression  : predict a PROBABILITY   p = sigmoid(w*x + b)

Both learn with GRADIENT DESCENT: guess -> measure error -> step downhill -> repeat.
"""
import numpy as np


def sigmoid(z):
    """Squash any number into the range 0..1 (an S-shaped curve)."""
    return 1 / (1 + np.exp(-np.clip(z, -60, 60)))


# ----------------------------------------------------------------------------
class LinearRegression:
    """Predicts a NUMBER with a straight line:   prediction = w * x + b"""

    def __init__(self, n_features=1):
        self.w = np.zeros(n_features)
        self.b = 0.0

    def predict(self, X):
        return X @ self.w + self.b

    def loss(self, X, y):
        error = self.predict(X) - y
        return float(np.mean(error ** 2))

    def gradients(self, X, y):
        error = self.predict(X) - y
        dw = 2 * X.T @ error / len(y)
        db = 2 * error.mean()
        return dw, db

    def score(self, X, y):
        wrong = ((y - self.predict(X)) ** 2).sum()
        spread = ((y - y.mean()) ** 2).sum()
        return float(1 - wrong / spread) if spread > 0 else 0.0


# ----------------------------------------------------------------------------
class LogisticRegression:
    """Predicts a PROBABILITY (0 to 1) of class 1:   p = sigmoid(w * x + b)"""

    def __init__(self, n_features=1):
        self.w = np.zeros(n_features)
        self.b = 0.0

    def predict_proba(self, X):
        return sigmoid(X @ self.w + self.b)

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)

    def loss(self, X, y):
        p = np.clip(self.predict_proba(X), 1e-12, 1 - 1e-12)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

    def gradients(self, X, y):
        error = self.predict_proba(X) - y
        dw = X.T @ error / len(y)
        db = error.mean()
        return dw, db

    def score(self, X, y):
        return float((self.predict(X) == y).mean())


# ----------------------------------------------------------------------------
def gradient_descent(model, X, y, lr=0.1, steps=100, normalize=True):
    """Teach `model` by walking downhill on the loss. Returns every step so the UI can replay it."""
    mu = X.mean(axis=0) if normalize else np.zeros(X.shape[1])
    sd = np.where(X.std(axis=0) < 1e-9, 1.0, X.std(axis=0)) if normalize else np.ones(X.shape[1])
    Z = (X - mu) / sd                       # scaled inputs: centred on 0, spread of 1
    m = type(model)(X.shape[1])             # work on a scaled copy of the model
    m.w = model.w * sd
    m.b = model.b + (model.w * mu).sum()
    history, diverged = [], False
    with np.errstate(all="ignore"):
        for step in range(steps + 1):
            loss = m.loss(Z, y)
            if not np.isfinite(loss) or loss > 1e6:
                diverged = True             # steps were so big the loss exploded
                break
            history.append(dict(step=step, w=(m.w / sd).tolist(), b=float(m.b - (m.w * mu / sd).sum()),
                                loss=loss, score=m.score(Z, y)))
            dw, db = m.gradients(Z, y)
            m.w = m.w - lr * dw             # step downhill
            m.b = m.b - lr * db
    model.w, model.b = np.array(history[-1]["w"]), history[-1]["b"]
    return history, diverged


def least_squares(X, y):
    """The exact best line, found directly with maths (no stepping needed)."""
    A = np.hstack([X, np.ones((len(X), 1))])
    sol = np.linalg.lstsq(A, y, rcond=None)[0]
    return sol[:-1], float(sol[-1])


def loss_surface(kind, x, y, w_range, b_range, n=81):
    """Loss for every (w, b) pair on a grid -> the 'landscape' gradient descent walks on."""
    ws = np.linspace(w_range[0], w_range[1], n)
    bs = np.linspace(b_range[0], b_range[1], n)
    z = ws[None, :, None] * x[None, None, :] + bs[:, None, None]      # (b, w, point)
    if kind == "linear":
        grid = ((z - y) ** 2).mean(axis=-1)
    else:
        p = np.clip(sigmoid(z), 1e-12, 1 - 1e-12)
        grid = -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean(axis=-1)
    return np.round(grid, 3).tolist()


# ----------------------------------------------------------------------------
# Example data sets (all features live on a 0..10 scale so pictures stay simple)
def make_dataset(kind, name, seed=1):
    rng = np.random.default_rng(seed)
    if kind == "linear":
        n = 30
        x = rng.uniform(0.5, 9.5, n)
        if name == "car":
            y = 9 - 0.75 * x + rng.normal(0, 0.6, n)
        elif name == "plant":
            y = 0.45 * x + 0.8 + rng.normal(0, 0.5, n)
        elif name == "noisy":
            y = 0.6 * x + 2 + rng.normal(0, 1.9, n)
        else:                                   # "study" and "outliers"
            y = 0.7 * x + 1.5 + rng.normal(0, 0.6, n)
            if name == "outliers":
                x[:2], y[:2] = [9.2, 8.8], [0.6, 1.0]
        return np.clip(x, 0.2, 9.8)[:, None], np.clip(y, 0.2, 9.8)
    if name in ("pass", "overlap", "clean"):    # logistic, 1 feature
        n = 40
        x = rng.uniform(0.5, 9.5, n)
        k = {"pass": 1.5, "overlap": 0.6, "clean": 6.0}[name]
        y = (rng.random(n) < 1 / (1 + np.exp(-k * (x - 5)))).astype(float)
        y[np.argmin(x)], y[np.argmax(x)] = 0, 1
        return x[:, None], y
    centers = {"spam": ([3, 3], [7, 7], 1.2), "overlap2": ([3.5, 3.5], [6.5, 6.5], 2.0),
               "diag": ([2.5, 7.5], [7.5, 2.5], 1.3)}
    if name in centers:
        c0, c1, s = centers[name]
        X = np.vstack([rng.normal(c0, s, (25, 2)), rng.normal(c1, s, (25, 2))])
        y = np.r_[np.zeros(25), np.ones(25)]
    else:                                       # "xor": opposite corners share a class
        X = np.vstack([rng.normal(c, 1.0, (12, 2)) for c in ([2.5, 2.5], [7.5, 7.5], [2.5, 7.5], [7.5, 2.5])])
        y = np.r_[np.zeros(24), np.ones(24)]
    return np.clip(X, 0.2, 9.8), y


# ----------------------------------------------------------------------------
def handle(path, d):
    """JSON API used by the UI."""
    op = path.rsplit("/", 1)[-1]
    if op == "dataset":
        X, y = make_dataset(d["kind"], d["name"], int(d.get("seed", 1)))
        return {"X": np.round(X, 3).tolist(), "y": np.round(y, 3).tolist()}
    X = np.array(d.get("X", []), dtype=float).reshape(len(d.get("X", [])), -1)
    y = np.array(d.get("y", []), dtype=float)
    if op == "predict":
        z = X @ np.array(d["w"], dtype=float) + float(d["b"])
        return {"z": z.tolist(), "out": (z if d["kind"] == "linear" else 1 / (1 + np.exp(-np.clip(z, -60, 60)))).tolist()}
    if len(y) < 2:
        return {"error": "Add at least 2 points first."}
    if op == "best":
        w, b = least_squares(X, y)
        m = LinearRegression(X.shape[1]); m.w, m.b = w, b
        return {"w": w.tolist(), "b": b, "mse": m.loss(X, y), "r2": m.score(X, y)}
    if op == "surface":
        return {"grid": loss_surface(d["kind"], X[:, 0], y, d["wr"], d["br"])}
    if op == "train":
        model = LinearRegression(X.shape[1]) if d["kind"] == "linear" else LogisticRegression(X.shape[1])
        model.w, model.b = np.array(d["w0"], dtype=float), float(d["b0"])
        history, diverged = gradient_descent(model, X, y, float(d["lr"]), int(d["steps"]), bool(d.get("normalize", True)))
        return {"history": history, "diverged": diverged}
    return {"error": "unknown route"}
