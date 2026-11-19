"""A tiny GPT-style Transformer that learns to predict the NEXT WORD, in pure NumPy.

    words -> token ids -> embeddings (+ position) -> [ self-attention -> feed-forward ] -> scores -> probabilities

It is trained on a small made-up language ("the hungry cat eats fish .") so you can watch it
discover grammar first, and then simple facts (dogs eat meat, cats drink milk ...).
Real chatbots use exactly these ideas, just with billions of numbers instead of ~15,000.
"""
import threading
import time
from collections import Counter, defaultdict

import numpy as np

# ----------------------------------------------------------------------------
# The mini language
# ----------------------------------------------------------------------------
ADJECTIVES = ["big", "small", "happy", "hungry"]
BEHAVIOURS = {
    "cat": ["eats fish", "drinks milk", "chases the mouse", "sleeps on the sofa", "sits on the mat"],
    "dog": ["eats meat", "plays with the ball", "chases the cat", "sleeps on the mat", "barks loudly"],
    "bird": ["eats seeds", "sings loudly", "flies in the sky", "sits on the tree"],
    "mouse": ["eats cheese", "runs in the house", "sleeps in the house"],
    "girl": ["reads books", "drinks juice", "plays with the ball", "walks in the garden"],
    "boy": ["kicks the ball", "eats apples", "walks in the garden", "reads books"],
}
CATEGORY = {}                                   # word -> group (used for colours in the UI)
for w in ["the"]: CATEGORY[w] = "function"
for w in ["on", "in", "with"]: CATEGORY[w] = "function"
for w in ADJECTIVES: CATEGORY[w] = "adjective"
for w in BEHAVIOURS: CATEGORY[w] = "who"
for w in ["eats", "drinks", "chases", "sleeps", "sits", "barks", "plays", "sings", "flies", "runs", "reads", "walks", "kicks"]:
    CATEGORY[w] = "verb"
for w in ["fish", "milk", "meat", "seeds", "cheese", "juice", "apples", "books", "sofa", "mat", "tree", "sky", "house",
          "garden", "ball", "loudly"]:
    CATEGORY[w] = "thing"
CATEGORY["."] = "function"
GROUP_ORDER = ["function", "adjective", "who", "verb", "thing"]


def build_sentences():
    out = []
    for subj, acts in BEHAVIOURS.items():
        for adj in [None] + ADJECTIVES:
            for act in acts:
                out.append(["the"] + ([adj] if adj else []) + [subj] + act.split() + ["."])
    return out


SENTENCES = build_sentences()
WORDS = ["<pad>", "<s>"] + sorted({w for s in SENTENCES for w in s}, key=lambda w: (GROUP_ORDER.index(CATEGORY[w]), w))
STOI = {w: i for i, w in enumerate(WORDS)}
PAD, START = 0, 1
MAX_LEN = 12                                    # longest text the position table can handle
SEQS = [[START] + [STOI[w] for w in s] for s in SENTENCES]


def make_batch(seqs):
    """Pad sentences to equal length. Input = all but the last token, target = the same text shifted by one."""
    L = max(len(s) for s in seqs) - 1
    X = np.zeros((len(seqs), L), dtype=int)
    Y = np.zeros((len(seqs), L), dtype=int)
    M = np.zeros((len(seqs), L))
    for i, s in enumerate(seqs):
        X[i, :len(s) - 1], Y[i, :len(s) - 1], M[i, :len(s) - 1] = s[:-1], s[1:], 1
    return X, Y, M


def entropy_floor():
    """The best loss / accuracy ANY model could get on this language (the next word is genuinely uncertain)."""
    nxt = defaultdict(Counter)
    for s in SEQS:
        for t in range(1, len(s)):
            nxt[tuple(s[:t])][s[t]] += 1
    total = ent = best = 0
    for c in nxt.values():
        n = sum(c.values())
        total += n
        ent -= sum(v * np.log(v / n) for v in c.values())
        best += max(c.values())
    return ent / total, best / total


# ----------------------------------------------------------------------------
# The model
# ----------------------------------------------------------------------------
def softmax(x):
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def grad_of_matmul(A, dY):
    """Gradient of the weights in  Y = A @ W  (sum over every batch item and position)."""
    return A.reshape(-1, A.shape[-1]).T @ dY.reshape(-1, dY.shape[-1])


class TinyTransformer:
    def __init__(self, vocab_size, d=32, heads=2, d_ff=64, n_layers=1, seed=0):
        rng = np.random.default_rng(seed)
        self.V, self.d, self.h, self.d_ff, self.n_layers = vocab_size, d, heads, d_ff, n_layers
        init = lambda *shape: rng.normal(0, 1 / np.sqrt(shape[0]), shape)
        self.p = {"tok": rng.normal(0, 0.1, (vocab_size, d)), "pos": rng.normal(0, 0.1, (MAX_LEN, d)),
                  "Wout": init(d, vocab_size), "bout": np.zeros(vocab_size)}
        for l in range(n_layers):
            for name in ["Wq", "Wk", "Wv", "Wo"]:
                self.p[f"{l}.{name}"] = init(d, d)
            self.p[f"{l}.W1"], self.p[f"{l}.b1"] = init(d, d_ff), np.zeros(d_ff)
            self.p[f"{l}.W2"], self.p[f"{l}.b2"] = init(d_ff, d), np.zeros(d)
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.t = 0

    def n_params(self):
        return int(sum(v.size for v in self.p.values()))

    # ---- one Transformer block: attention + feed-forward, each with a residual connection ----
    def block_forward(self, l, X):
        p, (B, T, d), H = self.p, X.shape, self.h
        dk = d // H
        q = (X @ p[f"{l}.Wq"]).reshape(B, T, H, dk).transpose(0, 2, 1, 3)
        k = (X @ p[f"{l}.Wk"]).reshape(B, T, H, dk).transpose(0, 2, 1, 3)
        v = (X @ p[f"{l}.Wv"]).reshape(B, T, H, dk).transpose(0, 2, 1, 3)
        scores = q @ k.transpose(0, 1, 3, 2) / np.sqrt(dk)
        scores = np.where(np.tril(np.ones((T, T), bool)), scores, -1e9)
        att = softmax(scores)
        ctx = (att @ v).transpose(0, 2, 1, 3).reshape(B, T, d)
        H1 = X + ctx @ p[f"{l}.Wo"]
        Z = H1 @ p[f"{l}.W1"] + p[f"{l}.b1"]
        A = np.maximum(Z, 0)
        H2 = H1 + A @ p[f"{l}.W2"] + p[f"{l}.b2"]
        return H2, dict(X=X, q=q, k=k, v=v, scores=scores, att=att, ctx=ctx, H1=H1, Z=Z, A=A, H2=H2)

    def block_backward(self, l, c, dH2, g):
        p, (B, T, d), H = self.p, c["X"].shape, self.h
        dk = d // H
        g[f"{l}.W2"], g[f"{l}.b2"] = grad_of_matmul(c["A"], dH2), dH2.sum((0, 1))
        dZ = (dH2 @ p[f"{l}.W2"].T) * (c["Z"] > 0)
        g[f"{l}.W1"], g[f"{l}.b1"] = grad_of_matmul(c["H1"], dZ), dZ.sum((0, 1))
        dH1 = dH2 + dZ @ p[f"{l}.W1"].T
        g[f"{l}.Wo"] = grad_of_matmul(c["ctx"], dH1)
        dctx = (dH1 @ p[f"{l}.Wo"].T).reshape(B, T, H, dk).transpose(0, 2, 1, 3)
        datt = dctx @ c["v"].transpose(0, 1, 3, 2)
        dv = c["att"].transpose(0, 1, 3, 2) @ dctx
        dscores = c["att"] * (datt - (datt * c["att"]).sum(-1, keepdims=True)) / np.sqrt(dk)
        dq, dk_ = dscores @ c["k"], dscores.transpose(0, 1, 3, 2) @ c["q"]
        merge = lambda t: t.transpose(0, 2, 1, 3).reshape(B, T, d)
        dq, dk_, dv = merge(dq), merge(dk_), merge(dv)
        for name, dm in [("Wq", dq), ("Wk", dk_), ("Wv", dv)]:
            g[f"{l}.{name}"] = grad_of_matmul(c["X"], dm)
        return dH1 + dq @ p[f"{l}.Wq"].T + dk_ @ p[f"{l}.Wk"].T + dv @ p[f"{l}.Wv"].T

    # ---- whole model ----
    def forward(self, ids):
        B, T = ids.shape
        X = self.p["tok"][ids] + self.p["pos"][:T]
        cache = dict(ids=ids, layers=[])
        for l in range(self.n_layers):
            X, c = self.block_forward(l, X)
            cache["layers"].append(c)
        cache["X"] = X
        cache["logits"] = X @ self.p["Wout"] + self.p["bout"]
        return cache["logits"], cache

    def loss_and_grads(self, ids, targets, mask):
        logits, cache = self.forward(ids)
        probs = softmax(logits)
        n = mask.sum()
        picked = np.take_along_axis(probs, targets[..., None], axis=-1)[..., 0]
        loss = float(-(np.log(picked + 1e-12) * mask).sum() / n)
        dlogits = probs.copy()
        np.put_along_axis(dlogits, targets[..., None], np.take_along_axis(dlogits, targets[..., None], -1) - 1, -1)
        dlogits *= mask[..., None] / n
        g = {"Wout": grad_of_matmul(cache["X"], dlogits), "bout": dlogits.sum((0, 1))}
        dX = dlogits @ self.p["Wout"].T
        for l in reversed(range(self.n_layers)):
            dX = self.block_backward(l, cache["layers"][l], dX, g)
        g["tok"] = np.zeros_like(self.p["tok"])
        np.add.at(g["tok"], ids, dX)
        g["pos"] = np.zeros_like(self.p["pos"])
        g["pos"][:ids.shape[1]] = dX.sum(0)
        return loss, g, probs

    def step(self, grads, lr=0.003, b1=0.9, b2=0.999, eps=1e-8):
        self.t += 1
        for k in self.p:
            self.m[k] = b1 * self.m[k] + (1 - b1) * grads[k]
            self.v[k] = b2 * self.v[k] + (1 - b2) * grads[k] ** 2
            self.p[k] -= lr * (self.m[k] / (1 - b1 ** self.t)) / (np.sqrt(self.v[k] / (1 - b2 ** self.t)) + eps)

    def next_logits(self, ids):
        """Scores for the word that comes after `ids` (a plain list of token ids)."""
        return self.forward(np.array([ids]))[0][0, -1]


# ----------------------------------------------------------------------------
# Live training state shared with the web UI
# ----------------------------------------------------------------------------
PROMPTS = ["the cat", "the dog eats", "the cat sleeps on the", "the dog chases the"]
rng0 = np.random.default_rng(0)
_perm = rng0.permutation(len(SEQS))
TEST = [SEQS[i] for i in _perm[:15]]
TRAIN = [SEQS[i] for i in _perm[15:]]
FLOOR_LOSS, CEIL_ACC = entropy_floor()


def words_to_ids(words):
    unknown = [w for w in words if w not in STOI or w in ("<pad>", "<s>")]
    if unknown:
        raise ValueError("Unknown word(s): " + ", ".join(unknown))
    return [START] + [STOI[w] for w in words]


def word_probs(logits, temperature=1.0):
    z = logits.copy()
    z[[PAD, START]] = -1e9                      # these are never real answers
    return softmax(z / max(temperature, 1e-3))


class Lab:
    def __init__(self):
        self.lock = threading.RLock()
        self.running = self.stop_flag = False
        self.reset()

    def reset(self):
        with self.lock:
            self.model = TinyTransformer(len(WORDS), seed=int(time.time()) % 1000)
            self.step_no, self.total, self.progress = 0, 0, 0.0
            self.loss, self.test_pts, self.snaps = [], [], []
            self.message = ""

    def evaluate(self):
        X, Y, M = make_batch(TEST)
        loss, _, probs = self.model.loss_and_grads(X, Y, M)
        acc = float(((probs.argmax(-1) == Y) * M).sum() / M.sum())
        return loss, acc

    def snapshot(self):
        tl, ta = self.evaluate()
        self.test_pts.append(dict(step=self.step_no, loss=tl, acc=ta))
        probe = {}
        for pr in PROMPTS:
            p = word_probs(self.model.next_logits(words_to_ids(pr.split())))
            top = np.argsort(-p)[:6]
            probe[pr] = [[WORDS[i], round(float(p[i]), 4)] for i in top]
        text = " ".join(self.sample(["the"], 0.8, 9, seed=7))
        self.snaps.append(dict(step=self.step_no, loss=tl, acc=ta, probe=probe, text=text, emb=self.embedding_2d()))

    def embedding_2d(self):
        """Squash the word vectors to 2D (PCA) and keep the picture stable between snapshots."""
        E = self.model.p["tok"][2:]
        E = E - E.mean(0)
        P = E @ np.linalg.svd(E, full_matrices=False)[2][:2].T
        if self.snaps:
            prev = np.array(self.snaps[-1]["emb"])
            u, _, vt = np.linalg.svd(prev.T @ P)
            P = P @ (vt.T @ u.T)                # rotate/flip to line up with the previous picture
        return np.round(P, 3).tolist()

    def sample(self, words, temperature, max_new, seed=None):
        rng = np.random.default_rng(seed)
        out = []
        cur = list(words)
        for _ in range(max_new):
            if len(cur) + 1 >= MAX_LEN:
                break
            logits = self.model.next_logits(words_to_ids(cur))
            p = word_probs(logits, temperature)
            i = int(p.argmax()) if temperature <= 0 else int(rng.choice(len(p), p=p))
            cur.append(WORDS[i])
            out.append(WORDS[i])
            if WORDS[i] == ".":
                break
        return cur

    def train(self, steps, lr, batch, delay):
        try:
            self.running, self.stop_flag = True, False
            rng = np.random.default_rng(int(time.time()))
            self.total = self.step_no + steps
            every = max(1, steps // 20)
            if not self.snaps:
                with self.lock:
                    self.snapshot()
            for i in range(steps):
                if self.stop_flag:
                    raise StopIteration
                ids = rng.integers(0, len(TRAIN), batch)
                X, Y, M = make_batch([TRAIN[j] for j in ids])
                with self.lock:
                    loss, g, _ = self.model.loss_and_grads(X, Y, M)
                    self.model.step(g, lr=lr)
                    self.step_no += 1
                    self.loss.append(loss)
                    if (i + 1) % every == 0 or i == steps - 1:
                        self.snapshot()
                self.progress = (i + 1) / steps
                if delay:
                    time.sleep(delay)
            self.message = "done"
        except StopIteration:
            self.message = "stopped"
        finally:
            self.running = False

    def status(self):
        with self.lock:
            return dict(running=self.running, progress=self.progress, step=self.step_no, message=self.message,
                        loss=[round(v, 4) for v in self.loss], test=self.test_pts, snaps=self.snaps)

    def trace(self, words, layers=True):
        ids = words_to_ids(words)
        with self.lock:
            logits, cache = self.model.forward(np.array([ids]))
            r = lambda a, d=3: np.round(a, d).tolist()
            out = dict(words=["<s>"] + list(words), ids=ids, tok=r(self.model.p["tok"][ids]), pos=r(self.model.p["pos"][:len(ids)]),
                       logits=r(logits[0, -1], 3), layers=[])
            for c in cache["layers"]:
                x_norm = np.linalg.norm(c["X"][0], axis=-1)
                out["layers"].append(dict(
                    att=r(c["att"][0], 3), scores=r(np.where(c["scores"][0] < -1e8, 0, c["scores"][0]), 2),
                    active=r((c["A"][0] > 0).mean(-1), 2),
                    norms=dict(x=r(x_norm, 2), attn=r(np.linalg.norm(c["H1"][0] - c["X"][0], axis=-1), 2),
                               ffn=r(np.linalg.norm(c["H2"][0] - c["H1"][0], axis=-1), 2))))
        out["vocab"] = WORDS
        return out

    def generate(self, words, temperature, max_new, seed):
        rng = np.random.default_rng(seed)
        cur, steps = list(words), []
        with self.lock:
            for _ in range(max_new):
                if len(cur) + 1 >= MAX_LEN:
                    break
                p = word_probs(self.model.next_logits(words_to_ids(cur)), temperature)
                i = int(p.argmax()) if temperature <= 0 else int(rng.choice(len(p), p=p))
                top = np.argsort(-p)[:5]
                steps.append(dict(word=WORDS[i], p=round(float(p[i]), 4), top=[[WORDS[j], round(float(p[j]), 4)] for j in top]))
                cur.append(WORDS[i])
                if WORDS[i] == ".":
                    break
        return steps


lab = Lab()


def handle(path, d):
    """JSON API used by the UI."""
    op = path.rsplit("/", 1)[-1]
    try:
        if op == "info":
            return dict(words=WORDS, category=[CATEGORY.get(w, "special") for w in WORDS], sentences=[" ".join(s) for s in SENTENCES],
                        n_params=lab.model.n_params(), d=lab.model.d, heads=lab.model.h, d_ff=lab.model.d_ff, layers=lab.model.n_layers,
                        prompts=PROMPTS, floor_loss=FLOOR_LOSS, ceil_acc=CEIL_ACC, n_train=len(TRAIN), n_test=len(TEST), max_len=MAX_LEN,
                        running=lab.running)
        if op == "train":
            if lab.running:
                return {"error": "already training"}
            if d.get("reset"):
                lab.reset()
            lab.message = ""
            threading.Thread(target=lab.train, daemon=True, args=(int(d["steps"]), float(d["lr"]), int(d["batch"]), float(d["delay"]))).start()
            return {"ok": True}
        if op == "stop":
            lab.stop_flag = True
            return {"ok": True}
        if op == "reset":
            lab.reset()
            return {"ok": True}
        if op == "status":
            return lab.status()
        if op == "predict":
            return lab.trace(d.get("words", []))
        if op == "generate":
            return {"steps": lab.generate(d.get("words", []), float(d.get("temperature", 0.8)), int(d.get("max_new", 8)), d.get("seed"))}
    except ValueError as e:
        return {"error": str(e)}
    return {"error": "unknown route"}
