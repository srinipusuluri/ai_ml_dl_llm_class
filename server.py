"""Web server for the CNN teaching visualiser.  Only needs NumPy.

    .venv/bin/python server.py      ->  http://127.0.0.1:8000
"""
import json, os, threading, time, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import numpy as np
from cnn import CNN

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "letters.npz")
MODEL_FILE = os.path.join(HERE, "data", "model.npz")
ALPHA = [chr(65 + i) for i in range(26)]
DEFAULT_LETTERS = ["A", "B", "C", "D", "E", "F"]
lock = threading.RLock()


def r(a, d=3):
    return np.round(np.asarray(a, dtype=float), d).tolist()


# ----------------------------------------------------------------------------
class Lab:
    """Holds the dataset, the model and the live training state."""

    def __init__(self):
        self.X = self.Y = None
        self.letters = list(DEFAULT_LETTERS)
        self.model = None
        self.user = []                      # (28x28 float image, class index) drawn by students
        self.running = False
        self.stop_flag = False
        self.reset_history()
        self.message = ""

    # -- data --------------------------------------------------------------
    def load(self):
        if self.X is None and os.path.exists(DATA):
            d = np.load(DATA)
            self.X, self.Y = d["x"], d["y"]
        return self.X is not None

    def subset(self, letters):
        idx = [ALPHA.index(l) for l in letters]
        m = np.isin(self.Y, idx)
        x = self.X[m].astype(np.float32) / 255.0
        remap = {c: i for i, c in enumerate(idx)}
        y = np.array([remap[v] for v in self.Y[m]])
        return x, y

    # -- model ---------------------------------------------------------------
    def reset_history(self):
        self.hist = dict(step=[], loss=[], acc=[], epoch_end=[], test_acc=[], test_loss=[], train_acc=[])
        self.epoch = 0
        self.progress = 0.0
        self.confusion = None
        self.filter_snaps = []      # conv1 filters at the end of each epoch
        self.probe_hist = []        # probabilities of a fixed probe image after each epoch
        self.probe = None

    def new_model(self, letters):
        with lock:
            self.letters = list(letters)
            self.model = CNN(len(letters), seed=int(time.time()) % 1000)
            self.reset_history()

    # -- training thread -----------------------------------------------------
    def train(self, letters, epochs, lr, batch, delay):
        try:
            self.running, self.stop_flag = True, False
            x, y = self.subset(letters)
            rng = np.random.default_rng(1)
            perm = rng.permutation(len(x))
            n_test = int(0.15 * len(x))
            te, tr = perm[:n_test], perm[n_test:]
            xtr, ytr = x[tr], y[tr]
            xte, yte = x[te][:, None], y[te]
            # fixed probe image: watch how the model's opinion on ONE image changes
            if self.probe is None:
                self.probe = (xte[0:1], int(yte[0]))
            with lock:
                if not self.filter_snaps:          # "before any training" snapshot
                    self.filter_snaps.append(r(self.model.p["W1"][:, 0]))
                    self._probe_snapshot()
            for ep in range(epochs):
                # include letters students taught the model, repeated so they matter
                if self.user:
                    ux = np.array([u for u, c in self.user if ALPHA[c] in letters] or np.zeros((0, 28, 28)), dtype=np.float32)
                    uy = np.array([letters.index(ALPHA[c]) for u, c in self.user if ALPHA[c] in letters], dtype=int)
                    if len(ux):
                        xe = np.concatenate([xtr] + [ux] * 8); ye = np.concatenate([ytr] + [uy] * 8)
                    else:
                        xe, ye = xtr, ytr
                else:
                    xe, ye = xtr, ytr
                order = rng.permutation(len(xe))
                nb = len(order) // batch
                run_l = run_a = 0.0
                for b in range(nb):
                    if self.stop_flag:
                        raise StopIteration
                    ids = order[b * batch:(b + 1) * batch]
                    xb = self._augment(xe[ids], rng)
                    with lock:
                        loss, g, probs = self.model.loss_and_grads(xb[:, None], ye[ids])
                        self.model.step(g, lr=lr)
                    acc = float((probs.argmax(1) == ye[ids]).mean())
                    run_l, run_a = loss, acc
                    h = self.hist
                    if b % 4 == 0:
                        h["step"].append(len(h["step"]))
                        h["loss"].append(float(loss)); h["acc"].append(acc)
                    self.progress = (ep + (b + 1) / nb) / epochs
                    if delay:
                        time.sleep(delay)
                # end of epoch: evaluate on unseen test letters
                with lock:
                    p = self.model.predict(xte)
                    ptr = self.model.predict(xtr[:600][:, None])
                    tl = float(-np.log(p[np.arange(len(yte)), yte] + 1e-12).mean())
                    ta = float((p.argmax(1) == yte).mean())
                    tra = float((ptr.argmax(1) == ytr[:600]).mean())
                    K = len(letters)
                    cm = np.zeros((K, K), int)
                    for t, q in zip(yte, p.argmax(1)):
                        cm[t, q] += 1
                    self.confusion = cm.tolist()
                    self.epoch += 1
                    self.hist["epoch_end"].append(len(self.hist["step"]))
                    self.hist["test_acc"].append(ta); self.hist["test_loss"].append(tl); self.hist["train_acc"].append(tra)
                    self.filter_snaps.append(r(self.model.p["W1"][:, 0]))
                    self._probe_snapshot()
            self.message = "done"
        except StopIteration:
            self.message = "stopped"
        finally:
            self.running = False
            self.save()

    def _probe_snapshot(self):
        if self.probe is None:
            return
        self.probe_hist.append(r(self.model.predict(self.probe[0])[0], 4))

    @staticmethod
    def _augment(xb, rng):
        """Tiny random shifts: the same letter written a bit left/right/up/down."""
        out = np.zeros_like(xb)
        for i, im in enumerate(xb):
            dy, dx = rng.integers(-2, 3, 2)
            out[i] = np.roll(np.roll(im, dy, 0), dx, 1)
        return out

    def save(self):
        with lock:
            if self.model is None:
                return
            np.savez(MODEL_FILE, letters=np.array(self.letters), **self.model.p)

    def try_load_model(self):
        if os.path.exists(MODEL_FILE):
            try:
                d = np.load(MODEL_FILE)
                letters = [str(s) for s in d["letters"]]
                m = CNN(len(letters))
                for k in m.p:
                    m.p[k] = d[k]
                self.model, self.letters = m, letters
                return True
            except Exception:
                pass
        return False

    # -- queries ----------------------------------------------------------------
    def status(self):
        h = self.hist
        with lock:
            w1 = r(self.model.p["W1"][:, 0]) if self.model else []
        return dict(running=self.running, progress=self.progress, epoch=self.epoch, message=self.message,
                    step=h["step"], loss=h["loss"], acc=h["acc"], epoch_end=h["epoch_end"],
                    test_acc=h["test_acc"], test_loss=h["test_loss"], train_acc=h["train_acc"],
                    filters=w1, filter_snaps=self.filter_snaps, confusion=self.confusion,
                    letters=self.letters,
                    probe=None if self.probe is None else dict(img=r(self.probe[0][0], 2), label=self.probe[1], hist=self.probe_hist))

    def predict(self, pix):
        x = np.array(pix, dtype=np.float32).reshape(1, 1, 28, 28)
        with lock:
            probs, c = self.model.forward(x)
            W1 = self.model.p["W1"][:, 0]
            heat = self._occlusion(x, int(probs.argmax()))
            top = int(probs.argmax())
            # which of the 400 pooled features push hardest towards the predicted letter?
            contrib = (c["flat"][0] * self.model.p["W3"][:, top]).reshape(self.model.f2, 5, 5).sum((1, 2))
        return dict(letters=self.letters, probs=r(probs[0], 4), logits=r(c["logits"][0], 2),
                    input=r(x[0, 0], 2), W1=r(W1), b1=r(self.model.p["b1"]), a1=r(c["a1"][0], 2), p1=r(c["p1"][0], 2),
                    a2=r(c["a2"][0], 2), p2=r(c["p2"][0], 2), heat=r(heat, 3), contrib=r(contrib, 2))

    def _occlusion(self, x, cls, patch=6, stride=2):
        """Hide a square patch; if the probability of `cls` drops, those pixels mattered."""
        base = self.model.predict(x)[0, cls]
        pos = list(range(0, 28 - patch + 1, stride))
        batch = []
        for i in pos:
            for j in pos:
                xo = x.copy(); xo[0, 0, i:i + patch, j:j + patch] = 0
                batch.append(xo[0])
        pr = self.model.predict(np.array(batch))[:, cls]
        return np.maximum(base - pr, 0).reshape(len(pos), len(pos))

    def micro(self, letter, letters, steps=12, lr=0.0008):
        """Mini lesson: a brand-new random model practises on ONE image for a few steps."""
        m = CNN(len(letters), seed=int(time.time()) % 1000)
        x, y = self.subset(letters)
        k = letters.index(letter)
        i = np.where(y == k)[0][np.random.randint((y == k).sum())]
        img = x[i][None, None]
        out = []
        for s in range(steps + 1):
            loss, g, probs = m.loss_and_grads(img, np.array([k]))
            out.append(dict(step=s, loss=float(loss), p_true=float(probs[0, k]), probs=r(probs[0], 4),
                            gnorm=float(np.sqrt(sum((v ** 2).sum() for v in g.values())))))
            m.step(g, lr=lr)
        return dict(img=r(img[0, 0], 2), steps=out, letters=letters, true=k)


lab = Lab()


# ----------------------------------------------------------------------------
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, obj, code=200, ctype="application/json"):
        body = obj if isinstance(obj, bytes) else json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            with open(os.path.join(HERE, "static", "index.html"), "rb") as f:
                return self._send(f.read(), ctype="text/html; charset=utf-8")
        if self.path.startswith("/static/"):
            name = os.path.basename(self.path.split("?")[0])
            kinds = {".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8"}
            ext = os.path.splitext(name)[1]
            fp = os.path.join(HERE, "static", name)
            if ext in kinds and os.path.exists(fp):
                with open(fp, "rb") as f:
                    return self._send(f.read(), ctype=kinds[ext])
            return self._send({"error": "not found"}, 404)
        if self.path == "/api/state":
            return self._send(dict(ready=lab.load(), all=ALPHA, letters=lab.letters, trained=lab.epoch,
                                   has_model=lab.model is not None, user=len(lab.user), running=lab.running))
        if self.path == "/api/status":
            return self._send(lab.status() if lab.model else dict(running=False, letters=lab.letters))
        self._send({"error": "not found"}, 404)

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        d = json.loads(self.rfile.read(n) or b"{}")
        try:
            return self._send(self.route(self.path, d))
        except Exception as e:  # show errors in the UI instead of dying
            import traceback; traceback.print_exc()
            return self._send({"error": str(e)}, 400)

    def route(self, path, d):
        if path.startswith("/api/reg/"):          # Linear / Logistic regression lessons
            import regression
            return regression.handle(path, d)
        if path.startswith("/api/tf/"):           # Transformer lesson
            import transformer
            return transformer.handle(path, d)
        if not lab.load():
            return {"error": "Dataset not ready yet. Run prepare_data.py first."}
        if path == "/api/samples":
            x, y = lab.X, lab.Y
            idx = np.where(y == ALPHA.index(d["letter"]))[0][: d.get("n", 12)]
            return {"images": [r(x[i] / 255.0, 2) for i in idx]}
        if path == "/api/train":
            if lab.running:
                return {"error": "already training"}
            letters = d["letters"]
            if lab.model is None or letters != lab.letters or d.get("reset"):
                lab.new_model(letters)
            lab.message = ""
            threading.Thread(target=lab.train, daemon=True,
                             args=(letters, int(d["epochs"]), float(d["lr"]), int(d["batch"]), float(d["delay"]))).start()
            return {"ok": True}
        if path == "/api/stop":
            lab.stop_flag = True
            return {"ok": True}
        if path == "/api/init":
            lab.new_model(d["letters"]); lab.save()
            return {"ok": True}
        if path == "/api/predict":
            if lab.model is None:
                lab.new_model(lab.letters)
            return lab.predict(d["pixels"])
        if path == "/api/teach":
            lab.user.append((np.array(d["pixels"], dtype=np.float32).reshape(28, 28), ALPHA.index(d["letter"])))
            return {"count": len(lab.user)}
        if path == "/api/clear_taught":
            lab.user = []
            return {"count": 0}
        if path == "/api/micro":
            return lab.micro(d["letter"], d["letters"])
        return {"error": "unknown route"}


def main(port=8000):
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://127.0.0.1:{port}"
    print(f"CNN visualiser running at {url}   (Ctrl+C to stop)")
    threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
