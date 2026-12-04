# AI · ML · DL · LLM Class — *learn by seeing*

An interactive classroom toolkit that teaches **how machines learn**, from a straight line all the way to the
idea behind ChatGPT/Claude — aimed at **high-school students**.

Every model is written **from scratch in plain Python + NumPy** (no TensorFlow, no PyTorch), so nothing is a black box:
students can watch the model train, look inside every layer of a prediction, and then read the exact code, **line by line, in plain English**.

![Transformer lesson](docs/screenshots/transformer.png)

---

## Purpose

Most introductions to AI either stay at the level of buzzwords or jump straight into libraries that hide the mechanics.
This project sits in between. It aims to let a student answer, from first-hand experience:

* *What does it actually mean for a computer to "learn"?*  (a loss goes down; weights get nudged)
* *What are weights, bias, loss, gradient, overfitting, attention?*  (each is something you can move, watch or break)
* *How do the pieces of modern AI connect?*  (a line → one neuron → a CNN → a Transformer / LLM, all trained by the same guess → error → adjust loop)

**Design principles**

| Principle | What it looks like |
|---|---|
| **See it, then read it** | Each lesson has live visualisations *and* a "Learn" tab walking through the real source code line by line |
| **Play with the knobs** | Learning rate, scaling, temperature, threshold, your own drawings and data points — students can make training succeed, crawl or explode |
| **Honest and small** | Tiny models you can understand end-to-end; tests prove the hand-written backprop matches numerical gradients |
| **One consistent story** | Same loop everywhere: *guess → measure error → find who is to blame → adjust* |

---

## What's inside

Pick a topic from the bar at the top of the page; the tabs below it change to match.

| Topic | Level | Students… | Code |
|---|---|---|---|
| **📖 Terminology** | all | search **124** key AI words in plain English, see how they fit together, quiz themselves | `static/gl_terms.js` |
| **📈 Linear Regression** | ML | fit a line by hand, then watch gradient descent roll down the *loss landscape*; predict new values | `regression.py` |
| **🔀 Logistic Regression** | ML | draw decision boundaries, see the sigmoid, change the threshold; discover why XOR is impossible for it | `regression.py` |
| **🧠 CNN** | DL | train a network on **real handwritten letters (EMNIST)**, draw their own, see every layer's feature maps | `cnn.py` |
| **✨ Transformer** | DL / LLM | train a tiny GPT-style model to **predict the next word**, see attention, temperature and generation | `transformer.py` |

> Suggested order: **Linear → Logistic → CNN → Transformer** (Terminology is there whenever a word is unfamiliar).

<table>
<tr>
<td width="50%"><b>Linear regression</b> — gradient descent on a loss landscape<br><img src="docs/screenshots/linear-regression.png"></td>
<td width="50%"><b>Logistic regression</b> — the XOR puzzle it cannot solve<br><img src="docs/screenshots/logistic-regression.png"></td>
</tr>
<tr>
<td><b>CNN</b> — drawing a letter and looking inside the network<br><img src="docs/screenshots/cnn-predict.png"></td>
<td><b>Transformer</b> — training a tiny GPT-style model to predict the next word<br><img src="docs/screenshots/transformer-train.png"></td>
</tr>
</table>

---

## Quick start

**Requirements:** Python 3.9+ (developed on 3.14) and a modern desktop browser (tested with Chrome). The only Python dependency is **NumPy**.

### macOS / Linux

```bash
git clone https://github.com/srinipusuluri/ai_ml_dl_llm_class.git
cd ai_ml_dl_llm_class
./run.sh
```

`run.sh` creates a virtual environment, installs NumPy, checks the data and starts the server.
Your browser opens at **http://127.0.0.1:8000** (open it yourself if it doesn't).

### Windows (PowerShell)

```powershell
git clone https://github.com/srinipusuluri/ai_ml_dl_llm_class.git
cd ai_ml_dl_llm_class
py -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python prepare_data.py
.venv\Scripts\python server.py
```

Stop the server with **Ctrl+C**.

> **No big download needed.** A 5 MB cached subset of the handwriting data is included in `data/letters.npz`.
> If that file is ever missing, `prepare_data.py` re-downloads EMNIST (~560 MB, once) and rebuilds it.

---

## How to use it

### Direct links
The URL remembers where you are: `http://127.0.0.1:8000/#linear`, `#logistic`, `#cnn`, `#transformer`, `#glossary`.

### 📖 Terminology
1. **Glossary** — search ("overfitting", "weights"…), filter by group, or sort by group. Click a **Related** chip to jump to a word, or **▶ Try it** to open the lesson that shows it.
2. **The big picture** — AI ⊃ ML ⊃ DL ⊃ LLM, the life of a model, which problem type is which, and the commonly confused pairs (weight vs bias, epoch vs batch…).
3. **Quiz yourself** — pick the word that matches the meaning; keeps score and streak.

### 📈 Linear Regression
1. **Data** — choose a data set (study time → score, car age → price, outliers…) or click to add your own points.
2. **Fit the line** — drag the *w* and *b* sliders to minimise the error (red squares = squared errors). Then press **Learn!** and watch the red learner walk down the loss landscape to the ★.
   Try: learning rate **1.1** (it explodes) · untick **Scale the inputs** (slow zig-zag) · the **outliers** data set.
3. **Predict** — plug in a new x; a warning appears when you extrapolate outside the data.
4. **Learn** — theory, vocabulary, code line by line, "from a line to deep learning".

### 🔀 Logistic Regression
1. **Data** — 1- or 2-feature data sets (pass/fail, spam filter, apples vs oranges, **XOR**), or draw your own points of each class.
2. **Train** — move the boundary by hand, then train. Tick *linear-regression line* to see why it is the wrong tool; move the **threshold** and watch false alarms vs misses trade off.
3. **Predict** — click the plot to place a test point and see *score → sigmoid → decision*.
4. **Learn** — sigmoid and log-loss widgets, code walkthrough, other classifiers.

### 🧠 CNN (handwritten letters)
1. **Data** — pick 2–10 letters; click a sample to see the 784 numbers the computer sees.
2. **Train** — set epochs / learning rate / batch size, press **Train**. Watch loss and accuracy, the learned filters changing over time, the confusion matrix and a "learn from one image" mini-lesson. *Slow motion* is handy for class.
3. **Predict** — draw a letter; see every layer, the probabilities, and a *"why did it say that?"* heat-map. **Teach it** your handwriting and retrain.
4. **Convolution up close** — a 3×3 filter sliding over an image with the multiply-and-add shown.
5. **Learn** — what a neural network and a CNN are, the code line by line, other kinds of networks.

### ✨ Transformer (next-word prediction)
1. **Data & tokens** — how a sentence becomes (words so far → next word) training examples; the 46-token vocabulary.
2. **Train** — watch the loss fall to the *best possible* line; drag the timeline to see the model go from **babble → grammar → facts**, and the word map organise itself.
3. **Inside a prediction** — type `the cat sleeps on the`: tokens → embeddings + position → **attention** (heat-map, arcs, the actual Query·Key scores) → feed-forward → probabilities. Change **temperature**, click a bar to add that word, or press **Write the rest of the sentence**.
   Compare `the cat sleeps on the` → *sofa* with `the dog sleeps on the` → *mat*: the last word must look back at the animal.
4. **Learn** — Query/Key/Value, residuals, a comparison with real LLMs, the code line by line, kinds of Transformers.

---

## For teachers

**A possible 5-session plan** (≈45 min each)

| # | Topic | Core idea | Hands-on |
|---|---|---|---|
| 1 | Terminology + Linear Regression | a model = numbers tuned to reduce an error | beat the computer at fitting a line; break it with learning rate 1.1 |
| 2 | Logistic Regression | probabilities, thresholds, limits | the XOR puzzle: "why do we need more than one neuron?" |
| 3 | CNN | filters find patterns; layers combine them | everyone draws their letters; try a **Z** the model never saw |
| 4 | Transformer | attention + next-word prediction = chatbots | write sentences, change temperature, compare cat vs dog |
| 5 | Review | vocabulary and the big picture | Terminology quiz; "explain overfitting to a friend" |

**Discussion questions:** Why can't the Transformer's loss reach 0? · What happens if the CNN only sees letters it was trained on? · Why does the model confidently answer for a letter outside its vocabulary? · How is a CNN filter "a tiny linear regression"?

> **Each student should run their own copy.** Training state lives in the server process, so if several people use *one* server at once they will share (and interfere with) the same model. Locally, on each laptop, it just works.

---

## How it works

```
 Browser (vanilla JavaScript, no build step)           Python 3 + NumPy
 ┌───────────────────────────────────────┐   JSON    ┌──────────────────────────────┐
 │ static/index.html   CNN lesson         │ <───────> │ server.py   tiny HTTP server │
 │ static/ml.js        topic bar,         │  /api/*   │ cnn.py          CNN          │
 │                     regression lessons │           │ regression.py   lin + logistic│
 │ static/tf.js        Transformer lesson │           │ transformer.py  Transformer  │
 │ static/gl.js        Terminology        │           │ prepare_data.py EMNIST subset│
 └───────────────────────────────────────┘           └──────────────────────────────┘
```

* **All learning happens in Python.** Training runs in a background thread; the page polls for progress and replays the history as animations.
* The browser only draws pictures. (A few instant things — slider read-outs, the live error under the sliders — are computed in JavaScript for responsiveness.)
* **Backprop is written by hand** and verified: `test_cnn.py` and `test_transformer.py` compare the gradients with numerical differentiation.

### Project layout

| Path | Purpose |
|---|---|
| `cnn.py` | CNN: convolution, ReLU, max-pool, dense, softmax, backprop, Adam |
| `regression.py` | Linear & logistic regression, gradient descent, loss landscape, API for the UI |
| `transformer.py` | Tiny GPT-style Transformer, mini language, training loop, generation, API for the UI |
| `server.py` | HTTP server, CNN training thread, static files |
| `prepare_data.py` | Builds `data/letters.npz` from EMNIST (only if it is missing) |
| `static/` | `index.html` (CNN lesson + page shell), `ml.js/css` (topic bar + regression), `tf.js/css/_content.js` (Transformer), `gl.js/css/gl_terms.js` (Terminology) |
| `test_cnn.py`, `test_transformer.py` | Gradient checks and "does it learn?" tests |
| `data/letters.npz` | 20,800 handwritten letters (800 per letter, A–Z) |
| `docs/screenshots/` | Images used in this README |

---

## Tests

```bash
.venv/bin/python test_cnn.py           # gradient check + overfit check   -> "OK"
.venv/bin/python test_transformer.py   # gradient check, then trains for ~1 s and prints sample predictions
```

---

## Customising

* **Add or edit a glossary word** — one line in `static/gl_terms.js`: `[term, group, meaning, example, related, try-it-link]`.
* **Change the Transformer's language** — edit `BEHAVIOURS` / `ADJECTIVES` in `transformer.py`. The vocabulary, training data and "best possible loss" line update automatically.
* **Change the port** — `main(port=8000)` at the bottom of `server.py`.
* **Model sizes** — `CNN(...)` in `cnn.py` (filters) and `TinyTransformer(...)` in `transformer.py` (`d`, `heads`, `n_layers`).

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `Address already in use` | Another copy is running. Stop it (Ctrl+C) or change the port in `server.py`. |
| Page says *Dataset not found* | Run `python prepare_data.py` (re-downloads EMNIST if `data/letters.npz` is missing). |
| Charts look blank after switching tabs | Resize the window slightly; they redraw automatically on resize. |
| Transformer predictions look random | The model starts untrained after every server restart. Open **Train** and press **Train**. |
| `pip` can't install NumPy on a very new Python | Use Python 3.11–3.13 for the virtual environment. |

---

## Limitations (honest)

* These are **toy-scale** models chosen for understanding, not performance. The Transformer omits layer normalisation (the Learn tab says so) and learns a tiny made-up language; real LLMs differ enormously in scale.
* The CNN handles up to 10 letters at a time to keep pure-NumPy training fast.
* Built and tested on macOS with Chrome. Other desktop browsers should work; phones/tablets haven't been tested.
* One shared model per server process (see *For teachers*).

---

## Data & credits

* Handwriting data: **EMNIST Letters** — Cohen, G., Afshar, S., Tapson, J., & van Schaik, A. (2017). *EMNIST: an extension of MNIST to handwritten letters.* Derived from NIST Special Database 19. `data/letters.npz` is a small re-formatted subset (800 images per letter).
* Everything else is written for this class.

## License

No license has been chosen yet. Add a `LICENSE` file (for example MIT) if you want others to be able to reuse and adapt the material.

---

## 📬 Connect with me

Suggestions, questions or job opportunities? Reach me on LinkedIn: **[Srinivasa Pusuluri](https://www.linkedin.com/in/pusulurisrinivasa/)**
