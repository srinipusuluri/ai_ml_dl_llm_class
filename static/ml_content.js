/* Lesson text for the Linear / Logistic Regression topics (pure data, no logic).
   Every "code" string below is a real line from regression.py. */
window.MLC = (function () {

  /* ---------- shared: the gradient-descent loop (used by both models) ---------- */
  const descent = {
    title: 'gradient_descent — the learning loop (same for both models)',
    open: true,
    intro: 'This is <b>the</b> learning algorithm. It is the same idea that trains the CNN: guess → measure the error → step downhill → repeat. It records every step so the UI can replay it as an animation.',
    rows: [
      ['def gradient_descent(model, X, y, lr=0.1, steps=100, normalize=True):', 'Define the learner. Inputs: the model, the data (X = inputs, y = answers), the <b>learning rate</b> (step size), how many steps to take, and whether to scale the inputs first.'],
      ['mu = X.mean(axis=0) if normalize else np.zeros(X.shape[1])', 'Work out the <b>average</b> of each input column (or use 0 if we are not scaling).'],
      ['sd = np.where(X.std(axis=0) < 1e-9, 1.0, X.std(axis=0)) if normalize else np.ones(X.shape[1])', 'Work out the typical <b>spread</b> (standard deviation) of each input. If every value is identical the spread is 0, so we use 1 to avoid dividing by zero.'],
      ['Z = (X - mu) / sd', '<b>Scale the inputs</b>: subtract the average and divide by the spread, so they are centred on 0 with spread 1. This turns a long thin valley into a round bowl, which is far easier to walk down.'],
      ['m = type(model)(X.shape[1])', 'Make a working copy of the same kind of model (linear or logistic) that will live in the scaled world.'],
      ['m.w = model.w * sd', 'Convert the starting weight(s) into the scaled world.'],
      ['m.b = model.b + (model.w * mu).sum()', 'Convert the starting bias into the scaled world.'],
      ['history, diverged = [], False', 'An empty list to remember every step, and a flag in case things blow up.'],
      ['with np.errstate(all="ignore"):', 'If numbers become astronomically big, do not spam warnings — we handle that ourselves just below.'],
      ['for step in range(steps + 1):', '<b>Repeat</b> for the chosen number of steps.'],
      ['loss = m.loss(Z, y)', 'How wrong is the model right now? (one number: the loss).'],
      ['if not np.isfinite(loss) or loss > 1e6:', 'Did the loss explode (become infinite or gigantic)? That happens when the learning rate is too big.'],
      ['diverged = True', 'Remember that it exploded, so the UI can warn the student.'],
      ['break', 'Stop early — there is no point continuing.'],
      ['history.append(dict(step=step, w=(m.w / sd).tolist(), b=float(m.b - (m.w * mu / sd).sum()), loss=loss, score=m.score(Z, y)))', 'Save a snapshot: step number, the weights and bias <b>converted back to the original units</b> (so the plot makes sense), the loss, and the score (R² or accuracy).'],
      ['dw, db = m.gradients(Z, y)', '<b>Feel the slope.</b> The gradient says, for each number, "if you increase me a little, does the loss go up or down, and how fast?"'],
      ['m.w = m.w - lr * dw', '<b>Step downhill</b>: move the weight <i>against</i> its gradient. A bigger learning rate means a bigger step.'],
      ['m.b = m.b - lr * db', 'Same for the bias.'],
      ['model.w, model.b = np.array(history[-1]["w"]), history[-1]["b"]', 'After the last step, store the final (learned) numbers inside the model.'],
      ['return history, diverged', 'Give back the whole journey so we can animate it.'],
    ],
  };

  /* ====================================================================== */
  /*                              LINEAR                                    */
  /* ====================================================================== */
  const linear = {};

  linear.before = `
  <div class="card">
    <h2>What is Linear Regression?</h2>
    <p class="lead">Linear regression draws the <b>best straight line</b> through a cloud of points, so we can <b>predict a number</b> we haven't measured yet.</p>
    <div class="cols2">
      <div>
        <h3>A story</h3>
        <p>A teacher records how many hours each student studied and their quiz score. The dots drift upwards: more study, higher score. Draw one straight line through the middle of the dots and you can ask: <i>"A student studied 6 hours — what score do we expect?"</i> Go to 6 along the bottom, up to the line, and read the height. That is a <b>prediction</b>.</p>
        <p>Because we predict a <b>number</b> (a score, a price, a temperature) this is called <b>regression</b>. Predicting a <b>category</b> (pass/fail, spam/not spam) is <b>classification</b> — the next topic, Logistic Regression.</p>
      </div>
      <div>
        <h3>The only formula you need</h3>
        <div class="eqn">y = w × x + b</div>
        <ul class="tight">
          <li><b>x</b> — the input (hours studied). Called a <b>feature</b>.</li>
          <li><b>y</b> — the output we predict (the score).</li>
          <li><b>w</b> — the <b>weight</b> (slope): how much y changes when x goes up by 1. A steep line has a big w.</li>
          <li><b>b</b> — the <b>bias</b> (intercept): the height of the line at x = 0.</li>
        </ul>
        <p><b>"Learning" just means finding the best w and b.</b> Only two numbers!</p>
      </div>
    </div>
  </div>

  <div class="card">
    <h2>Words you'll hear</h2>
    <table class="ot"><tr><th>Word</th><th>Plain meaning</th><th>In our example</th></tr>
      <tr><td><b>Feature</b> (x)</td><td>What we know</td><td>Hours studied</td></tr>
      <tr><td><b>Label / target</b> (y)</td><td>What we want to predict</td><td>Quiz score</td></tr>
      <tr><td><b>Weight</b> (w) and <b>bias</b> (b)</td><td>The numbers the model learns</td><td>slope and starting height of the line</td></tr>
      <tr><td><b>Prediction</b></td><td>What the line says for a given x</td><td>"6 hours → 5.7 points"</td></tr>
      <tr><td><b>Residual</b> (error)</td><td>Prediction minus the truth for one point</td><td>Line says 5.7 but the student got 7 → error −1.3</td></tr>
      <tr><td><b>Loss</b> (MSE)</td><td>One number for "how bad is this line?" = the average of the <i>squared</i> errors</td><td>Small = good line</td></tr>
      <tr><td><b>Learning rate</b></td><td>How big each learning step is</td><td>0.1</td></tr>
      <tr><td><b>Step</b> (iteration)</td><td>One round of "measure error → improve"</td><td>100 steps = 100 improvements</td></tr>
    </table>
  </div>

  <div class="card">
    <h2>How does the computer find the best line?</h2>
    <div class="steps">
      <div class="step"><span class="n">1</span><h4>Start anywhere</h4><p>Begin with a random line — even a flat one. It will be a bad fit.</p></div>
      <div class="step"><span class="n">2</span><h4>Measure the error</h4><p>For every dot, how far is the line from it? <b>Square</b> each distance (so + and − don't cancel, and big misses hurt a lot), then average. That is the <b>loss (MSE)</b>.</p></div>
      <div class="step"><span class="n">3</span><h4>Feel the slope</h4><p>Like standing on a foggy hillside: which way is downhill? The <b>gradient</b> tells us how the loss changes if we nudge w or b.</p></div>
      <div class="step"><span class="n">4</span><h4>Step downhill</h4><p>Change w and b a little in the downhill direction. The step size is the <b>learning rate</b>.</p></div>
      <div class="step"><span class="n">5</span><h4>Repeat</h4><p>After many steps the line stops improving — you are at the bottom of the valley. That is the best line.</p></div>
    </div>
    <div class="cols2" style="margin-top:14px">
      <div class="note"><b>The loss landscape.</b> Every possible line (every pair w, b) has a loss. Draw them as a map and you get hills and a valley. Gradient descent is a ball rolling downhill to the lowest point (★). That is the picture in Step 2.</div>
      <div class="note warn"><b>Learning rate matters.</b> Too small → crawling, takes forever. Too big → you overshoot the valley and bounce higher and higher until the loss <i>explodes</i> (try 1.1 in Step 2). <b>Scaling the inputs</b> makes the landscape round, so learning is fast and safe.</div>
    </div>
    <div class="note"><b>Why not just use a formula?</b> For a straight line there is one (called <i>least squares</i> — the green dashed line in Step 2). But huge models such as neural networks have no formula, so they <i>always</i> learn by gradient descent. What you watch here is exactly how a CNN or ChatGPT learns, just with 2 numbers instead of millions.</div>
  </div>

  <div class="card">
    <h2>When does a straight line fail?</h2>
    <div class="steps">
      <div class="step"><h4>⚠️ Outliers</h4><p>A few weird points can tilt the whole line, because squaring makes big errors count hugely. Try the "With outliers" data set.</p></div>
      <div class="step"><h4>🌀 Curved data</h4><p>If the pattern bends (like a ball's flight), a straight line misses it. Use polynomial regression or a neural network.</p></div>
      <div class="step"><h4>🔭 Going outside the data</h4><p>The line is only trustworthy where we have examples. It will happily predict a score of 250 for 300 hours of study.</p></div>
      <div class="step"><h4>🍦 Correlation ≠ cause</h4><p>Ice-cream sales and sunburn both rise in summer. The line fits, but ice cream doesn't cause sunburn.</p></div>
    </div>
  </div>`;

  linear.walk = [
    {
      title: 'class LinearRegression — the model', open: true,
      intro: 'A "class" is a blueprint: it stores the model\'s numbers (w and b) and knows how to predict, measure its error and compute gradients.',
      rows: [
        ['class LinearRegression:', 'Define the blueprint for a line-model.'],
        ['def __init__(self, n_features=1):', 'Build a new model. <i>n_features</i> is how many inputs there are (1 for "hours studied").'],
        ['self.w = np.zeros(n_features)', 'The weight(s) start at 0 — the line is flat.'],
        ['self.b = 0.0', 'The bias also starts at 0.'],
        ['def predict(self, X):', 'Use the model to predict.'],
        ['return X @ self.w + self.b', '<b>The line itself:</b> multiply every input by w and add b. (<code>@</code> means "multiply and add up".) This is <code>y = w × x + b</code>.'],
        ['def loss(self, X, y):', 'Measure how bad the line is.'],
        ['error = self.predict(X) - y', 'For every point: prediction minus the true answer. Positive = line too high, negative = too low.'],
        ['return float(np.mean(error ** 2))', 'Square each error, then take the average. This is the <b>MSE</b> (mean squared error).'],
        ['def gradients(self, X, y):', 'Work out which way is downhill.'],
        ['dw = 2 * X.T @ error / len(y)', 'The slope of the loss in the w direction: <i>"if I increase w a tiny bit, how much does the MSE change?"</i> Calculus gives 2 × average of (input × error).'],
        ['db = 2 * error.mean()', 'Same for b: 2 × the average error.'],
        ['return dw, db', 'Hand back both slopes.'],
        ['def score(self, X, y):', 'A friendly "how good?" number called R².'],
        ['wrong = ((y - self.predict(X)) ** 2).sum()', 'Total squared error of <i>our</i> line.'],
        ['spread = ((y - y.mean()) ** 2).sum()', 'Total squared error of the laziest possible guess: "always predict the average".'],
        ['return float(1 - wrong / spread) if spread > 0 else 0.0', '<b>R²</b>: 1 means a perfect fit, 0 means no better than guessing the average. (If every y is the same, return 0.)'],
      ],
    },
    descent,
    {
      title: 'least_squares — the exact answer by maths',
      intro: 'For a straight line we can skip the stepping and solve for the best w and b directly. We use it as the "answer key" (green dashed line).',
      rows: [
        ['def least_squares(X, y):', 'Define the direct solver.'],
        ['A = np.hstack([X, np.ones((len(X), 1))])', 'Glue a column of 1s next to X, so the bias b can be treated like one more weight.'],
        ['sol = np.linalg.lstsq(A, y, rcond=None)[0]', 'Ask NumPy to solve the "least squares" problem exactly.'],
        ['return sol[:-1], float(sol[-1])', 'All numbers except the last are the weights; the last one is the bias.'],
      ],
    },
  ];

  linear.after = `
  <div class="card">
    <h2>From a line to deep learning</h2>
    <p class="lead">Linear regression is the seed that deep learning grows from.</p>
    <div class="flow"><span>inputs × weights + bias</span><i>= linear regression</i></div>
    <div class="flow"><span>(inputs × weights + bias)</span><i>→ add an</i><span>activation (ReLU / sigmoid)</span><i>= one <b>neuron</b></i></div>
    <div class="flow"><span>many neurons side by side</span><i>→ a</i><span>layer</span><i>→ many layers =</i><span>neural network</span></div>
    <div class="cols2">
      <div class="note"><b>Look back at the CNN tab:</b> every 3×3 filter computes <code>w · pixels + b</code> at each position — a tiny linear regression sliding across the image!</div>
      <div class="note"><b>Same learning loop:</b> the CNN also measures a loss, finds gradients and steps downhill — it just has thousands of weights instead of two.</div>
    </div>
  </div>

  <div class="card">
    <h2>Other kinds of regression</h2>
    <div style="overflow:auto"><table class="ot"><tr><th>Type</th><th>Key idea</th><th>Use it when…</th></tr>
      <tr><td><b>Simple linear</b> <span class="tag">this lesson</span></td><td>One input, one straight line.</td><td>One clear trend, e.g. study time → score.</td></tr>
      <tr><td><b>Multiple linear</b></td><td>Many inputs: <code>y = w₁x₁ + w₂x₂ + … + b</code>.</td><td>House price from size, rooms, age.</td></tr>
      <tr><td><b>Polynomial</b></td><td>Add x², x³ so the "line" can bend.</td><td>Curved patterns, e.g. a ball's path.</td></tr>
      <tr><td><b>Ridge / Lasso</b></td><td>Linear regression plus a penalty on big weights, to stop it over-fitting. Lasso can switch useless weights off.</td><td>Many inputs, little data.</td></tr>
      <tr><td><b>Decision-tree / Random-forest regression</b></td><td>A chain of yes/no questions; the answer is an average of the matching examples.</td><td>Messy, non-linear data without much tuning.</td></tr>
      <tr><td><b>k-Nearest-Neighbours regression</b></td><td>Predict the average of the k most similar examples.</td><td>Small data sets, quick baseline.</td></tr>
      <tr><td><b>Neural-network regression</b></td><td>Layers of neurons; can learn almost any shape.</td><td>Very complex relationships, lots of data.</td></tr>
    </table></div>
  </div>`;

  /* ====================================================================== */
  /*                              LOGISTIC                                  */
  /* ====================================================================== */
  const logistic = {};

  logistic.before = `
  <div class="card">
    <h2>What is Logistic Regression?</h2>
    <p class="lead">Logistic regression predicts the <b>probability</b> that something belongs to a class (yes/no), then turns that into a decision. Despite "regression" in its name, it is used for <b>classification</b>.</p>
    <div class="cols2">
      <div>
        <h3>A story</h3>
        <p>An email contains 8 links and 20 CAPITAL words. Is it spam? The model computes <b>"93% likely spam"</b>. Since 93% is above our cut-off of 50%, the label is <b>SPAM</b>. A different email gets 12% → <b>not spam</b>.</p>
        <p>The same idea answers: <i>Will this student pass? Is this tumour dangerous? Is this a cat?</i> Any question with a "yes / no" answer.</p>
      </div>
      <div>
        <h3>The 3-step recipe</h3>
        <div class="flow" style="flex-direction:column;align-items:stretch">
          <span><b>1. Score</b> &nbsp; z = w × x + b &nbsp; <small>(exactly like linear regression)</small></span>
          <span><b>2. Squash</b> &nbsp; p = sigmoid(z) &nbsp; <small>(turns any number into 0…1)</small></span>
          <span><b>3. Decide</b> &nbsp; class = 1 if p ≥ 0.5 else 0 &nbsp; <small>(the threshold)</small></span>
        </div>
        <p style="font-size:13.5px"><b>Decision boundary:</b> the place where p = 0.5 (that is z = 0). With one feature it is a line on the number-line; with two features it is a straight line on the map.</p>
      </div>
    </div>
    <div class="note"><b>Why not just use linear regression on 0/1 answers?</b> A straight line drops below 0 and rises above 1 (probabilities can't), and one far-away point drags it. The S-shaped sigmoid fixes both. In Step 2 (1-feature data) tick <i>"Show linear regression line"</i> to see it fail.</div>
  </div>

  <div class="card">
    <h2>Meet the sigmoid</h2>
    <p class="lead">Drag the slider: no matter how big or small the score z gets, the output stays between 0 and 1.</p>
    <div class="row" style="align-items:center">
      <div style="flex:1 1 420px"><canvas id="lg-sig" class="mlplot" style="height:230px"></canvas></div>
      <div style="flex:1 1 280px">
        <label class="ctl">Score z <b id="lg-sigv">0.0</b><input id="lg-sigz" type="range" min="-8" max="8" step="0.1" value="0"></label>
        <div class="eqn" style="font-size:20px" id="lg-sigout">sigmoid(0.0) = 0.50</div>
        <ul class="tight"><li>z large and positive → close to <b>1</b> ("surely yes")</li><li>z = 0 → exactly <b>0.5</b> ("can't tell")</li><li>z large and negative → close to <b>0</b> ("surely no")</li></ul>
      </div>
    </div>
  </div>

  <div class="card">
    <h2>Words you'll hear</h2>
    <table class="ot"><tr><th>Word</th><th>Plain meaning</th></tr>
      <tr><td><b>Class / label</b></td><td>The category: 0 or 1 (Fail/Pass, Not spam/Spam).</td></tr>
      <tr><td><b>Probability</b> p</td><td>The model's confidence that the class is 1, from 0 (0%) to 1 (100%).</td></tr>
      <tr><td><b>Threshold</b></td><td>The cut-off turning a probability into a decision (usually 0.5).</td></tr>
      <tr><td><b>Decision boundary</b></td><td>Where the model switches its answer from 0 to 1.</td></tr>
      <tr><td><b>Log-loss</b></td><td>The error measure for probabilities: confident-and-wrong is punished heavily.</td></tr>
      <tr><td><b>Accuracy</b></td><td>What fraction of the answers are right.</td></tr>
      <tr><td><b>False alarm</b> (false positive)</td><td>Said "spam" but it was a real email.</td></tr>
      <tr><td><b>Miss</b> (false negative)</td><td>Said "fine" but it really was spam.</td></tr>
    </table>
    <div class="note"><b>The threshold is a trade-off.</b> Lower it to 0.2 and you catch almost all spam (few misses) but also flag more real emails (more false alarms). For a disease test you might accept more false alarms to avoid any miss. Try it with the threshold slider in Step 2.</div>
  </div>

  <div class="card">
    <h2>How is a probability graded? (log-loss)</h2>
    <p class="lead">If the true answer is <b>YES</b> (class 1), the loss is <code>−log(p)</code>. Drag the model's confidence and see the penalty:</p>
    <div class="row" style="align-items:center">
      <div style="flex:1 1 320px"><label class="ctl">The model says "YES" with probability <b id="lg-llv">90%</b><input id="lg-llp" type="range" min="1" max="99" value="90"></label>
        <div class="bar" style="height:16px"><i id="lg-llbar" style="background:#dc2626;width:10%"></i></div>
        <div id="lg-llout" style="margin-top:6px"></div></div>
      <div style="flex:1 1 320px"><table class="ot"><tr><th>Model said (truth = YES)</th><th>Loss</th></tr>
        <tr><td>99% — confident &amp; right</td><td>0.01</td></tr><tr><td>90%</td><td>0.11</td></tr><tr><td>50% — unsure</td><td>0.69</td></tr><tr><td>10% — confident &amp; wrong</td><td>2.30</td></tr><tr><td>1% — very confident &amp; wrong</td><td>4.61</td></tr></table></div>
    </div>
    <div class="note">Being <b>confidently wrong</b> is punished far more than being unsure. So the model learns to be honest about uncertainty.</div>
  </div>

  <div class="card">
    <h2>How does it learn?</h2>
    <p class="lead">Exactly like linear regression: start with random w and b → measure the loss → find the gradient → step downhill → repeat.</p>
    <div class="cols2">
      <div class="note"><b>The gradient is wonderfully simple:</b> for each weight it is the average of <code>(p − y) × x</code> — "how wrong the probability was" times "the input". Over-confident wrong answers push hardest.</div>
      <div class="note"><b>Connection to our CNN!</b> In <code>cnn.py</code> the line <code>dlogits[np.arange(N), y] -= 1</code> is this same (p − y). The CNN's last layer + softmax is logistic regression with many classes (<i>softmax regression</i>).</div>
    </div>
  </div>

  <div class="card">
    <h2>What logistic regression cannot do</h2>
    <div class="steps">
      <div class="step"><h4>✂️ Only straight boundaries</h4><p>Try the <b>XOR puzzle</b> data set: opposite corners share a class. No single straight line can separate them — accuracy stays near 50%. The fix: a <b>hidden layer</b> — i.e. a neural network!</p></div>
      <div class="step"><h4>🌫️ Overlap is normal</h4><p>If the classes overlap, no model can be 100% right. Check the "Overlapping" data sets.</p></div>
      <div class="step"><h4>♾️ Too sure of itself</h4><p>On the "Clean split" data set the loss can always be lowered by making w bigger — w keeps growing. Real projects add a penalty (regularisation) to stop this.</p></div>
    </div>
  </div>`;

  logistic.walk = [
    {
      title: 'Imports and the sigmoid', open: true,
      intro: 'The sigmoid is the "squashing" function that turns any score into a probability.',
      rows: [
        ['import numpy as np', 'Load NumPy — fast maths on whole lists of numbers.'],
        ['def sigmoid(z):', 'Define the squashing function.'],
        ['return 1 / (1 + np.exp(-np.clip(z, -60, 60)))', 'The formula <code>1 / (1 + e<sup>−z</sup>)</code>. Big positive z → 1, big negative z → 0, z = 0 → 0.5. <code>np.clip</code> stops <code>exp</code> from overflowing on huge numbers.'],
      ],
    },
    {
      title: 'class LogisticRegression — the model', open: true,
      intro: 'Almost identical to the linear model — the differences are the sigmoid and a different loss.',
      rows: [
        ['class LogisticRegression:', 'Define the blueprint.'],
        ['def __init__(self, n_features=1):', 'Build a new model with one weight per input feature.'],
        ['self.w = np.zeros(n_features)', 'Weights start at 0.'],
        ['self.b = 0.0', 'Bias starts at 0. (With all zeros the model says 50% for everything.)'],
        ['def predict_proba(self, X):', '"Predict probability."'],
        ['return sigmoid(X @ self.w + self.b)', '<b>Step 1:</b> the score <code>X @ w + b</code> (a line, just like linear regression). <b>Step 2:</b> squash it with the sigmoid → a probability.'],
        ['def predict(self, X, threshold=0.5):', 'Turn probabilities into final yes/no answers.'],
        ['return (self.predict_proba(X) >= threshold).astype(int)', '<b>Step 3:</b> 1 if the probability reaches the threshold, otherwise 0.'],
        ['def loss(self, X, y):', 'Measure how bad the probabilities are.'],
        ['p = np.clip(self.predict_proba(X), 1e-12, 1 - 1e-12)', 'Get the probabilities, but never exactly 0 or 1 (because log(0) is infinite).'],
        ['return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))', '<b>Log-loss.</b> If the truth is 1 the penalty is <code>−log(p)</code>; if the truth is 0 it is <code>−log(1 − p)</code>. Average over all points.'],
        ['def gradients(self, X, y):', 'Which way is downhill?'],
        ['error = self.predict_proba(X) - y', 'Probability minus truth, e.g. 0.8 − 1 = −0.2 ("you were 20% short").'],
        ['dw = X.T @ error / len(y)', 'For each weight: the average of (input × error).'],
        ['db = error.mean()', 'For the bias: the average error.'],
        ['return dw, db', 'Hand back both slopes.'],
        ['def score(self, X, y):', 'A friendly "how good?" number.'],
        ['return float((self.predict(X) == y).mean())', '<b>Accuracy</b>: the fraction of answers where prediction equals truth.'],
      ],
    },
    descent,
  ];

  logistic.after = `
  <div class="card">
    <h2>From logistic regression to deep learning</h2>
    <div class="flow"><span>inputs × weights + bias</span><i>→</i><span>sigmoid</span><i>= logistic regression = <b>one neuron</b> that answers yes/no</i></div>
    <div class="flow"><span>many such neurons</span><i>→ layers →</i><span>neural network</span><i>(hidden layers fix XOR)</i></div>
    <div class="flow"><span>many classes? replace sigmoid by</span><i></i><span>softmax</span><i>= the last layer of our CNN</i></div>
  </div>

  <div class="card">
    <h2>Other ways to classify</h2>
    <div style="overflow:auto"><table class="ot"><tr><th>Method</th><th>Key idea</th><th>Strength</th></tr>
      <tr><td><b>Logistic regression</b> <span class="tag">this lesson</span></td><td>Straight boundary + probabilities.</td><td>Simple, fast, easy to explain.</td></tr>
      <tr><td><b>k-Nearest Neighbours</b></td><td>Look at the k closest examples and let them vote.</td><td>No training; any boundary shape.</td></tr>
      <tr><td><b>Decision tree</b></td><td>A flowchart of yes/no questions.</td><td>Very readable.</td></tr>
      <tr><td><b>Random forest</b></td><td>Hundreds of trees voting together.</td><td>Strong all-rounder on tables of data.</td></tr>
      <tr><td><b>Support Vector Machine (SVM)</b></td><td>Pick the boundary with the widest safety margin.</td><td>Great with small, clean data.</td></tr>
      <tr><td><b>Naive Bayes</b></td><td>Multiply simple probabilities; classic for spam/text.</td><td>Super fast.</td></tr>
      <tr><td><b>Softmax regression</b></td><td>Logistic regression for many classes at once.</td><td>The last layer of most deep networks.</td></tr>
      <tr><td><b>Neural network / CNN</b></td><td>Many layers of logistic-like neurons.</td><td>Images, sound, language — curved boundaries.</td></tr>
    </table></div>
  </div>

  <div class="card">
    <h2>Linear vs Logistic at a glance</h2>
    <table class="ot"><tr><th></th><th>Linear regression</th><th>Logistic regression</th></tr>
      <tr><td><b>Predicts</b></td><td>a number (score, price)</td><td>a probability → a class (yes/no)</td></tr>
      <tr><td><b>Formula</b></td><td>y = w·x + b</td><td>p = sigmoid(w·x + b)</td></tr>
      <tr><td><b>Loss</b></td><td>Mean squared error</td><td>Log-loss</td></tr>
      <tr><td><b>Learns with</b></td><td>Gradient descent</td><td>Gradient descent</td></tr>
      <tr><td><b>Picture</b></td><td>A line through dots</td><td>An S-curve / a boundary between groups</td></tr>
      <tr><td><b>Judged by</b></td><td>MSE, R²</td><td>Accuracy, false alarms, misses</td></tr>
    </table>
  </div>`;

  return { linear, logistic };
})();
