/* Lesson text for the Transformer topic (pure data, no logic).
   Every "code" string in `walk` is a real line from transformer.py. */
window.TFC = (function () {

  const before = `
  <div class="card">
    <h2>What is a Transformer?</h2>
    <p class="lead">A Transformer is a neural network that reads a sequence of words and uses <b>attention</b> to decide which earlier words matter most for predicting what comes next. It is the design behind ChatGPT, Claude, Gemini and most modern AI.</p>
    <div class="cols2">
      <div>
        <h3>Everything is "guess the next word"</h3>
        <p>Show the model <i>"the dog eats ___"</i> and it outputs a <b>probability for every word</b> it knows: <b>meat 98%</b>, fish 1%, … It picks (or samples) a word, adds it to the text, and repeats. A whole answer is just <b>thousands of next-word guesses in a row</b>.</p>
        <p>Training needs no human labelling: any text provides its own answers. "the dog eats" → the answer is simply the word that really came next.</p>
      </div>
      <div>
        <h3>Why was it a breakthrough?</h3>
        <ul class="tight">
          <li><b>Attention</b> lets every word look directly at any earlier word, near or far. (Older RNNs read one word at a time and forgot.)</li>
          <li>All positions are computed <b>at the same time</b>, so it trains fast on GPUs.</li>
          <li>It <b>scales</b>: more data + more numbers = smarter, with no new ideas needed.</li>
        </ul>
      </div>
    </div>
  </div>

  <div class="card">
    <h2>The pipeline, step by step</h2>
    <div class="steps">
      <div class="step"><span class="n">1</span><h4>Tokens</h4><p>Text is cut into pieces (here: whole words) and each gets an ID number. The model only ever sees numbers.</p></div>
      <div class="step"><span class="n">2</span><h4>Embeddings</h4><p>Each ID looks up a list of 32 numbers — the word's "meaning vector", learned during training. Similar words end up with similar vectors.</p></div>
      <div class="step"><span class="n">3</span><h4>Position</h4><p>Attention alone doesn't know word order, so we <b>add</b> a second learned vector for "I am word #3".</p></div>
      <div class="step"><span class="n">4</span><h4>Self-attention</h4><p>Each word asks a question, every earlier word offers an answer, and the best matches are blended in. Here the magic happens.</p></div>
      <div class="step"><span class="n">5</span><h4>Feed-forward</h4><p>A small neural network (like the ones from the earlier lessons) processes each word's vector on its own: "now that I've gathered context, what do I conclude?"</p></div>
      <div class="step"><span class="n">6</span><h4>Residual add</h4><p>Each step <b>adds</b> its result to the vector instead of replacing it (<code>x + change</code>). Nothing learned so far is lost, and training stays stable.</p></div>
      <div class="step"><span class="n">7</span><h4>Output</h4><p>The last word's vector is turned into one score per vocabulary word; <b>softmax</b> converts scores to probabilities.</p></div>
    </div>
  </div>

  <div class="card">
    <h2>Self-attention in plain words: Query, Key, Value</h2>
    <div class="cols2">
      <div>
        <p>Think of a <b>library</b>. You walk in with a <b>question</b> (Query). Every book has a <b>label</b> on its spine (Key) and <b>contents</b> (Value). You compare your question with every label — the better the match, the more attention you pay to that book — then you blend the contents of the books in those proportions.</p>
        <ul class="tight">
          <li><b>Query (Q)</b> — what this word is looking for. E.g. "sleeps on the ___" looks for <i>who</i> is sleeping.</li>
          <li><b>Key (K)</b> — what each earlier word offers. E.g. "cat" advertises "I am the subject".</li>
          <li><b>Value (V)</b> — the information each word hands over if it is chosen.</li>
        </ul>
      </div>
      <div>
        <div class="eqn" style="font-size:18px">Attention = softmax( Q·Kᵀ / √d ) × V</div>
        <ol class="tight">
          <li><b>Score:</b> multiply the Query with every Key (a dot product — big when they match).</li>
          <li><b>Scale:</b> divide by √d to keep numbers tame.</li>
          <li><b>Softmax:</b> turn the scores into percentages that add to 100%.</li>
          <li><b>Blend:</b> mix the Values using those percentages.</li>
        </ol>
        <div class="note"><b>Causal mask:</b> when predicting the next word a word may only look <i>backwards</i> — otherwise it could cheat by peeking at the answer. (The grey triangle in the attention picture.)</div>
      </div>
    </div>
    <div class="cols2" style="margin-top:12px">
      <div class="note"><b>Multi-head attention.</b> We run several attentions in parallel (our model has 2 "heads"). Each can learn to look for something different — one might track <i>who</i> the subject is, another the <i>previous word</i>. Their results are combined.</div>
      <div class="note"><b>Try it in the Predict tab:</b> type <code>the cat sleeps on the</code> and <code>the dog sleeps on the</code>. The last "the" must look back at the animal to know whether the answer is <i>sofa</i> or <i>mat</i>. Watch where the attention goes!</div>
    </div>
  </div>

  <div class="card">
    <h2>How does it learn? (the same loop as before)</h2>
    <div class="steps">
      <div class="step"><span class="n">1</span><h4>Guess</h4><p>For <b>every position</b> of a sentence, predict the next word.</p></div>
      <div class="step"><span class="n">2</span><h4>Measure the error</h4><p>Cross-entropy loss: −log(probability given to the <i>true</i> next word). The same loss as logistic regression and the CNN.</p></div>
      <div class="step"><span class="n">3</span><h4>Blame</h4><p>Backpropagation sends the error backwards through every layer, giving each weight a gradient.</p></div>
      <div class="step"><span class="n">4</span><h4>Adjust</h4><p>Adam nudges every weight downhill. Repeat hundreds or millions of times.</p></div>
    </div>
    <div class="note"><b>Why can't the loss reach 0?</b> After "the cat" the next word could be <i>eats, drinks, chases, sleeps</i> or <i>sits</i> — genuinely uncertain. The best any model can do is to say "20% each". The dashed line in the training chart is that unavoidable minimum. A model that reaches it has learned everything learnable.</div>
    <div class="note"><b>Temperature</b> controls creativity when picking a word. Low temperature → always the top choice (safe, repetitive). High temperature → flatter probabilities, more surprising (and sometimes silly) words.</div>
  </div>

  <div class="card">
    <h2>Our mini-model vs a real chatbot</h2>
    <table class="ot"><tr><th></th><th>This app</th><th>A large language model</th></tr>
      <tr><td><b>Numbers it learns</b> (parameters)</td><td>about 11,700</td><td>billions to trillions</td></tr>
      <tr><td><b>Vocabulary</b></td><td>46 whole words</td><td>50,000–200,000 word <i>pieces</i> ("un-believ-able")</td></tr>
      <tr><td><b>Layers of attention + feed-forward</b></td><td>1</td><td>30 to 100+</td></tr>
      <tr><td><b>Attention heads</b></td><td>2</td><td>dozens per layer</td></tr>
      <tr><td><b>Context length</b></td><td>12 tokens</td><td>100,000+ tokens</td></tr>
      <tr><td><b>Layer normalisation</b></td><td>left out (to keep the code short)</td><td>used everywhere</td></tr>
      <tr><td><b>Training data</b></td><td>125 made-up sentences</td><td>trillions of words from books, websites, code</td></tr>
      <tr><td><b>Training time</b></td><td>about 1 second</td><td>weeks–months on thousands of GPUs</td></tr>
    </table>
    <div class="note">The <b>ideas are identical</b>: tokens → embeddings → attention → feed-forward → next-word probabilities, learned by gradient descent. After this pre-training, real assistants are further trained to follow instructions and be helpful and safe.</div>
  </div>`;

  const walk = [
    {
      title: 'Preparing the text — words become numbers', open: true,
      intro: 'A neural network can only handle numbers, so every word gets an ID, and each sentence becomes (input, target) pairs that are the same text shifted by one word.',
      rows: [
        ['STOI = {w: i for i, w in enumerate(WORDS)}', 'Build a dictionary that maps each word to its ID number (<code>STOI</code> = "string to integer"). <code>WORDS</code> is the list of all 46 tokens.'],
        ['SEQS = [[START] + [STOI[w] for w in s] for s in SENTENCES]', 'Turn every sentence into a list of IDs, with a special <b>start</b> token at the front so the very first word also has something to be predicted from.'],
        ['X[i, :len(s) - 1], Y[i, :len(s) - 1], M[i, :len(s) - 1] = s[:-1], s[1:], 1', '<b>The training trick.</b> Input <code>X</code> = every token except the last; target <code>Y</code> = every token except the first (the same text shifted by one). So at each position, the answer is simply "the word that comes next". <code>M</code> is a mask: 1 for real words, 0 for padding.'],
        ['def softmax(x):', 'Turns scores into probabilities (also used in the CNN lesson).'],
        ['x = x - x.max(axis=-1, keepdims=True)', 'Subtract the biggest score for numerical safety (the result is mathematically unchanged).'],
        ['e = np.exp(x)', 'Make every score positive; bigger scores become much bigger.'],
        ['return e / e.sum(axis=-1, keepdims=True)', 'Divide by the total so all the probabilities add up to 1 (100%).'],
      ],
    },
    {
      title: '__init__ — the numbers the model will learn', open: true,
      intro: 'Everything the Transformer "knows" lives in these arrays of weights. They start random and are tuned by training.',
      rows: [
        ['class TinyTransformer:', 'The blueprint for our model.'],
        ['def __init__(self, vocab_size, d=32, heads=2, d_ff=64, n_layers=1, seed=0):', 'Settings: <b>d</b> = how many numbers describe each word (32); <b>heads</b> = parallel attentions (2); <b>d_ff</b> = size of the feed-forward hidden layer (64); <b>n_layers</b> = how many attention+feed-forward blocks to stack.'],
        ['rng = np.random.default_rng(seed)', 'A random-number generator (the seed makes it repeatable).'],
        ['init = lambda *shape: rng.normal(0, 1 / np.sqrt(shape[0]), shape)', 'A helper that makes a table of small random numbers. Bigger tables get smaller numbers, so signals neither explode nor vanish.'],
        ['self.p = {"tok": rng.normal(0, 0.1, (vocab_size, d)), "pos": rng.normal(0, 0.1, (MAX_LEN, d)), "Wout": init(d, vocab_size), "bout": np.zeros(vocab_size)}', 'Start the dictionary of learnable numbers: <b>tok</b> = one 32-number vector per word (the embeddings), <b>pos</b> = one vector per position, <b>Wout/bout</b> = the final layer that turns a vector into one score per word.'],
        ['for name in ["Wq", "Wk", "Wv", "Wo"]:', 'For each block, four square 32×32 tables: <b>Q</b>uery, <b>K</b>ey, <b>V</b>alue, and <b>O</b>utput (which recombines the heads).'],
        ['self.p[f"{l}.{name}"] = init(d, d)', 'Create each one with small random values. The name includes the layer number (<code>0.Wq</code> = layer 0, query weights).'],
        ['self.p[f"{l}.W1"], self.p[f"{l}.b1"] = init(d, d_ff), np.zeros(d_ff)', 'Feed-forward network, first half: expand 32 numbers to 64.'],
        ['self.p[f"{l}.W2"], self.p[f"{l}.b2"] = init(d_ff, d), np.zeros(d)', 'Second half: shrink 64 numbers back to 32.'],
      ],
    },
    {
      title: 'block_forward — attention, then feed-forward', open: true,
      intro: 'One Transformer block. This is the heart of the model — and it is only a dozen lines.',
      rows: [
        ['def block_forward(self, l, X):', 'Run layer <i>l</i> on X: for every sentence in the batch, one vector per word.'],
        ['p, (B, T, d), H = self.p, X.shape, self.h', 'Shorthand: the weights <code>p</code>, the shape (<b>B</b> sentences, <b>T</b> words, <b>d</b> numbers per word), and <b>H</b> = number of heads.'],
        ['dk = d // H', 'Each head works with a slice of the vector: 32 / 2 = 16 numbers.'],
        ['q = (X @ p[f"{l}.Wq"]).reshape(B, T, H, dk).transpose(0, 2, 1, 3)', '<b>Queries.</b> Multiply every word vector by the Query table, then split the result into heads.'],
        ['k = (X @ p[f"{l}.Wk"]).reshape(B, T, H, dk).transpose(0, 2, 1, 3)', '<b>Keys</b> — what each word advertises.'],
        ['v = (X @ p[f"{l}.Wv"]).reshape(B, T, H, dk).transpose(0, 2, 1, 3)', '<b>Values</b> — what each word hands over when chosen.'],
        ['scores = q @ k.transpose(0, 1, 3, 2) / np.sqrt(dk)', '<b>Score every pair.</b> Query · Key for every pair of words (a T×T table), divided by √dk to keep numbers small. A high score means "this earlier word is relevant to me".'],
        ['scores = np.where(np.tril(np.ones((T, T), bool)), scores, -1e9)', '<b>Causal mask.</b> <code>np.tril</code> makes a lower-triangle of True. Everything above the diagonal (the <i>future</i>) is set to −1 billion so it will get 0% attention.'],
        ['att = softmax(scores)', '<b>Attention weights.</b> Each row becomes percentages adding to 100%. This is the picture in the Predict tab!'],
        ['ctx = (att @ v).transpose(0, 2, 1, 3).reshape(B, T, d)', '<b>Blend the Values</b> using those percentages, then glue the heads back together into one 32-number vector per word.'],
        ['H1 = X + ctx @ p[f"{l}.Wo"]', 'Mix the heads with the Output table, then <b>add it to the original X</b> (residual connection): keep what you knew, plus what attention found.'],
        ['Z = H1 @ p[f"{l}.W1"] + p[f"{l}.b1"]', '<b>Feed-forward, step 1:</b> expand each word\'s vector to 64 numbers.'],
        ['A = np.maximum(Z, 0)', 'ReLU: switch off negatives (the same non-linearity used in the CNN).'],
        ['H2 = H1 + A @ p[f"{l}.W2"] + p[f"{l}.b2"]', '<b>Feed-forward, step 2:</b> shrink back to 32 numbers and add (residual again). This is the block\'s output.'],
        ['return H2, dict(X=X, q=q, k=k, v=v, scores=scores, att=att, ctx=ctx, H1=H1, Z=Z, A=A, H2=H2)', 'Return the result, plus every intermediate value (<code>att</code> especially) so the UI can draw them and backpropagation can use them.'],
      ],
    },
    {
      title: 'forward — from word IDs to next-word scores',
      intro: 'Chain the pieces together.',
      rows: [
        ['def forward(self, ids):', 'Run the whole model on a batch of ID lists.'],
        ['B, T = ids.shape', 'B sentences, each T tokens long.'],
        ['X = self.p["tok"][ids] + self.p["pos"][:T]', '<b>Embeddings + position.</b> Look up each word\'s vector from the table, and <b>add</b> the vector for its position (0, 1, 2 …).'],
        ['for l in range(self.n_layers):', 'Pass through each Transformer block in turn…'],
        ['X, c = self.block_forward(l, X)', '…each one refining every word\'s vector using context.'],
        ['cache["logits"] = X @ self.p["Wout"] + self.p["bout"]', '<b>Scores.</b> Turn every vector into one number per vocabulary word. Bigger score = more likely next word.'],
        ['return cache["logits"], cache', 'Hand back the scores and the cache of intermediate values.'],
      ],
    },
    {
      title: 'loss_and_grads — measure the error, then blame',
      intro: 'Same recipe as the CNN: loss, then gradients flowing backwards.',
      rows: [
        ['logits, cache = self.forward(ids)', 'Step 1 — make the guess for every position.'],
        ['probs = softmax(logits)', 'Scores → probabilities.'],
        ['n = mask.sum()', 'How many real (non-padding) positions there are.'],
        ['picked = np.take_along_axis(probs, targets[..., None], axis=-1)[..., 0]', 'For each position, pick out the probability the model gave to the <b>correct next word</b>.'],
        ['loss = float(-(np.log(picked + 1e-12) * mask).sum() / n)', 'Step 2 — <b>cross-entropy loss</b>: −log of that probability, averaged over real positions. 100% on the right word → 0; 1% → large.'],
        ['dlogits *= mask[..., None] / n', 'Start the blame at the output: (probability − correct answer), ignoring padding and averaging over positions.'],
        ['dX = dlogits @ self.p["Wout"].T', 'Step 3 — push the blame back through the output layer…'],
        ['for l in reversed(range(self.n_layers)):', '…then backwards through each block, last block first.'],
        ['dX = self.block_backward(l, cache["layers"][l], dX, g)', 'Each block works out gradients for its own weights (Q, K, V, O, feed-forward) and passes the blame on.'],
        ['np.add.at(g["tok"], ids, dX)', 'Finally, the blame reaches the embeddings. A word that appears several times collects blame from each place (<code>add.at</code> adds them up).'],
      ],
    },
    {
      title: 'The training loop and Adam (same as the CNN lesson)',
      intro: 'From the <code>train</code> method of the <code>Lab</code> class.',
      rows: [
        ['ids = rng.integers(0, len(TRAIN), batch)', 'Pick a random batch of training sentences.'],
        ['X, Y, M = make_batch([TRAIN[j] for j in ids])', 'Pad them to equal length and build inputs, targets and mask.'],
        ['loss, g, _ = self.model.loss_and_grads(X, Y, M)', 'Steps 1–3: guess, measure the error, backpropagate.'],
        ['self.model.step(g, lr=lr)', 'Step 4: Adam nudges every weight a little. The <code>step</code> method is the same one used in the CNN.'],
      ],
    },
    {
      title: 'Writing text — sampling the next word',
      intro: 'Generation turns probabilities into a chosen word, appends it, and repeats.',
      rows: [
        ['z[[PAD, START]] = -1e9', 'The padding and start tokens are never real answers, so make them impossible.'],
        ['return softmax(z / max(temperature, 1e-3))', '<b>Temperature</b>: divide the scores by it before softmax. Small → one word dominates; large → probabilities flatten out.'],
        ['i = int(p.argmax()) if temperature <= 0 else int(rng.choice(len(p), p=p))', 'Temperature 0 = always take the most likely word (<code>argmax</code>). Otherwise <b>roll weighted dice</b>: a word with 30% probability is chosen 30% of the time.'],
        ['cur.append(WORDS[i])', 'Add the chosen word to the text… and loop: the model now reads the longer text and predicts again. This is <b>autoregression</b>.'],
        ['if WORDS[i] == ".":', 'Stop when the model writes a full stop (end of sentence).'],
      ],
    },
  ];

  const after = `
  <div class="card">
    <h2>Kinds of Transformers</h2>
    <div style="overflow:auto"><table class="ot"><tr><th>Family</th><th>What it does</th><th>Examples</th></tr>
      <tr><td><b>Decoder-only</b> <span class="tag">this lesson</span></td><td>Reads left-to-right and predicts the next word (causal mask). Great at writing, chatting and coding.</td><td>GPT, Claude, Llama, Gemini</td></tr>
      <tr><td><b>Encoder-only</b></td><td>Sees the whole sentence both ways (no mask) and builds a deep understanding of it — fill-in-the-blank training.</td><td>BERT, search/ranking models</td></tr>
      <tr><td><b>Encoder–decoder</b></td><td>An encoder reads the input; a decoder writes the output while attending to it. The original 2017 design for translation.</td><td>T5, original "Attention Is All You Need"</td></tr>
      <tr><td><b>Vision Transformer (ViT)</b></td><td>Cuts an image into patches and treats each patch like a word.</td><td>ViT, image models, many CLIP-style models</td></tr>
      <tr><td><b>Multimodal</b></td><td>Words, image patches and audio all become tokens in one Transformer.</td><td>Modern assistants that see and hear</td></tr>
    </table></div>
  </div>

  <div class="card">
    <h2>Transformer vs the networks you already met</h2>
    <table class="ot"><tr><th></th><th>CNN</th><th>RNN / LSTM</th><th>Transformer</th></tr>
      <tr><td><b>Built for</b></td><td>images, grids</td><td>sequences, one step at a time</td><td>sequences, all at once</td></tr>
      <tr><td><b>How it sees context</b></td><td>small sliding windows (filters)</td><td>a memory passed from word to word</td><td>every word attends to every earlier word</td></tr>
      <tr><td><b>Long-range links</b></td><td>needs many layers</td><td>memory fades</td><td>direct, one step</td></tr>
      <tr><td><b>Parallel training</b></td><td>yes</td><td>no (sequential)</td><td>yes — why it scales</td></tr>
      <tr><td><b>Core operation</b></td><td>convolution</td><td>recurrent update</td><td>attention (Q·K, softmax, V)</td></tr>
    </table>
    <div class="note"><b>Same learning recipe in all of them:</b> guess → loss → gradients → step. And the feed-forward part inside each Transformer block is built from the same neurons you met in linear and logistic regression.</div>
  </div>

  <div class="card">
    <h2>Important limits to remember</h2>
    <div class="steps">
      <div class="step"><h4>🎯 It predicts what is <i>likely</i></h4><p>Not what is <i>true</i>. It can sound confident and still be wrong ("hallucination"). Our model, trained only on cats and dogs, would happily say any grammatical thing.</p></div>
      <div class="step"><h4>📏 Limited context</h4><p>It only sees a fixed window of recent tokens. Ours: 12. Real ones: very large, but still finite.</p></div>
      <div class="step"><h4>📚 Only knows its data</h4><p>Everything it "knows" came from training text, including that text's gaps and biases. Try asking ours about a zebra — it doesn't even have the word!</p></div>
    </div>
  </div>`;

  return { before, walk, after };
})();
