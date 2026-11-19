/* Transformer lesson UI. All the maths happens in Python (transformer.py) via /api/tf/*.
   Registers itself as an extra topic; ml.js adds it to the topic bar. */
(function () {
  'use strict';
  const $ = s => document.querySelector(s);
  const $$ = s => [...document.querySelectorAll(s)];
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const n2 = (v, d = 2) => Number(v).toFixed(d);
  const pct = v => (v * 100 < 1 && v > 0 ? '<1' : Math.round(v * 100)) + '%';
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  const esc = s => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  async function api(op, body) {
    const r = await fetch('/api/tf/' + op, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body || {}) });
    return r.json();
  }
  const GCOL = { function: '#94a3b8', adjective: '#a855f7', who: '#2563eb', verb: '#f97316', thing: '#16a34a', special: '#111' };
  const GNAME = { function: 'little words', adjective: 'adjectives', who: 'who (animals, people)', verb: 'verbs', thing: 'things & places' };
  const mix = (a, b, t) => { t = clamp(t, 0, 1); return a.map((v, i) => Math.round(v + (b[i] - v) * t)); };
  const div = v => v >= 0 ? mix([255, 255, 255], [220, 38, 38], v) : mix([255, 255, 255], [37, 99, 235], -v);
  const seq = v => v < .5 ? mix([248, 250, 252], [165, 180, 252], v * 2) : mix([165, 180, 252], [49, 46, 129], (v - .5) * 2);

  const TF = { info: null, st: null, snap: 0, probe: 0, words: ['the', 'cat', 'sleeps', 'on', 'the'], tr: null, layer: 0, head: 0, q: null, gen: false, ready: false };

  /* ---------- canvas helper ---------- */
  function prep(cv, w, h) {
    const dpr = window.devicePixelRatio || 1;
    cv.width = w * dpr; cv.height = h * dpr; cv.style.width = w + 'px'; cv.style.height = h + 'px';
    const g = cv.getContext('2d'); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, w, h); return g;
  }
  function fit(cv, h) {            // full-width canvas
    const w = cv.parentElement.clientWidth; if (!w) return null; return { g: prep(cv, w, h), w, h };
  }

  /* ---------- simple line chart ---------- */
  function chart(id, o) {
    const cv = $(id), f = fit(cv, o.h || 210); if (!f) return;
    const { g, w, h } = f, L = 46, R = 10, T = 10, B = 30, pw = w - L - R, ph = h - T - B;
    const X = x => L + pw * x / Math.max(1, o.xmax), Y = y => T + ph * (1 - clamp((y - o.ymin) / (o.ymax - o.ymin), 0, 1));
    g.font = '11px sans-serif'; g.lineWidth = 1;
    for (let i = 0; i <= 4; i++) { const v = o.ymin + (o.ymax - o.ymin) * i / 4, y = Y(v); g.strokeStyle = '#e8ebf2'; g.beginPath(); g.moveTo(L, y); g.lineTo(L + pw, y); g.stroke(); g.fillStyle = '#667085'; g.textAlign = 'right'; g.fillText(v.toFixed(o.dec ?? 1), L - 6, y + 4); }
    g.fillStyle = '#344054'; g.textAlign = 'center'; g.fillText(o.xl || 'training step', L + pw / 2, h - 6);
    g.save(); g.beginPath(); g.rect(L, T, pw, ph); g.clip();
    (o.series || []).forEach(s => {
      g.strokeStyle = s.color; g.fillStyle = s.color; g.lineWidth = s.w || 2; g.setLineDash(s.dash || []);
      if (s.pts.length) { g.beginPath(); s.pts.forEach(([x, y], i) => { i ? g.lineTo(X(x), Y(y)) : g.moveTo(X(x), Y(y)); }); g.stroke(); }
      g.setLineDash([]); if (s.dots) s.pts.forEach(([x, y]) => { g.beginPath(); g.arc(X(x), Y(y), 3.5, 0, 7); g.fill(); });
    });
    g.restore();
    (o.hlines || []).forEach(l => { g.strokeStyle = l.color; g.setLineDash([6, 4]); g.lineWidth = 1.6; g.beginPath(); g.moveTo(L, Y(l.y)); g.lineTo(L + pw, Y(l.y)); g.stroke(); g.setLineDash([]); g.fillStyle = l.color; g.textAlign = 'right'; g.font = '11px sans-serif'; g.fillText(l.label, L + pw - 4, Y(l.y) - 5); });
    g.strokeStyle = '#cbd2e0'; g.strokeRect(L, T, pw, ph);
  }

  /* ====================== markup ====================== */
  const slider = (id, label, min, max, step, val) => `<label class="ctl">${label} <b id="${id}v"></b><input id="${id}" type="range" min="${min}" max="${max}" step="${step}" value="${val}"></label>`;
  const stage = (n, title, desc) => `<div class="stagehead"><span class="n">${n}</span><h3>${title}</h3></div><p class="lead" style="margin:0 0 10px">${desc}</p>`;

  function html() {
    return `
<section class="ptab" id="p-tf-data">
  <div class="card">
    <h2>Step 1 — The task: guess the next word</h2>
    <p class="lead">A <b>language model</b> reads some words and predicts the <b>next word</b>. That is how ChatGPT and Claude work — we just do it with a tiny made-up language so that you can see inside.</p>
    <div class="cols2">
      <div><h3>Our tiny language</h3><div id="tf-facts" style="font-size:14px"></div>
        <div class="note" style="margin-top:10px"><b>The facts hidden in the data:</b> dogs eat <i>meat</i>, cats drink <i>milk</i>, a cat sleeps on the <i>sofa</i> but a dog sleeps on the <i>mat</i>… The model is never told any of this. It must discover it just by predicting next words.</div></div>
      <div><h3>How a sentence becomes training examples</h3>
        <div style="display:flex;gap:8px;align-items:center;margin-bottom:8px"><select id="tf-sent" style="flex:1;min-width:0"></select><button class="btn sec" id="tf-rand">🎲 Random</button></div>
        <div id="tf-toks" style="margin-bottom:6px"></div>
        <div class="hint">Every position becomes a question: <i>"given the words so far, what comes next?"</i></div></div>
    </div>
    <table class="pairs" id="tf-pairs" style="margin-top:10px"></table>
  </div>
  <div class="card">
    <h2>Step 2 — Words become numbers (tokens)</h2>
    <p class="lead">A neural network only understands numbers, so every word gets an <b>ID</b>. Our vocabulary has just <span id="tf-vn">46</span> tokens. (Real models use word-<i>pieces</i>: about 50,000–200,000 of them.)</p>
    <div class="vgrid" id="tf-vocab"></div>
    <div class="legend2" id="tf-vleg"></div>
  </div>
  <div class="card">
    <h2>Step 3 — The model at a glance</h2>
    <div class="flow" style="display:flex;flex-wrap:wrap;gap:6px;align-items:center;font-size:13.5px">
      <span class="tok function">words</span>→<span class="tok who">token IDs</span>→<span class="tok adjective">embedding + position</span>→<span class="tok verb">self-attention</span>→<span class="tok thing">feed-forward</span>→<span class="tok function">scores</span>→<span class="tok who">next-word probabilities</span></div>
    <div id="tf-arch" style="margin-top:10px;font-size:14px"></div>
  </div>
</section>

<section class="ptab" id="p-tf-train">
  <div class="card">
    <h2>Step 4 — Training: learning from next-word guesses</h2>
    <p class="lead">At the start the weights are random, so the model babbles. Each training step: <b>guess</b> the next word at every position → <b>measure the error</b> → <b>backpropagate</b> → <b>adjust</b>. Same loop as before!</p>
    <div class="row">
      <div style="width:290px">
        ${slider('tf-steps', 'Training steps', 50, 2000, 50, 600)}
        ${slider('tf-lr', 'Learning rate', 0, 4, 1, 2)}
        ${slider('tf-bs', 'Batch size <small>(sentences per step)</small>', 0, 3, 1, 2)}
        ${slider('tf-dl', 'Slow motion <small>(delay per step)</small>', 0, 40, 1, 8)}
        <div style="display:flex;gap:8px;flex-wrap:wrap"><button class="btn" id="tf-go">▶ Train</button><button class="btn sec" id="tf-fresh">↺ From scratch</button><button class="btn red" id="tf-stop" style="display:none">■ Stop</button></div>
        <div class="bar" style="margin-top:12px"><i id="tf-prog"></i></div>
        <div class="msg" id="tf-trmsg"></div>
      </div>
      <div class="grow">
        <div class="cols2">
          <div><h3>Loss <small style="font-weight:400;color:var(--muted)">— lower is better 📉</small></h3><div><canvas id="tf-chloss" class="tfcanvas"></canvas></div></div>
          <div><h3>Next-word accuracy <small style="font-weight:400;color:var(--muted)">📈</small></h3><div><canvas id="tf-chacc" class="tfcanvas"></canvas></div></div>
        </div>
        <div class="legend2"><span><i style="background:#c7d2fe"></i>each training step</span><span><i style="background:#4f46e5"></i>smoothed</span><span><i style="background:#16a34a"></i>test sentences (held out)</span><span><i style="background:#dc2626"></i>best possible</span></div>
        <div class="note warn" style="margin-top:8px"><b>Why a "best possible" line?</b> After "the cat" the next word is genuinely uncertain (eats? drinks? sleeps?). No model can beat that — reaching the dashed line means it has learned everything there is to learn.</div>
      </div>
    </div>
  </div>
  <div class="card">
    <h2>Watch the model learn</h2>
    <p class="lead">Drag through time. First it babbles, then it learns <b>grammar</b>, then the <b>facts</b>.</p>
    <label class="ctl" style="max-width:480px">Training step <b id="tf-snapv">0</b><input id="tf-snap" type="range" min="0" max="0" value="0"></label>
    <div class="row">
      <div class="grow" style="flex:1 1 360px">
        <h3>What would come next?</h3>
        <div class="seg" id="tf-probes" style="flex-wrap:wrap;margin-bottom:8px"></div>
        <div id="tf-pbars"></div>
        <h3 style="margin-top:14px">A sentence it writes now</h3>
        <div id="tf-text" style="font-size:19px;font-weight:600;color:#312e81;min-height:30px"></div>
      </div>
      <div class="grow" style="flex:1 1 420px">
        <h3>Where it puts each word <small style="font-weight:400;color:var(--muted)">(a 2-D map of the word vectors)</small></h3>
        <div><canvas id="tf-emb" class="tfcanvas"></canvas></div>
        <div class="legend2" id="tf-eleg"></div>
        <p class="hint">At first the words are scattered randomly. After training, words that behave alike (animals, verbs, foods) drift together — the model discovered "meaning" from word order alone.</p>
      </div>
    </div>
  </div>
</section>

<section class="ptab" id="p-tf-predict">
  <div class="card">
    <h2>Step 5 — Inside a prediction</h2>
    <p class="lead">Type the start of a sentence (or click words below) and see exactly how the Transformer arrives at its next-word guess.</p>
    <div class="promptbox"><input type="text" id="tf-prompt" value="the cat sleeps on the" autocomplete="off" spellcheck="false">
      <button class="btn sec" id="tf-undo">⌫ Undo word</button><button class="btn sec" id="tf-clear">Clear</button></div>
    <div class="msg" id="tf-pmsg"></div>
    <div class="vgrid" id="tf-chipbox" style="margin-top:4px"></div>
    <div class="note warn" id="tf-untrained" style="display:none"><b>The model is not trained yet</b> — its weights are random, so everything below is noise. Go to <b>Step 4</b>, press Train, then come back.</div>
  </div>

  <div class="card">
    ${stage(1, 'Tokens', 'The text is split into tokens and each becomes an ID. A hidden start token <b>&lt;s&gt;</b> is always added in front.')}
    <div id="tf-ptoks"></div>
  </div>

  <div class="card">
    ${stage(2, 'Embeddings + position', 'Each ID looks up its 32-number <b>word vector</b>. A <b>position vector</b> is added so the model knows the word order. (<span style="color:#dc2626">red = positive</span>, <span style="color:#2563eb">blue = negative</span>; each row is one word, each column one of the 32 numbers.)')}
    <div class="row" id="tf-heats">
      <div><div class="hint"><b>word vector</b> (meaning)</div><canvas id="tf-h1" class="tfcanvas" style="border:0"></canvas></div>
      <div style="align-self:center;font-size:26px;color:var(--muted)">+</div>
      <div><div class="hint"><b>position vector</b> (where)</div><canvas id="tf-h2" class="tfcanvas" style="border:0"></canvas></div>
      <div style="align-self:center;font-size:26px;color:var(--muted)">=</div>
      <div><div class="hint"><b>what attention receives</b></div><canvas id="tf-h3" class="tfcanvas" style="border:0"></canvas></div>
    </div>
  </div>

  <div class="card">
    ${stage(3, 'Self-attention', 'Each word (a <b>row</b>) decides how much to look at each earlier word (the <b>columns</b>). Numbers are percentages that add up to 100% per row. The grey triangle is the <b>causal mask</b>: a word cannot look at the future.')}
    <div style="display:flex;gap:14px;align-items:center;flex-wrap:wrap;margin-bottom:8px">
      <span id="tf-layerbox" style="display:none">Layer <span class="seg" id="tf-layers"></span></span>
      <span>Head <span class="seg" id="tf-heads"></span></span>
      <span class="hint">👆 Click a row (or an arc picture) to choose which word is "looking".</span></div>
    <div class="row" style="align-items:flex-start">
      <div style="overflow:auto;max-width:100%"><canvas id="tf-att" class="tfcanvas"></canvas></div>
      <div style="flex:1 1 340px">
        <div id="tf-narr" style="font-size:14.5px;margin-bottom:8px"></div>
        <canvas id="tf-arcs" class="tfcanvas" style="width:100%"></canvas>
      </div>
    </div>
    <h3 style="margin-top:14px">The maths for the chosen word <small style="font-weight:400;color:var(--muted)">(Query · Key ÷ √d → softmax)</small></h3>
    <div id="tf-qk"></div>
    <div class="note" style="font-size:13px"><b>Different heads look for different things.</b> Compare Head 1 and Head 2 — and try <code>the dog sleeps on the</code> vs <code>the cat sleeps on the</code> to see the last word looking back for the animal.</div>
  </div>

  <div class="card">
    ${stage(4, 'Feed-forward + residual', 'After gathering context, a small neural network processes the chosen word\'s vector. Both steps <b>add</b> to the vector instead of replacing it.')}
    <div id="tf-ffn" style="font-size:14px"></div>
  </div>

  <div class="card">
    ${stage(5, 'Output: next-word probabilities', 'The last word\'s vector becomes one <b>score</b> per vocabulary word, and softmax turns them into probabilities. <b>Click a bar</b> to add that word to the sentence.')}
    <div class="row">
      <div style="flex:1.2 1 380px"><div id="tf-obars"></div><div id="tf-oend"></div></div>
      <div style="flex:1 1 300px">
        ${slider('tf-temp', 'Temperature <small>(creativity)</small>', 0.1, 2, 0.05, 1)}
        <div class="hint" style="margin:-4px 0 10px">Low → always the favourite. High → flatter, more surprising.</div>
        <label class="cb2"><input type="checkbox" id="tf-greedy"><span>Always pick the <b>most likely</b> word (greedy)</span></label>
        <div style="display:flex;gap:8px;flex-wrap:wrap;margin-top:8px"><button class="btn" id="tf-gen">✨ Write the rest of the sentence</button><button class="btn sec" id="tf-gstop" style="display:none">■ Stop</button></div>
        <div class="msg" id="tf-genmsg"></div>
        <div class="note" style="font-size:13px"><b>Autoregression:</b> each chosen word is added to the input and the whole model runs again — one word at a time.</div>
      </div>
    </div>
  </div>
</section>

<section class="ptab" id="p-tf-learn"><div id="tf-learn-body"></div></section>`;
  }

  /* ====================== tab 1: data ====================== */
  const wcat = w => (TF.info.category[TF.info.words.indexOf(w)] || 'special');
  function tokChip(w, id, extra = '') { return `<span class="tok ${w === '<s>' || w === '<pad>' ? 'special' : wcat(w)} ${extra}">${esc(w)}<small>${id}</small></span>`; }
  function drawSentence() {
    const s = $('#tf-sent').value.split(' '), I = TF.info, ids = s.map(w => I.words.indexOf(w));
    $('#tf-toks').innerHTML = tokChip('<s>', 1) + s.map((w, i) => tokChip(w, ids[i])).join('');
    const seqw = ['<s>', ...s];
    $('#tf-pairs').innerHTML = '<tr><th style="text-align:left;color:var(--muted);font-size:12px">words so far (input)</th><th></th><th style="text-align:left;color:var(--muted);font-size:12px">correct next word (target)</th></tr>' +
      s.map((w, i) => `<tr><td class="ctx">${seqw.slice(0, i + 1).map(esc).join(' ')}</td><td class="arrow">→</td><td>${tokChip(w, ids[i])}</td></tr>`).join('');
  }
  function drawVocab() {
    const I = TF.info;
    $('#tf-vocab').innerHTML = I.words.map((w, i) => tokChip(w, i)).join('');
    $('#tf-vn').textContent = I.words.length;
    $('#tf-vleg').innerHTML = Object.entries(GNAME).map(([k, n]) => `<span><i style="background:${GCOL[k]}"></i>${n}</span>`).join('') + '<span><i style="background:#111"></i>special</span>';
    $('#tf-facts').innerHTML = `<b>${I.words.length}</b> tokens · <b>${I.sentences.length}</b> sentences (${I.n_train} for training, ${I.n_test} kept hidden for testing)<br><span style="color:var(--muted)">Examples:</span><ul class="tight">${[0, 40, 70, 100].map(i => `<li><i>${esc(I.sentences[i % I.sentences.length])}</i></li>`).join('')}</ul>`;
    $('#tf-arch').innerHTML = `Vector size <b>${I.d}</b> · attention heads <b>${I.heads}</b> · feed-forward size <b>${I.d_ff}</b> · layers <b>${I.layers}</b> · max length <b>${I.max_len}</b> tokens → <b style="color:var(--brand)">${I.n_params.toLocaleString()} numbers to learn</b> (GPT-class models have billions).`;
    const sel = $('#tf-sent'); sel.innerHTML = I.sentences.map(s => `<option>${esc(s)}</option>`).join(''); sel.value = I.sentences[3];
    drawSentence();
    $('#tf-chipbox').innerHTML = I.words.slice(2).map(w => `<button class="tok ${wcat(w)}" data-w="${esc(w)}" style="cursor:pointer;border:2px solid transparent;font-family:inherit">${esc(w)}</button>`).join('');
    $$('#tf-chipbox button').forEach(b => b.onclick = () => addWord(b.dataset.w));
  }

  /* ====================== tab 2: training ====================== */
  const LRS = [0.0003, 0.001, 0.003, 0.01, 0.03], BS = [8, 16, 32, 64];
  function sliderLabels() {
    $('#tf-stepsv').textContent = $('#tf-steps').value; $('#tf-lrv').textContent = LRS[+$('#tf-lr').value];
    $('#tf-bsv').textContent = BS[+$('#tf-bs').value]; $('#tf-dlv').textContent = +$('#tf-dl').value === 0 ? 'off' : $('#tf-dl').value + ' ms';
  }
  async function startTrain(reset) {
    if (TF.st && TF.st.running) return;
    const r = await api('train', { steps: +$('#tf-steps').value, lr: LRS[+$('#tf-lr').value], batch: BS[+$('#tf-bs').value], delay: +$('#tf-dl').value / 1000, reset });
    if (r.error) { $('#tf-trmsg').textContent = r.error; return; }
    if (reset) TF.snap = 0;
    poll();
  }
  let pollT = null;
  async function poll() {
    clearTimeout(pollT);
    const s = await api('status'); TF.st = s; TF.ready = true; drawTrain();
    if (s.running) pollT = setTimeout(poll, 300);
    else if (TF.trace) predictNow(true);
  }
  function drawTrain() {
    const s = TF.st; if (!s) return;
    $('#tf-go').style.display = s.running ? 'none' : ''; $('#tf-fresh').style.display = s.running ? 'none' : ''; $('#tf-stop').style.display = s.running ? '' : 'none';
    $('#tf-prog').style.width = (s.progress || 0) * 100 + '%';
    $('#tf-trmsg').textContent = s.running ? `Training… step ${s.step}` : (s.message === 'stopped' ? 'Stopped.' : s.step ? `Done — ${s.step} steps so far.` : '');
    $('#tf-untrained').style.display = s.step === 0 ? '' : 'none';
    const I = TF.info, loss = s.loss, sm = loss.map((_, i) => { const w = loss.slice(Math.max(0, i - 12), i + 1); return w.reduce((a, b) => a + b, 0) / w.length; });
    const xmax = Math.max(50, s.step), tp = s.test || [];
    chart('#tf-chloss', { xmax, ymin: 0, ymax: Math.ceil(Math.max(1, ...(loss.slice(0, 20).length ? loss.slice(0, 20) : [4])) * 2) / 2, dec: 1,
      series: [{ pts: loss.map((y, i) => [i + 1, y]), color: '#c7d2fe', w: 1.2 }, { pts: sm.map((y, i) => [i + 1, y]), color: '#4f46e5', w: 2.2 }, { pts: tp.map(p => [p.step, p.loss]), color: '#16a34a', dots: true, w: 1.5 }],
      hlines: [{ y: I.floor_loss, color: '#dc2626', label: 'best possible' }] });
    chart('#tf-chacc', { xmax, ymin: 0, ymax: 1, dec: 1, series: [{ pts: tp.map(p => [p.step, p.acc]), color: '#16a34a', dots: true, w: 2 }], hlines: [{ y: I.ceil_acc, color: '#dc2626', label: 'best possible' }] });
    const n = (s.snaps || []).length, sl = $('#tf-snap'), atEnd = +sl.value >= +sl.max;
    sl.max = Math.max(0, n - 1); if (atEnd) sl.value = sl.max;
    TF.snap = +sl.value; drawSnap();
  }
  function drawSnap() {
    const s = TF.st, I = TF.info; if (!s || !s.snaps || !s.snaps.length) { $('#tf-pbars').innerHTML = '<div class="hint">Press <b>Train</b> to begin.</div>'; $('#tf-text').textContent = ''; return; }
    const sn = s.snaps[clamp(TF.snap, 0, s.snaps.length - 1)];
    $('#tf-snapv').textContent = sn.step === 0 ? '0 (before training)' : sn.step;
    $('#tf-probes').innerHTML = I.prompts.map((p, i) => `<button class="${i === TF.probe ? 'on' : ''}" data-i="${i}">${esc(p)} …</button>`).join('');
    $$('#tf-probes button').forEach(b => b.onclick = () => { TF.probe = +b.dataset.i; drawSnap(); });
    const pr = sn.probe[I.prompts[TF.probe]];
    $('#tf-pbars').innerHTML = pr.map(([w, p], i) => `<div class="pbar ${i === 0 ? 'top' : ''}"><b>${esc(w)}</b><div class="bar"><i style="width:${p * 100}%"></i></div><span>${pct(p)}</span></div>`).join('');
    $('#tf-text').textContent = sn.text;
    drawEmb(sn);
  }
  function drawEmb(sn, hover) {
    const cv = $('#tf-emb'), f = fit(cv, 400); if (!f) return;
    const { g, w, h } = f, I = TF.info, words = I.words.slice(2), cats = I.category.slice(2);
    const pctl = (a, q) => { const v = a.map(Math.abs).sort((x, y) => x - y); return Math.max(0.001, v[Math.floor((v.length - 1) * q)]); };
    const mx = pctl(sn.emb.map(p => p[0]), .92) * 1.15, my = pctl(sn.emb.map(p => p[1]), .92) * 1.15;
    const pts = sn.emb.map(([x, y]) => [clamp(w / 2 + x / mx * (w / 2 - 44), 10, w - 10), clamp(h / 2 - y / my * (h / 2 - 22), 10, h - 10)]);
    TF.embPts = pts; TF.embSn = sn;
    g.font = '11px sans-serif'; g.textAlign = 'left';
    pts.forEach(([x, y], i) => { g.fillStyle = GCOL[cats[i]] || '#111'; g.beginPath(); g.arc(x, y, i === hover ? 7 : 4.5, 0, 7); g.fill(); if (i === hover) { g.strokeStyle = '#111'; g.lineWidth = 2; g.stroke(); } });
    const boxes = [], order = [...pts.keys()]; if (hover != null) order.unshift(...order.splice(hover, 1));
    order.forEach(i => {
      const [x, y] = pts[i]; g.font = (i === hover ? 'bold 13px' : '11px') + ' sans-serif';
      const tw = g.measureText(words[i]).width, flip = x + 12 + tw > w, lx = flip ? x - 8 - tw : x + 8, bx = [lx - 1, y - 6, lx + tw, y + 6];
      if (i !== hover && boxes.some(r => bx[0] < r[2] && bx[2] > r[0] && bx[1] < r[3] && bx[3] > r[1])) return;   // skip labels that would overlap
      boxes.push(bx);
      if (i === hover) { g.fillStyle = 'rgba(255,255,255,.9)'; g.fillRect(lx - 3, y - 10, tw + 6, 18); }
      g.fillStyle = i === hover ? '#111' : '#344054'; g.fillText(words[i], lx, y + 4);
    });
    cv.onmousemove = e => { const r = cv.getBoundingClientRect(), mxp = e.clientX - r.left, myp = e.clientY - r.top; let k = null, bd = 18 * 18; pts.forEach(([x, y], i) => { const d = (x - mxp) ** 2 + (y - myp) ** 2; if (d < bd) { bd = d; k = i; } }); if (k !== TF.embHover) { TF.embHover = k; drawEmb(sn, k); } };
    cv.onmouseleave = () => { if (TF.embHover != null) { TF.embHover = null; drawEmb(sn); } };
    $('#tf-eleg').innerHTML = Object.entries(GNAME).map(([k, n]) => `<span><i style="background:${GCOL[k]}"></i>${n}</span>`).join('') + '<span style="color:var(--muted)">· hover a dot to name it</span>';
  }

  /* ====================== tab 3: prediction ====================== */
  function parsePrompt(txt) { return txt.toLowerCase().replace(/\./g, ' . ').split(/\s+/).filter(Boolean); }
  function syncPrompt() { $('#tf-prompt').value = TF.words.join(' '); }
  function addWord(w) { if (TF.gen) return; if (TF.words.length >= TF.info.max_len - 2) { $('#tf-pmsg').textContent = 'That is the longest sentence this model can read.'; return; } TF.words.push(w); syncPrompt(); predictNow(); }
  let pdeb = null;
  async function predictNow(keep) {
    const msg = $('#tf-pmsg'), inp = $('#tf-prompt'), words = TF.words;
    inp.classList.remove('bad'); msg.className = 'msg'; msg.textContent = '';
    if (!words.length) { TF.tr = null; $('#tf-ptoks').innerHTML = '<span class="hint">Type or click a word to begin.</span>'; ['#tf-obars', '#tf-qk', '#tf-narr', '#tf-ffn'].forEach(i => $(i).innerHTML = ''); return; }
    const r = await api('predict', { words });
    if (r.error) { msg.className = 'msg bad'; msg.textContent = r.error + ' — click the word buttons to see what the model knows.'; inp.classList.add('bad'); return; }
    TF.tr = r; if (!keep || TF.q === null || TF.q >= r.words.length) TF.q = r.words.length - 1;
    const st = await api('status'); TF.st = TF.st || st; $('#tf-untrained').style.display = st.step === 0 ? '' : 'none';
    drawPredict();
  }
  function heat(cv, rows, labels, o) {
    const T = rows.length, C = rows[0].length, lw = o.labelW || 58, w = lw + C * o.cw, h = T * o.ch + 2, g = prep(cv, w, h);
    g.font = '12px sans-serif'; g.textAlign = 'right';
    rows.forEach((row, i) => { g.fillStyle = '#344054'; g.fillText(labels[i], lw - 6, i * o.ch + o.ch / 2 + 4); row.forEach((v, j) => { g.fillStyle = `rgb(${o.cmap(v / o.vmax)})`; g.fillRect(lw + j * o.cw, i * o.ch, o.cw - .5, o.ch - 1); }); });
  }
  function drawPredict() {
    const r = TF.tr; if (!r) return; const I = TF.info, T = r.words.length;
    $('#tf-ptoks').innerHTML = r.words.map((w, i) => tokChip(w, r.ids[i])).join('<span style="color:var(--muted)">&nbsp;</span>');
    const vm = Math.max(...r.tok.flat().map(Math.abs), ...r.pos.flat().map(Math.abs), 0.01), sum = r.tok.map((row, i) => row.map((v, j) => v + r.pos[i][j]));
    const o = { cw: 9, ch: 24, vmax: vm, cmap: div };
    heat($('#tf-h1'), r.tok, r.words, o); heat($('#tf-h2'), r.pos, r.words.map((_, i) => '#' + i), Object.assign({}, o, { labelW: 30 })); heat($('#tf-h3'), sum, r.words.map((_, i) => '#' + i), Object.assign({}, o, { labelW: 30 }));
    // layer / head selectors
    const L = r.layers.length, H = r.layers[0].att.length; TF.layer = Math.min(TF.layer, L - 1); TF.head = Math.min(TF.head, H - 1);
    $('#tf-layerbox').style.display = L > 1 ? '' : 'none';
    $('#tf-layers').innerHTML = r.layers.map((_, i) => `<button class="${i === TF.layer ? 'on' : ''}" data-i="${i}">${i + 1}</button>`).join('');
    $('#tf-heads').innerHTML = Array.from({ length: H }, (_, i) => `<button class="${i === TF.head ? 'on' : ''}" data-i="${i}">Head ${i + 1}</button>`).join('');
    $$('#tf-layers button').forEach(b => b.onclick = () => { TF.layer = +b.dataset.i; drawPredict(); });
    $$('#tf-heads button').forEach(b => b.onclick = () => { TF.head = +b.dataset.i; drawPredict(); });
    drawAtt(); drawFFN(); drawOut();
  }
  function drawAtt() {
    const r = TF.tr, T = r.words.length, Ly = r.layers[TF.layer], att = Ly.att[TF.head], cell = clamp(Math.floor(520 / T), 36, 56), lw = 72, top = 66;
    const cv = $('#tf-att'), w = lw + T * cell + 4, h = top + T * cell + 4, g = prep(cv, w, h);
    g.font = '12px sans-serif'; g.fillStyle = '#667085'; g.textAlign = 'left'; g.fillText('words being looked AT (keys) →', lw, 14);
    r.words.forEach((wd, j) => { g.save(); g.translate(lw + j * cell + cell / 2, top - 6); g.rotate(-Math.PI / 4); g.fillStyle = '#344054'; g.textAlign = 'left'; g.fillText(wd, 0, 0); g.restore(); });
    r.words.forEach((wd, i) => {
      g.fillStyle = i === TF.q ? '#4f46e5' : '#344054'; g.font = (i === TF.q ? 'bold ' : '') + '12px sans-serif'; g.textAlign = 'right'; g.fillText(wd, lw - 6, top + i * cell + cell / 2 + 4);
      for (let j = 0; j < T; j++) {
        const x = lw + j * cell, y = top + i * cell;
        if (j > i) { g.fillStyle = '#eef0f4'; g.fillRect(x, y, cell - 1, cell - 1); continue; }
        g.fillStyle = `rgb(${seq(att[i][j])})`; g.fillRect(x, y, cell - 1, cell - 1);
        if (att[i][j] >= 0.04) { g.fillStyle = att[i][j] > .5 ? '#fff' : '#1e1b4b'; g.font = '11px sans-serif'; g.textAlign = 'center'; g.fillText(Math.round(att[i][j] * 100), x + cell / 2, y + cell / 2 + 4); }
      }
    });
    g.strokeStyle = '#4f46e5'; g.lineWidth = 2.5; g.strokeRect(lw - 1, top + TF.q * cell - 1, T * cell + 1, cell + 1);
    g.save(); g.translate(10, top + T * cell / 2); g.rotate(-Math.PI / 2); g.fillStyle = '#667085'; g.font = '12px sans-serif'; g.textAlign = 'center'; g.fillText('word that is looking (query) →', 0, 0); g.restore();
    cv.onclick = e => { const rc = cv.getBoundingClientRect(), y = e.clientY - rc.top - top; if (y >= 0) { TF.q = clamp(Math.floor(y / cell), 0, T - 1); drawAtt(); } };
    drawArcs(att); drawQK();
  }
  function drawArcs(att) {
    const r = TF.tr, T = r.words.length, cv = $('#tf-arcs'), f = fit(cv, 215); if (!f) return;
    const { g, w, h } = f, sp = Math.min(96, (w - 30) / T), x0 = (w - sp * (T - 1)) / 2, base = h - 50, q = TF.q;
    for (let j = 0; j <= q; j++) {
      const a = att[q][j]; if (j === q && T > 1 && a < 0.02) continue; if (j === q) continue;
      const xa = x0 + q * sp, xb = x0 + j * sp, mid = (xa + xb) / 2, ht = 18 + Math.abs(xa - xb) * 0.42;
      g.strokeStyle = `rgba(79,70,229,${0.18 + 0.8 * a})`; g.lineWidth = 1 + 16 * a; g.lineCap = 'round'; g.beginPath(); g.moveTo(xa, base); g.quadraticCurveTo(mid, base - ht * 1.6, xb, base); g.stroke();
      if (a > 0.08) { g.fillStyle = '#312e81'; g.font = 'bold 12px sans-serif'; g.textAlign = 'center'; g.fillText(Math.round(a * 100) + '%', mid, base - ht * 0.8 - 4); }
    }
    r.words.forEach((wd, i) => { const cat = wd === '<s>' ? 'special' : wcat(wd); g.fillStyle = i === q ? '#4f46e5' : (GCOL[cat] || '#999'); g.beginPath(); g.arc(x0 + i * sp, base, i === q ? 7 : 5, 0, 7); g.fill(); g.fillStyle = i === q ? '#312e81' : '#344054'; g.font = (i === q ? 'bold ' : '') + '12px sans-serif'; g.textAlign = 'center'; g.fillText(wd, x0 + i * sp, base + 20); });
    const selfA = att[q][q]; if (selfA > 0.02) { g.fillStyle = '#6b7280'; g.font = '11px sans-serif'; g.fillText(`(looks at itself: ${Math.round(selfA * 100)}%)`, x0 + q * sp, base + 38); }
  }
  function drawQK() {
    const r = TF.tr, q = TF.q, Ly = r.layers[TF.layer], att = Ly.att[TF.head][q], sc = Ly.scores[TF.head][q];
    const order = att.map((a, j) => [a, j]).slice(0, q + 1).sort((a, b) => b[0] - a[0]);
    $('#tf-qk').innerHTML = `<table class="qk"><tr><th>earlier word (key)</th><th style="text-align:right">raw score<br>Q·K ÷ √d</th><th>attention after softmax</th></tr>` +
      Array.from({ length: q + 1 }, (_, j) => `<tr><td><b>${esc(r.words[j])}</b></td><td class="num">${n2(sc[j])}</td><td><div style="display:flex;gap:8px;align-items:center"><div class="bar" style="flex:1"><i style="width:${att[j] * 100}%;background:#6366f1"></i></div><b style="width:42px">${pct(att[j])}</b></div></td></tr>`).join('') + '</table>';
    const tops = Ly.att.map((a, h) => { const row = a[q], m = Math.max(...row.slice(0, q + 1)), j = row.indexOf(m); return `Head ${h + 1} → <b>${esc(r.words[j])}</b> (${pct(m)})`; }).join(' &nbsp;·&nbsp; ');
    $('#tf-narr').innerHTML = `<b>"${esc(r.words[q])}"</b> (word #${q}) is looking back. The strongest links: <b>${esc(r.words[order[0][1]])}</b> ${pct(order[0][0])}${order[1] ? `, <b>${esc(r.words[order[1][1]])}</b> ${pct(order[1][0])}` : ''}.<div class="hint" style="margin-top:4px">${tops}</div>`;
  }
  function drawFFN() {
    const r = TF.tr, q = TF.q, Ly = r.layers[TF.layer], nm = Ly.norms, big = Math.max(nm.x[q], nm.attn[q], nm.ffn[q], 0.01), I = TF.info;
    const bar = (lab, v, c) => `<div class="pbar" style="grid-template-columns:230px 1fr 48px"><b style="text-align:left">${lab}</b><div class="bar"><i style="width:${v / big * 100}%;background:${c}"></i></div><span>${n2(v, 1)}</span></div>`;
    $('#tf-ffn').innerHTML = `For the word <b>"${esc(r.words[q])}"</b>:` + bar('size of the incoming word vector', nm.x[q], '#94a3b8') + bar('change added by attention', nm.attn[q], '#6366f1') + bar('change added by feed-forward', nm.ffn[q], '#f97316') +
      `<div class="hint" style="margin-top:6px">${Math.round(Ly.active[q] * 100)}% of the ${I.d_ff} feed-forward neurons "fired" (ReLU &gt; 0) for this word. Each layer only <i>nudges</i> the vector; the original information is kept by the residual connection.</div>`;
  }
  function drawOut() {
    const r = TF.tr, V = r.vocab, T = +$('#tf-temp').value; $('#tf-tempv').textContent = n2(T);
    const last = r.words[r.words.length - 1];
    if (last === '.') { $('#tf-obars').innerHTML = ''; $('#tf-oend').innerHTML = '<div class="out-ended">The sentence ended with a full stop — nothing more to predict. Use <b>Undo word</b> or <b>Clear</b> to try another start.</div>'; return; }
    $('#tf-oend').innerHTML = '';
    const z = r.logits.map((v, i) => (i < 2 ? -1e9 : v / (T)));
    const m = Math.max(...z), e = z.map(v => Math.exp(v - m)), s = e.reduce((a, b) => a + b, 0), p = e.map(v => v / s);
    const top = p.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0]).slice(0, 8);
    $('#tf-obars').innerHTML = `<div class="hint" style="margin-bottom:4px">After <b>“${esc(r.words.slice(1).join(' ') || '(start)')}”</b> the next word is…</div>` + top.map(([v, i], k) => `<div class="pbar click ${k === 0 ? 'top' : ''}" data-w="${esc(V[i])}"><b>${esc(V[i])}</b><div class="bar"><i style="width:${v * 100}%"></i></div><span>${pct(v)}</span></div>`).join('');
    $$('#tf-obars .pbar').forEach(b => b.onclick = () => addWord(b.dataset.w));
  }
  async function generate() {
    if (TF.gen) return; if (!TF.words.length) { $('#tf-genmsg').textContent = 'Start with at least one word.'; return; }
    const r = await api('generate', { words: TF.words, temperature: $('#tf-greedy').checked ? 0 : +$('#tf-temp').value, max_new: 10, seed: Math.floor(Math.random() * 1e6) });
    if (r.error) { $('#tf-genmsg').textContent = r.error; return; }
    TF.gen = true; $('#tf-gen').style.display = 'none'; $('#tf-gstop').style.display = ''; $('#tf-genmsg').textContent = 'Writing… each new word is fed back in.';
    for (const st of r.steps) { await sleep(750); if (!TF.gen) break; TF.words.push(st.word); syncPrompt(); await predictNow(); }
    TF.gen = false; $('#tf-gen').style.display = ''; $('#tf-gstop').style.display = 'none'; $('#tf-genmsg').textContent = '';
  }

  /* ====================== wiring ====================== */
  function walkHTML(blocks) {
    return blocks.map(b => `<details class="cb"${b.open ? ' open' : ''}><summary>${b.title}</summary><p class="cintro">${b.intro}</p><table class="ct">${b.rows.map(([c, w]) => `<tr><td><code>${esc(c)}</code></td><td>${w}</td></tr>`).join('')}</table></details>`).join('');
  }
  async function init() {
    const C = window.TFC;
    $('#tf-learn-body').innerHTML = `${C.before}<div class="card"><h2>The code, line by line (plain English)</h2>
      <p class="lead">Everything lives in <code>transformer.py</code>. Left: the real code. Right: what it does. Click a heading to expand or collapse.</p>
      <div class="note"><b>Cheat-sheet:</b> <code>X</code> the word vectors (one row per word) · <code>@</code> multiply-and-add · <code>q, k, v</code> query / key / value · <code>att</code> attention percentages · <code>B, T, d</code> = sentences, words, numbers per word · <code>reshape / transpose</code> only re-arrange numbers.</div>
      ${walkHTML(C.walk)}</div>${C.after}`;
    TF.info = await api('info'); drawVocab();
    ['tf-steps', 'tf-lr', 'tf-bs', 'tf-dl'].forEach(i => $('#' + i).oninput = sliderLabels); sliderLabels();
    $('#tf-sent').onchange = drawSentence;
    $('#tf-rand').onclick = () => { const s = $('#tf-sent'); s.selectedIndex = Math.floor(Math.random() * s.options.length); drawSentence(); };
    $('#tf-go').onclick = () => startTrain(false); $('#tf-fresh').onclick = () => startTrain(true); $('#tf-stop').onclick = () => api('stop');
    $('#tf-snap').oninput = e => { TF.snap = +e.target.value; drawSnap(); };
    $('#tf-prompt').oninput = e => { if (TF.gen) return; TF.words = parsePrompt(e.target.value); clearTimeout(pdeb); pdeb = setTimeout(predictNow, 300); };
    $('#tf-undo').onclick = () => { if (TF.gen) return; TF.words.pop(); syncPrompt(); predictNow(); };
    $('#tf-clear').onclick = () => { TF.gen = false; TF.words = []; syncPrompt(); predictNow(); };
    $('#tf-temp').oninput = () => TF.tr && drawOut();
    $('#tf-gen').onclick = generate; $('#tf-gstop').onclick = () => { TF.gen = false; };
    window.addEventListener('resize', () => { clearTimeout(window.__tfr); window.__tfr = setTimeout(redraw, 150); });
    poll();
  }
  function redraw() {
    if (!TF.info) return;
    if ($('#p-tf-train').classList.contains('on')) drawTrain();
    if ($('#p-tf-predict').classList.contains('on')) predictNow(true);
  }

  (window.MLTopics = window.MLTopics || []).push({
    key: 'transformer', label: '✨ Transformer', sub: 'Deep Learning · predict the next word',
    head: ['✨ How a Transformer Predicts the Next Word', 'A tiny GPT-style model: tokens, attention and next-word probabilities — built from scratch'],
    tabs: [['tf-data', '1', 'Data & tokens'], ['tf-train', '2', 'Train'], ['tf-predict', '3', 'Inside a prediction'], ['tf-learn', '4', 'Learn: theory & code']],
    html, init, redraw,
  });
})();
