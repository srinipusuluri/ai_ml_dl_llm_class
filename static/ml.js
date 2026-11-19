/* Topic selector + Linear Regression + Logistic Regression lessons.
   All learning is done in Python (regression.py) through /api/reg/*;
   this file draws the pictures and replays the training history. */
(function () {
  'use strict';
  const $ = s => document.querySelector(s);
  const $$ = s => [...document.querySelectorAll(s)];
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const sig = z => 1 / (1 + Math.exp(-clamp(z, -60, 60)));
  const n2 = (v, d = 2) => { const s = Number(v).toFixed(d); return /^-0\.?0*$/.test(s) ? s.slice(1) : s; };
  const sgnTxt = (v, d = 2) => (v < 0 ? '− ' : '+ ') + n2(Math.abs(v), d);
  const esc = s => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  const mean = a => a.reduce((s, v) => s + v, 0) / (a.length || 1);
  async function api(path, body) {
    const r = await fetch(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
    return r.json();
  }
  const COL = { c0: '#2563eb', c1: '#f97316', line: '#4f46e5', best: '#16a34a', bad: '#dc2626', grid: '#e8ebf2', txt: '#667085' };
  const mixRGB = (a, b, t) => { t = clamp(t, 0, 1); return a.map((v, i) => Math.round(v + (b[i] - v) * t)); };

  /* ====================== plotting helpers ====================== */
  class Plot {
    constructor(el, o = {}) {
      this.cv = typeof el === 'string' ? $(el) : el;
      this.o = Object.assign({ xr: [0, 10], yr: [0, 10], xl: '', yl: '', pad: [50, 14, 14, 40] }, o);
    }
    frame() {
      const cv = this.cv, dpr = window.devicePixelRatio || 1, W = cv.clientWidth, H = cv.clientHeight;
      if (!W || !H) return null;
      cv.width = W * dpr; cv.height = H * dpr;
      const g = cv.getContext('2d'); g.setTransform(dpr, 0, 0, dpr, 0, 0);
      this.g = g; this.W = W; this.H = H;
      const [l, r, t, b] = this.o.pad; this.l = l; this.t = t; this.pw = W - l - r; this.ph = H - t - b;
      g.clearRect(0, 0, W, H); g.font = '11px -apple-system,sans-serif'; g.lineWidth = 1;
      const tk = (a, n = 5) => Array.from({ length: n + 1 }, (_, i) => a[0] + (a[1] - a[0]) * i / n);
      const xt = this.o.xticks || tk(this.o.xr), yt = this.o.yticks || tk(this.o.yr);
      g.strokeStyle = COL.grid; g.fillStyle = COL.txt;
      g.textAlign = 'center'; xt.forEach(v => { const x = this.X(v); g.beginPath(); g.moveTo(x, t); g.lineTo(x, t + this.ph); g.stroke(); g.fillText(+v.toFixed(2), x, t + this.ph + 14); });
      g.textAlign = 'right'; yt.forEach(v => { const y = this.Y(v); g.beginPath(); g.moveTo(l, y); g.lineTo(l + this.pw, y); g.stroke(); g.fillText(+v.toFixed(2), l - 6, y + 4); });
      g.fillStyle = '#344054'; g.font = '12px -apple-system,sans-serif'; g.textAlign = 'center';
      g.fillText(this.o.xl, l + this.pw / 2, H - 6);
      g.save(); g.translate(13, t + this.ph / 2); g.rotate(-Math.PI / 2); g.fillText(this.o.yl, 0, 0); g.restore();
      g.strokeStyle = '#cbd2e0'; g.strokeRect(l, t, this.pw, this.ph);
      return g;
    }
    X(x) { const [a, b] = this.o.xr; return this.l + this.pw * (x - a) / (b - a); }
    Y(y) { const [a, b] = this.o.yr; return this.t + this.ph * (1 - (y - a) / (b - a)); }
    ix(px) { const [a, b] = this.o.xr; return a + (px - this.l) / this.pw * (b - a); }
    iy(py) { const [a, b] = this.o.yr; return a + (1 - (py - this.t) / this.ph) * (b - a); }
    clip() { this.g.save(); this.g.beginPath(); this.g.rect(this.l, this.t, this.pw, this.ph); this.g.clip(); }
    unclip() { this.g.restore(); }
    seg(x1, y1, x2, y2, color, w = 2, dash) {
      const g = this.g; g.save(); g.strokeStyle = color; g.lineWidth = w; g.setLineDash(dash || []);
      g.beginPath(); g.moveTo(this.X(x1), this.Y(y1)); g.lineTo(this.X(x2), this.Y(y2)); g.stroke(); g.restore();
    }
    dot(x, y, r, fill, stroke = '#fff', sw = 1.5) {
      const g = this.g; g.beginPath(); g.arc(this.X(x), this.Y(y), r, 0, 7); g.fillStyle = fill; g.fill();
      g.lineWidth = sw; g.strokeStyle = stroke; g.stroke();
    }
    text(txt, x, y, color = '#344054', align = 'left', font = '12px -apple-system,sans-serif') {
      const g = this.g; g.fillStyle = color; g.font = font; g.textAlign = align; g.fillText(txt, this.X(x), this.Y(y));
    }
    note(txt) { const g = this.g; g.fillStyle = '#98a2b3'; g.font = '14px -apple-system,sans-serif'; g.textAlign = 'center'; g.fillText(txt, this.l + this.pw / 2, this.t + this.ph / 2); }
    pointer(e) { const r = this.cv.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; }
  }

  function lineChart(id, series, o) {
    const P = new Plot(id, { xr: [0, Math.max(1, o.xmax)], yr: [o.ymin || 0, o.ymax], xl: o.xl || 'step', yl: o.yl || '', pad: [50, 10, 10, 34] });
    const g = P.frame(); if (!g) return;
    P.clip();
    series.forEach(s => {
      g.strokeStyle = s.color; g.lineWidth = 2.2; g.beginPath();
      s.ys.forEach((y, i) => { const px = P.X(i), py = P.Y(y); i ? g.lineTo(px, py) : g.moveTo(px, py); }); g.stroke();
      if (s.mark != null && s.ys[s.mark] !== undefined) P.dot(s.mark, s.ys[s.mark], 5, s.color);
    });
    P.unclip();
  }

  // viridis-like ramp: t=0 (low loss) bright yellow ... t=1 (high loss) deep purple
  const RAMP = [[253, 231, 37], [94, 201, 98], [33, 145, 140], [59, 82, 139], [68, 1, 84]];
  function ramp(t) { t = clamp(t, 0, 1) * (RAMP.length - 1); const i = Math.min(RAMP.length - 2, Math.floor(t)); return mixRGB(RAMP[i], RAMP[i + 1], t - i); }

  function drawSurface(P, grid, wr, br, o) {
    P.o.xr = wr; P.o.yr = br;
    const g = P.frame(); if (!g) return;
    if (grid) {
      const n = grid.length, flat = grid.flat(), sorted = [...flat].sort((a, b) => a - b);
      const lo = sorted[0], hi = Math.max(lo + 1e-6, sorted[Math.floor(sorted.length * 0.85)]);
      const off = document.createElement('canvas'); off.width = off.height = n;
      const octx = off.getContext('2d'), img = octx.createImageData(n, n);
      for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) {
        let t = Math.log1p(grid[r][c] - lo) / Math.log1p(hi - lo); t = Math.floor(clamp(t, 0, 1) * 14) / 14;   // 14 colour bands = contour feel
        const col = ramp(t), o4 = ((n - 1 - r) * n + c) * 4;
        img.data[o4] = col[0]; img.data[o4 + 1] = col[1]; img.data[o4 + 2] = col[2]; img.data[o4 + 3] = 255;
      }
      octx.putImageData(img, 0, 0); g.imageSmoothingEnabled = true;
      g.drawImage(off, P.l, P.t, P.pw, P.ph);
    } else P.note('add points to see the landscape');
    P.clip();
    if (o.path && o.path.length) {
      g.strokeStyle = '#ef4444'; g.lineWidth = 2; g.beginPath();
      o.path.forEach(([w, b], i) => { const x = P.X(w), y = P.Y(b); i ? g.lineTo(x, y) : g.moveTo(x, y); }); g.stroke();
      o.path.forEach(([w, b], i) => { if (i % Math.max(1, Math.ceil(o.path.length / 25)) === 0) P.dot(w, b, 2.5, '#fff', '#ef4444', 1); });
    }
    if (o.start) P.dot(o.start[0], o.start[1], 5, '#fff', '#111', 2);
    if (o.best) { g.fillStyle = '#fff'; g.strokeStyle = '#111'; g.lineWidth = 1.5; g.font = '20px sans-serif'; g.textAlign = 'center'; g.strokeText('★', P.X(o.best[0]), P.Y(o.best[1]) + 7); g.fillText('★', P.X(o.best[0]), P.Y(o.best[1]) + 7); }
    if (o.cur) P.dot(o.cur[0], o.cur[1], 7, '#ef4444', '#fff', 2.5);
    P.unclip();
  }

  /* ====================== markup ====================== */
  const TABS = {
    linear: [['lin-data', '1', 'Data'], ['lin-fit', '2', 'Fit the line'], ['lin-predict', '3', 'Predict'], ['lin-learn', '4', 'Learn: theory & code']],
    logistic: [['lg-data', '1', 'Data'], ['lg-fit', '2', 'Train'], ['lg-predict', '3', 'Predict'], ['lg-learn', '4', 'Learn: theory & code']],
  };
  const EXTRA = window.MLTopics || [];     // extra topics (e.g. Transformer) register themselves here
  const HEADS = {
    linear: ['📈 How a Computer Learns a Line', 'Linear Regression — predict a number, and watch gradient descent learn it'],
    logistic: ['🔀 How a Computer Learns Yes or No', 'Logistic Regression — predict a probability and draw a decision boundary'],
  };

  EXTRA.forEach(t => { TABS[t.key] = t.tabs; HEADS[t.key] = t.head; });
  const slider = (id, label, min, max, step, val, extra = '') =>
    `<label class="ctl">${label} <b id="${id}v"></b><input id="${id}" type="range" min="${min}" max="${max}" step="${step}" value="${val}" ${extra}></label>`;

  function trainControls(p, lrs) {
    return `
      ${slider(p + '-lr', 'Learning rate <small>(step size)</small>', 0, lrs - 1, 1, 3)}
      ${slider(p + '-steps', 'Number of steps', 10, 300, 10, 100)}
      <label class="cb2"><input type="checkbox" id="${p}-norm" checked><span><b>Scale the inputs first</b><br><small style="color:var(--muted)">Makes the landscape round, so learning is fast. Untick it and compare!</small></span></label>
      <div style="display:flex;gap:8px;flex-wrap:wrap;margin:8px 0">
        <button class="btn" id="${p}-train">🚀 Learn!</button>
        <button class="btn sec" id="${p}-play">▶ Play</button>
        <button class="btn sec" id="${p}-stepbtn">Step ▸</button></div>
      <label class="ctl">Replay: step <b id="${p}-scrubv">0</b><input id="${p}-scrub" type="range" min="0" max="0" value="0"></label>
      <div class="msg" id="${p}-msg"></div>`;
  }

  function linearHTML() {
    return `
<section class="ptab" id="p-lin-data">
  <div class="card">
    <h2>Step 1 — The data: predicting a number</h2>
    <p class="lead">Each dot is one example: an <b>input x</b> (what we know) and the <b>answer y</b> (what we want to predict). Pick a data set — or draw your own!</p>
    <div class="setrow" id="lin-sets"></div>
    <div class="row" style="margin-top:12px">
      <div style="flex:2 1 460px"><canvas id="lin-d" class="mlplot" style="height:400px;cursor:crosshair"></canvas>
        <div class="hint">👆 Click empty space to <b>add</b> a point. Click an existing point to <b>remove</b> it.</div></div>
      <div style="flex:1 1 240px"><h3>The same data as a table</h3><div id="lin-table"></div><div class="note" id="lin-setnote"></div></div>
    </div>
  </div>
  <div class="card">
    <h2>The goal</h2>
    <p class="lead" style="margin:0">Find a straight line <b>y = w × x + b</b> that passes as close as possible to all the dots. The computer must discover the best two numbers <b>w</b> (slope) and <b>b</b> (starting height). On to <b>Step 2 — Fit the line</b>.</p>
  </div>
</section>

<section class="ptab" id="p-lin-fit">
  <div class="card">
    <h2>Step 2 — Fit the line</h2>
    <p class="lead">The best line makes the <b>total error</b> as small as possible. First try it by hand, then let the computer learn it.</p>
    <div class="row">
      <div style="flex:1.25 1 440px"><canvas id="lin-fit" class="mlplot" style="height:380px"></canvas><div class="statbar" id="lin-stats"></div></div>
      <div style="flex:1 1 340px"><h3>The loss landscape <small style="font-weight:400;color:var(--muted)">— every possible line is one spot on this map</small></h3>
        <canvas id="lin-surf" class="mlplot" style="height:380px;cursor:crosshair"></canvas>
        <div class="hint"><span class="dot" style="background:#fde725"></span>low error &nbsp;<span class="dot" style="background:#440154"></span>high error &nbsp;★ best line &nbsp;<span class="dot" style="background:#ef4444"></span>you / the learner. <b>Click the map</b> to jump to that line.</div></div>
    </div>
  </div>
  <div class="row">
    <div class="card grow">
      <h3>🎛 1. Be the algorithm</h3>
      <p class="lead" style="margin-bottom:8px">Drag the sliders and get the <b>error</b> as low as you can.</p>
      ${slider('lin-w', 'w — slope', -2, 2, 0.01, 0)}
      ${slider('lin-b', 'b — intercept', -4, 14, 0.05, 5)}
      <label class="cb2"><input type="checkbox" id="lin-sq" checked><span>Show the <b>squared errors</b> as red squares (their total area = the loss)</span></label>
      <label class="cb2"><input type="checkbox" id="lin-best"><span>Show the <b>exact best line</b> (green dashed — calculated by maths)</span></label>
      <div style="display:flex;gap:8px;margin-top:8px"><button class="btn sec" id="lin-rand">🎲 Random start</button><button class="btn sec" id="lin-reset">↺ Flat line</button></div>
    </div>
    <div class="card grow">
      <h3>🤖 2. Let the computer learn (gradient descent)</h3>
      <p class="lead" style="margin-bottom:8px">It starts from your slider position and walks downhill on the map.</p>
      ${trainControls('lin', 8)}
    </div>
    <div class="card grow"><h3>Loss going down 📉</h3><canvas id="lin-loss" class="mlplot" style="height:200px"></canvas>
      <div class="note" style="font-size:12.5px"><b>Try this:</b> learning rate <b>1.1</b> → it explodes. Untick <i>Scale the inputs</i> → slow and zig-zaggy.</div></div>
  </div>
</section>

<section class="ptab" id="p-lin-predict">
  <div class="card">
    <h2>Step 3 — Predict</h2>
    <p class="lead">Use the line from Step 2 on a <b>new</b> input. Prediction = just plug x into <code>y = w × x + b</code>.</p>
    <div class="row">
      <div style="flex:1.4 1 440px"><canvas id="lin-pred" class="mlplot" style="height:380px;cursor:crosshair"></canvas><div class="hint">Drag the slider — or click the plot — to choose x.</div></div>
      <div style="flex:1 1 300px">
        ${slider('lin-px', 'Choose an input x', 0, 10, 0.1, 6)}
        <div class="eqn" id="lin-calc" style="font-size:19px"></div>
        <div id="lin-predtext"></div>
        <div class="note" id="lin-predsrc"></div>
      </div>
    </div>
  </div>
</section>

<section class="ptab" id="p-lin-learn"><div id="lin-learn-body"></div></section>`;
  }

  function logisticHTML() {
    return `
<section class="ptab" id="p-lg-data">
  <div class="card">
    <h2>Step 1 — The data: predicting a category</h2>
    <p class="lead">Each dot belongs to one of <b>two classes</b>. Given a new example, which class is it? Pick a data set — or draw your own!</p>
    <div class="setrow"><span class="tl">1 feature</span><span id="lg-sets1" style="display:contents"></span></div>
    <div class="setrow"><span class="tl">2 features</span><span id="lg-sets2" style="display:contents"></span></div>
    <div class="row" style="margin-top:12px">
      <div style="flex:2 1 460px"><canvas id="lg-d" class="mlplot" style="height:400px;cursor:crosshair"></canvas>
        <div class="hint" id="lg-dhint"></div>
        <div style="margin-top:6px;font-size:14px">When you click, add: <label style="margin:0 10px;cursor:pointer"><input type="radio" name="lg-addc" value="0"> <span class="dot" style="background:${COL.c0}"></span><span id="lg-n0">class 0</span></label><label style="cursor:pointer"><input type="radio" name="lg-addc" value="1" checked> <span class="dot" style="background:${COL.c1}"></span><span id="lg-n1">class 1</span></label></div></div>
      <div style="flex:1 1 240px"><h3>The same data as a table</h3><div id="lg-table"></div><div class="note" id="lg-setnote"></div></div>
    </div>
  </div>
  <div class="card"><h2>The goal</h2>
    <p class="lead" style="margin:0">Learn a rule that outputs the <b>probability</b> of class 1, and a <b>decision boundary</b> where the answer flips. On to <b>Step 2 — Train</b>.</p></div>
</section>

<section class="ptab" id="p-lg-fit">
  <div class="card">
    <h2>Step 2 — Train the classifier</h2>
    <p class="lead">The model turns a score into a probability. The <b>decision boundary</b> is where the probability is 50%. Move it by hand, then let the computer learn it.</p>
    <div class="row">
      <div style="flex:1.25 1 440px"><canvas id="lg-fit" class="mlplot" style="height:400px"></canvas><div class="statbar" id="lg-stats"></div></div>
      <div style="flex:1 1 340px" id="lg-surfbox"><h3>The loss landscape <small style="font-weight:400;color:var(--muted)">— every possible curve is one spot</small></h3>
        <canvas id="lg-surf" class="mlplot" style="height:400px;cursor:crosshair"></canvas>
        <div class="hint"><span class="dot" style="background:#fde725"></span>low loss &nbsp;<span class="dot" style="background:#440154"></span>high loss &nbsp;<span class="dot" style="background:#ef4444"></span>you / the learner. Click the map to jump there.</div></div>
      <div style="flex:1 1 340px;display:none" id="lg-nosurf"><div class="note"><b>Two features → three numbers to learn</b> (w₁, w₂ and b). A map needs two axes, so we can't draw this landscape — but gradient descent works exactly the same way. Watch the boundary move instead!</div></div>
    </div>
  </div>
  <div class="row">
    <div class="card grow">
      <h3>🎛 1. Be the algorithm</h3>
      <p class="lead" style="margin-bottom:8px">Move the boundary to get the <b>loss</b> down and the <b>accuracy</b> up.</p>
      ${slider('lg-w1', 'w₁', -2, 6, 0.05, 0)}
      <div id="lg-w2row">${slider('lg-w2', 'w₂', -6, 6, 0.05, 0)}</div>
      ${slider('lg-b', 'b — bias', -30, 10, 0.1, 0)}
      <label class="cb2"><input type="checkbox" id="lg-errs" checked><span>Show each point's <b>error</b> (dashed lines)</span></label>
      <label class="cb2" id="lg-linrow"><input type="checkbox" id="lg-lin"><span>Show a <b>linear-regression line</b> (see why it's the wrong tool)</span></label>
      <div style="display:flex;gap:8px;margin-top:8px"><button class="btn sec" id="lg-rand">🎲 Random start</button><button class="btn sec" id="lg-reset">↺ Reset</button></div>
    </div>
    <div class="card grow">
      <h3>🤖 2. Let the computer learn</h3>
      <p class="lead" style="margin-bottom:8px">Gradient descent starts from your sliders.</p>
      ${trainControls('lg', 8)}
    </div>
    <div class="card grow">
      <h3>Loss 📉 and accuracy 📈</h3>
      <canvas id="lg-lossc" class="mlplot" style="height:120px"></canvas>
      <canvas id="lg-accc" class="mlplot" style="height:120px;margin-top:8px"></canvas>
    </div>
  </div>
  <div class="card">
    <h2>How good are the decisions?</h2>
    <div class="row" style="align-items:center">
      <div style="flex:0 0 300px"><div id="lg-cm"></div></div>
      <div style="flex:1 1 320px">
        ${slider('lg-thr', 'Decision threshold — say "class 1" when p ≥', 5, 95, 5, 50)}
        <div id="lg-cmtext" style="font-size:14px"></div>
        <div class="note" style="font-size:13px"><b>Trade-off:</b> lower the threshold → fewer <i>misses</i> but more <i>false alarms</i>. The boundary moves with it!</div>
      </div>
    </div>
  </div>
</section>

<section class="ptab" id="p-lg-predict">
  <div class="card">
    <h2>Step 3 — Predict a new example</h2>
    <p class="lead">Use the trained model on something it has not seen. Three steps: <b>score → sigmoid → decide</b>.</p>
    <div class="row">
      <div style="flex:1.4 1 440px"><canvas id="lg-pred" class="mlplot" style="height:400px;cursor:crosshair"></canvas><div class="hint">Click the plot (or use the sliders) to place a test point ⭐.</div></div>
      <div style="flex:1 1 300px">
        ${slider('lg-t1', 'x₁', 0, 10, 0.1, 5)}
        <div id="lg-t2row">${slider('lg-t2', 'x₂', 0, 10, 0.1, 5)}</div>
        <div class="eqn" id="lg-calc" style="font-size:17px;text-align:left;line-height:1.7"></div>
        <div class="gauge" id="lg-gauge"><i style="left:50%"></i></div>
        <div id="lg-predtext" style="font-size:15px"></div>
        <div class="note" id="lg-predsrc"></div>
      </div>
    </div>
  </div>
</section>

<section class="ptab" id="p-lg-learn"><div id="lg-learn-body"></div></section>`;
  }

  /* ====================== topic switching ====================== */
  const lastTab = {};
  let origHead = null;
  function setTopic(t) {
    document.body.dataset.topic = t;
    $$('#topicbar button').forEach(b => b.classList.toggle('on', b.dataset.topic === t));
    const h1 = $('header h1'), sub = $('header .sub');
    if (!origHead) origHead = [h1.textContent, sub.textContent, document.title];
    if (t === 'cnn') { h1.textContent = origHead[0]; sub.textContent = origHead[1]; document.title = origHead[2]; }
    else { h1.textContent = HEADS[t][0]; sub.textContent = HEADS[t][1]; document.title = HEADS[t][0].replace(/^\S+\s/, ''); }
    try { history.replaceState(null, '', '#' + t); } catch (e) { /* ignore */ }
    $$('.ptab').forEach(s => s.classList.remove('on'));
    if (t !== 'cnn') showPtab(lastTab[t] || TABS[t][0][0]);
    window.scrollTo(0, 0);
  }
  function showPtab(id) {
    const topic = Object.keys(TABS).find(t => TABS[t].some(x => x[0] === id));
    lastTab[topic] = id;
    $$('.ptab').forEach(s => s.classList.toggle('on', s.id === 'p-' + id));
    $$('#nav-' + topic + ' button').forEach(b => b.classList.toggle('on', b.dataset.pt === id));
    redrawAll();
  }
  function redrawAll() { try { linDrawAll(); lgDrawAll(); sigDraw(); EXTRA.forEach(t => t.redraw && t.redraw()); } catch (e) { console.error(e); } }

  /* ====================== LINEAR REGRESSION ====================== */
  const LIN_SETS = {
    study: { label: '📚 Study time → score', x: 'Hours studied', y: 'Quiz score (out of 10)', note: 'More study, higher score: a <b>positive slope</b>.' },
    car: { label: '🚗 Car age → price', x: 'Car age (years)', y: 'Price (thousand $)', note: 'Older cars cost less: a <b>negative slope</b>.' },
    plant: { label: '🌱 Sunshine → growth', x: 'Hours of sunshine per day', y: 'Growth (cm per week)', note: 'A gentler positive slope.' },
    noisy: { label: '🌫️ Very noisy', x: 'x', y: 'y', note: 'Lots of scatter. The line still finds the trend, but R² is low.' },
    outliers: { label: '⚠️ With outliers', x: 'Hours studied', y: 'Quiz score (out of 10)', note: 'Two students studied a lot but scored low. See how they tilt the line!' },
    empty: { label: '✏️ Draw my own', x: 'x', y: 'y', note: 'Click on the plot to add your own points.' },
  };
  const LIN_LR = [0.001, 0.01, 0.05, 0.1, 0.3, 0.5, 0.9, 1.1];
  const LWR = [-2, 2], LBR = [-4, 14];
  const LIN = { name: 'study', X: [], y: [], w: 0, b: 5, start: { w: 0, b: 5 }, hist: null, diverged: false, idx: 0, best: null, grid: null, timer: null, px: 6, pred: null };
  const linInfo = () => LIN_SETS[LIN.name];
  const linXs = () => LIN.X.map(r => r[0]);

  async function linLoad(name) {
    LIN.name = name; linStop(); LIN.hist = null; LIN.diverged = false; LIN.idx = 0;
    $$('#lin-sets .chip2').forEach(c => c.classList.toggle('on', c.dataset.k === name));
    if (name === 'empty') { LIN.X = []; LIN.y = []; }
    else { const d = await api('/api/reg/dataset', { kind: 'linear', name, seed: 1 }); LIN.X = d.X; LIN.y = d.y; }
    await linRefresh();
  }
  async function linRefresh() {
    if (LIN.X.length >= 2) {
      const [b, s] = await Promise.all([api('/api/reg/best', { X: LIN.X, y: LIN.y }), api('/api/reg/surface', { kind: 'linear', X: LIN.X, y: LIN.y, wr: LWR, br: LBR })]);
      LIN.best = b.error ? null : b; LIN.grid = s.grid || null;
    } else { LIN.best = null; LIN.grid = null; }
    linDrawAll();
  }
  function linMetrics(w, b) {
    const n = LIN.X.length; if (n < 2) return null;
    const my = mean(LIN.y); let se = 0, st = 0;
    LIN.X.forEach((r, i) => { se += (w * r[0] + b - LIN.y[i]) ** 2; st += (LIN.y[i] - my) ** 2; });
    return { mse: se / n, r2: st > 0 ? 1 - se / st : 0 };
  }
  function linSync() {
    $('#lin-w').value = LIN.w; $('#lin-wv').textContent = n2(LIN.w);
    $('#lin-b').value = LIN.b; $('#lin-bv').textContent = n2(LIN.b);
  }
  function linSet(w, b, user) {
    LIN.w = w; LIN.b = b;
    if (user) { LIN.start = { w, b }; linStop(); }
    linSync(); linDrawAll();
  }
  function linStop() { if (LIN.timer) { clearInterval(LIN.timer); LIN.timer = null; } const p = $('#lin-play'); if (p) p.textContent = '▶ Play'; }
  function linApply() {
    const h = LIN.hist[LIN.idx]; LIN.w = h.w[0]; LIN.b = h.b;
    $('#lin-scrub').value = LIN.idx; $('#lin-scrubv').textContent = LIN.idx; linSync(); linDrawAll();
  }
  function linPlay() {
    if (!LIN.hist) return; linStop();
    const last = LIN.hist.length - 1; if (LIN.idx >= last) LIN.idx = 0;
    const stride = Math.max(1, Math.ceil(last / 80)); $('#lin-play').textContent = '⏸ Pause';
    LIN.timer = setInterval(() => { LIN.idx = Math.min(last, LIN.idx + stride); linApply(); if (LIN.idx >= last) linStop(); }, 45);
  }
  async function linTrain() {
    const msg = $('#lin-msg');
    if (LIN.X.length < 2) { msg.className = 'msg bad'; msg.textContent = 'Add at least 2 points first (Step 1).'; return; }
    linStop();
    const r = await api('/api/reg/train', { kind: 'linear', X: LIN.X, y: LIN.y, lr: LIN_LR[+$('#lin-lr').value], steps: +$('#lin-steps').value, w0: [LIN.start.w], b0: LIN.start.b, normalize: $('#lin-norm').checked });
    if (r.error) { msg.className = 'msg bad'; msg.textContent = r.error; return; }
    LIN.hist = r.history; LIN.diverged = r.diverged; LIN.idx = 0; $('#lin-scrub').max = LIN.hist.length - 1;
    const f = LIN.hist[LIN.hist.length - 1];
    if (r.diverged) { msg.className = 'msg bad'; msg.textContent = `💥 Exploded after ${LIN.hist.length} steps: the steps were too big, so each one overshot further. Lower the learning rate (or scale the inputs).`; }
    else if (LIN.best) { const gap = f.loss - LIN.best.mse; msg.className = 'msg ' + (gap < 0.02 ? 'good' : ''); msg.textContent = gap < 0.02 ? `✅ Learned w = ${n2(f.w[0])}, b = ${n2(f.b)} — matches the exact maths answer (w = ${n2(LIN.best.w[0])}, b = ${n2(LIN.best.b)}).` : `Learned w = ${n2(f.w[0])}, b = ${n2(f.b)}, but the best is w = ${n2(LIN.best.w[0])}, b = ${n2(LIN.best.b)} — not there yet. More steps or a bigger rate?`; }
    linPlay();
  }

  function linPoints(P) {
    LIN.X.forEach((r, i) => P.dot(r[0], LIN.y[i], 5.5, '#4f46e5'));
  }
  function linDrawData() {
    const P = LIN.pD || (LIN.pD = new Plot('#lin-d')), I = linInfo(); P.o.xl = I.x; P.o.yl = I.y;
    if (!P.frame()) return;
    linPoints(P); if (!LIN.X.length) P.note('Click here to add points');
    const rows = LIN.X.slice(0, 8).map((r, i) => `<tr><td>${n2(r[0])}</td><td>${n2(LIN.y[i])}</td></tr>`).join('');
    $('#lin-table').innerHTML = `<table class="dtable"><tr><th>x</th><th>y</th></tr>${rows}</table><div class="hint">${LIN.X.length} points${LIN.X.length > 8 ? ' (first 8 shown)' : ''}</div>`;
    $('#lin-setnote').innerHTML = `<b>${I.label}</b><br>${I.note}<br><small>x = ${I.x}<br>y = ${I.y}</small>`;
  }
  function linDrawFit() {
    const P = LIN.pF || (LIN.pF = new Plot('#lin-fit')), I = linInfo(); P.o.xl = I.x; P.o.yl = I.y;
    const g = P.frame(); if (!g) return;
    P.clip();
    if ($('#lin-sq').checked) LIN.X.forEach((r, i) => {
      const py = P.Y(LIN.y[i]), pl = P.Y(LIN.w * r[0] + LIN.b), s = Math.abs(py - pl), x = P.X(r[0]);
      g.fillStyle = 'rgba(220,38,38,.14)'; g.fillRect(x, Math.min(py, pl), s, s);
      g.strokeStyle = 'rgba(220,38,38,.55)'; g.lineWidth = 1; g.strokeRect(x, Math.min(py, pl), s, s);
    });
    if ($('#lin-best').checked && LIN.best) P.seg(0, LIN.best.b, 10, LIN.best.w[0] * 10 + LIN.best.b, COL.best, 2.5, [7, 5]);
    P.seg(0, LIN.b, 10, LIN.w * 10 + LIN.b, COL.line, 3.5);
    linPoints(P);
    P.unclip();
    if (!LIN.X.length) P.note('Add points in Step 1');
    const m = linMetrics(LIN.w, LIN.b), st = $('#lin-stats');
    if (!m) { st.textContent = 'Add at least 2 points in Step 1.'; return; }
    const close = LIN.best && m.mse <= LIN.best.mse * 1.05 + 0.01;
    st.innerHTML = `Line: <b>y = ${n2(LIN.w)} × x ${sgnTxt(LIN.b)}</b><br>Error (MSE): <b style="color:${close ? COL.best : COL.bad}">${n2(m.mse)}</b>${LIN.best ? ` <small>(best possible: ${n2(LIN.best.mse)})</small>` : ''} &nbsp;·&nbsp; R²: <b>${n2(m.r2)}</b> ${close ? '🎯 <b style="color:' + COL.best + '">excellent fit!</b>' : ''}`;
  }
  function linDrawSurf() {
    const P = LIN.pS || (LIN.pS = new Plot('#lin-surf', { xl: 'w (slope)', yl: 'b (intercept)', pad: [50, 12, 12, 40] }));
    drawSurface(P, LIN.grid, LWR, LBR, { path: LIN.hist && LIN.hist.map(h => [h.w[0], h.b]), start: [LIN.start.w, LIN.start.b], best: LIN.best && [LIN.best.w[0], LIN.best.b], cur: [LIN.w, LIN.b] });
  }
  function linDrawLoss() {
    const h = LIN.hist;
    if (!h) { const P = new Plot('#lin-loss', { xl: 'step', yl: 'loss', xr: [0, 1], yr: [0, 1], pad: [50, 10, 10, 34] }); if (P.frame()) P.note('press "Learn!"'); return; }
    const ys = h.map(s => s.loss), ymax = Math.max(0.5, Math.max(...ys.slice(0, Math.min(ys.length, 8))) * 1.1);
    lineChart('#lin-loss', [{ ys: ys.slice(0, LIN.idx + 1), color: COL.bad, mark: LIN.idx }], { xmax: $('#lin-steps') ? +$('#lin-steps').value : h.length - 1, ymax, xl: 'step', yl: 'loss (MSE)' });
  }
  function linDrawPredict() {
    const P = LIN.pP || (LIN.pP = new Plot('#lin-pred')), I = linInfo(); P.o.xl = I.x; P.o.yl = I.y;
    const g = P.frame(); if (!g) return;
    P.clip(); P.seg(0, LIN.b, 10, LIN.w * 10 + LIN.b, COL.line, 3);
    LIN.X.forEach((r, i) => P.dot(r[0], LIN.y[i], 4.5, 'rgba(79,70,229,.35)'));
    const x = LIN.px, y = LIN.w * x + LIN.b;
    P.seg(x, 0, x, y, '#111', 1.5, [5, 4]); P.seg(0, y, x, y, '#111', 1.5, [5, 4]);
    P.dot(x, y, 8, '#ef4444', '#fff', 2.5);
    P.unclip();
    P.text(`predicted y = ${n2(y)}`, Math.min(x + 0.2, 6.5), y + 0.7, '#b91c1c', 'left', 'bold 13px sans-serif');
  }
  async function linPredict() {
    LIN.px = +$('#lin-px').value; $('#lin-pxv').textContent = n2(LIN.px, 1);
    const r = await api('/api/reg/predict', { kind: 'linear', w: [LIN.w], b: LIN.b, X: [[LIN.px]] });
    const y = r.out[0], xs = linXs(), I = linInfo();
    $('#lin-calc').innerHTML = `y = ${n2(LIN.w)} × ${n2(LIN.px, 1)} ${sgnTxt(LIN.b)} = <span style="color:#b91c1c">${n2(y)}</span>`;
    const outside = xs.length && (LIN.px < Math.min(...xs) || LIN.px > Math.max(...xs));
    $('#lin-predtext').innerHTML = `For <b>${I.x} = ${n2(LIN.px, 1)}</b> the model predicts <b>${I.y} ≈ ${n2(y)}</b>.` + (outside ? `<div class="note warn" style="margin-top:8px">⚠️ This x is <b>outside</b> the range of the training data (${n2(Math.min(...xs), 1)}–${n2(Math.max(...xs), 1)}). Predictions out there are guesses — the line may not hold.</div>` : '');
    $('#lin-predsrc').innerHTML = LIN.hist ? 'Using the line learned in <b>Step 2</b>.' : 'Using the line from your sliders in Step 2 (not trained yet — press <b>Learn!</b> there).';
    linDrawPredict();
  }
  function linDrawAll() {
    if (!$('#p-lin-data')) return;
    linDrawData(); linDrawFit(); linDrawSurf(); linDrawLoss();
    if ($('#p-lin-predict').classList.contains('on')) linPredict();
  }
  function linInit() {
    const box = $('#lin-sets');
    Object.entries(LIN_SETS).forEach(([k, v]) => box.append(mk(k, v.label, () => linLoad(k))));
    const lr = $('#lin-lr'), st = $('#lin-steps');
    const lab = () => { $('#lin-lrv').textContent = LIN_LR[+lr.value]; $('#lin-stepsv').textContent = st.value; };
    lr.oninput = st.oninput = lab; lab();
    $('#lin-w').oninput = e => linSet(+e.target.value, LIN.b, true);
    $('#lin-b').oninput = e => linSet(LIN.w, +e.target.value, true);
    $('#lin-sq').onchange = $('#lin-best').onchange = linDrawFit;
    $('#lin-rand').onclick = () => linSet(+(Math.random() * 3 - 1.5).toFixed(2), +(Math.random() * 10).toFixed(1), true);
    $('#lin-reset').onclick = () => { LIN.hist = null; linSet(0, 5, true); };
    $('#lin-train').onclick = linTrain;
    $('#lin-play').onclick = () => (LIN.timer ? linStop() : linPlay());
    $('#lin-stepbtn').onclick = () => { if (!LIN.hist) return; linStop(); LIN.idx = Math.min(LIN.hist.length - 1, LIN.idx + 1); linApply(); };
    $('#lin-scrub').oninput = e => { if (!LIN.hist) return; linStop(); LIN.idx = +e.target.value; linApply(); };
    $('#lin-px').oninput = linPredict;
    // plots: click to add / remove points
    const D = new Plot('#lin-d'); LIN.pD = D;
    D.cv.addEventListener('pointerdown', e => {
      const [px, py] = D.pointer(e), x = D.ix(px), y = D.iy(py);
      if (x < 0 || x > 10 || y < 0 || y > 10) return;
      let k = -1, bd = 100; LIN.X.forEach((r, i) => { const d = (D.X(r[0]) - px) ** 2 + (D.Y(LIN.y[i]) - py) ** 2; if (d < bd) { bd = d; k = i; } });
      if (k >= 0) { LIN.X.splice(k, 1); LIN.y.splice(k, 1); } else { LIN.X.push([+x.toFixed(2)]); LIN.y.push(+y.toFixed(2)); }
      linStop(); LIN.hist = null; linRefresh();
    });
    const S = new Plot('#lin-surf'); LIN.pS = Object.assign(S, { o: Object.assign(S.o, { xl: 'w (slope)', yl: 'b (intercept)', pad: [50, 12, 12, 40] }) });
    let down = false; const pick = e => { const [px, py] = S.pointer(e); linSet(+clamp(S.ix(px), LWR[0], LWR[1]).toFixed(2), +clamp(S.iy(py), LBR[0], LBR[1]).toFixed(2), true); };
    S.cv.addEventListener('pointerdown', e => { down = true; S.cv.setPointerCapture(e.pointerId); pick(e); });
    S.cv.addEventListener('pointermove', e => { if (down) pick(e); });
    S.cv.addEventListener('pointerup', () => { down = false; });
    const PP = new Plot('#lin-pred'); LIN.pP = PP;
    PP.cv.addEventListener('pointerdown', e => { const x = PP.ix(PP.pointer(e)[0]); if (x >= 0 && x <= 10) { $('#lin-px').value = x.toFixed(1); linPredict(); } });
    linSync();
  }
  function mk(k, label, fn) { const b = document.createElement('button'); b.className = 'chip2'; b.dataset.k = k; b.textContent = label; b.onclick = fn; return b; }

  /* ====================== LOGISTIC REGRESSION ====================== */
  const LG_SETS = {
    pass: { dim: 1, label: '📚 Hours → Pass/Fail', x: ['Hours studied'], cls: ['Fail', 'Pass'], note: 'Studying more makes passing more likely. A clean S-curve!' },
    overlap: { dim: 1, label: '🌫️ Overlapping (hard)', x: ['Hours studied'], cls: ['Fail', 'Pass'], note: 'Many students pass or fail regardless. No model can be perfect here.' },
    clean: { dim: 1, label: '✂️ Clean split', x: ['Hours studied'], cls: ['Fail', 'Pass'], note: 'Perfectly separable. Watch w grow and grow — the model keeps getting more confident.' },
    spam: { dim: 2, label: '📧 Spam filter', x: ['Number of links', 'CAPITAL words'], cls: ['Not spam', 'Spam'], note: 'Spam tends to have more links and more SHOUTING.' },
    overlap2: { dim: 2, label: '🌫️ Overlapping groups', x: ['Feature 1', 'Feature 2'], cls: ['Group A', 'Group B'], note: 'The groups overlap, so some mistakes are unavoidable.' },
    diag: { dim: 2, label: '🍎🍊 Apples vs oranges', x: ['Sweetness', 'Weight'], cls: ['Apple', 'Orange'], note: 'A straight boundary running diagonally works well.' },
    xor: { dim: 2, label: '❌ XOR puzzle', x: ['Feature 1', 'Feature 2'], cls: ['Class A', 'Class B'], note: 'Opposite corners share a class. <b>No straight line works</b> — logistic regression is stuck near 50%. A neural network can solve it!' },
    empty1: { dim: 1, label: '✏️ My own (1 feature)', x: ['x'], cls: ['Class 0', 'Class 1'], note: 'Click to add points of the chosen class.' },
    empty2: { dim: 2, label: '✏️ My own (2 features)', x: ['x₁', 'x₂'], cls: ['Class 0', 'Class 1'], note: 'Click to add points of the chosen class.' },
  };
  const LG_LR = [0.01, 0.05, 0.1, 0.3, 0.5, 1, 2, 5];
  const LGWR = [-2, 6], LGBR = [-30, 10];
  const LG = { name: 'pass', dim: 1, X: [], y: [], w: [0], b: 0, start: { w: [0], b: 0 }, hist: null, diverged: false, idx: 0, grid: null, timer: null, thr: 0.5, test: [5, 5] };
  const lgInfo = () => LG_SETS[LG.name];
  const lgScore = row => LG.w.reduce((s, wi, j) => s + wi * row[j], 0) + LG.b;
  const lgProb = row => sig(lgScore(row));
  const logit = p => Math.log(p / (1 - p));

  function lgSetDim(dim) {
    LG.dim = dim; LG.w = Array(dim).fill(0); LG.b = 0; LG.start = { w: [...LG.w], b: 0 };
    $('#lg-w2row').style.display = dim === 2 ? '' : 'none'; $('#lg-t2row').style.display = dim === 2 ? '' : 'none';
    $('#lg-linrow').style.display = dim === 1 ? '' : 'none'; if (dim === 2) $('#lg-lin').checked = false;
    $('#lg-surfbox').style.display = dim === 1 ? '' : 'none'; $('#lg-nosurf').style.display = dim === 2 ? '' : 'none';
    const w1 = $('#lg-w1'), b = $('#lg-b'); w1.min = dim === 1 ? -2 : -6; w1.max = 6; b.min = dim === 1 ? -30 : -40; b.max = dim === 1 ? 10 : 40;
  }
  async function lgLoad(name) {
    lgStop(); const I = LG_SETS[name]; LG.name = name; LG.hist = null; LG.diverged = false; LG.idx = 0;
    lgSetDim(I.dim);
    $$('#p-lg-data .chip2').forEach(c => c.classList.toggle('on', c.dataset.k === name));
    $('#lg-n0').textContent = I.cls[0]; $('#lg-n1').textContent = I.cls[1];
    if (name.startsWith('empty')) { LG.X = []; LG.y = []; }
    else { const d = await api('/api/reg/dataset', { kind: 'logistic', name, seed: 1 }); LG.X = d.X; LG.y = d.y; }
    lgSync(); await lgRefresh();
  }
  async function lgRefresh() {
    if (LG.dim === 1 && LG.X.length >= 2) { const s = await api('/api/reg/surface', { kind: 'logistic', X: LG.X, y: LG.y, wr: LGWR, br: LGBR }); LG.grid = s.grid || null; } else LG.grid = null;
    lgDrawAll();
  }
  function lgSync() {
    $('#lg-w1').value = LG.w[0]; $('#lg-w1v').textContent = n2(LG.w[0]);
    if (LG.dim === 2) { $('#lg-w2').value = LG.w[1]; $('#lg-w2v').textContent = n2(LG.w[1]); }
    $('#lg-b').value = LG.b; $('#lg-bv').textContent = n2(LG.b, 1);
  }
  function lgSet(w, b, user) { LG.w = w; LG.b = b; if (user) { LG.start = { w: [...w], b }; lgStop(); } lgSync(); lgDrawAll(); }
  function lgStop() { if (LG.timer) { clearInterval(LG.timer); LG.timer = null; } const p = $('#lg-play'); if (p) p.textContent = '▶ Play'; }
  function lgApply() { const h = LG.hist[LG.idx]; LG.w = [...h.w]; LG.b = h.b; $('#lg-scrub').value = LG.idx; $('#lg-scrubv').textContent = LG.idx; lgSync(); lgDrawAll(); }
  function lgPlay() {
    if (!LG.hist) return; lgStop(); const last = LG.hist.length - 1; if (LG.idx >= last) LG.idx = 0;
    const stride = Math.max(1, Math.ceil(last / 80)); $('#lg-play').textContent = '⏸ Pause';
    LG.timer = setInterval(() => { LG.idx = Math.min(last, LG.idx + stride); lgApply(); if (LG.idx >= last) lgStop(); }, 45);
  }
  async function lgTrain() {
    const msg = $('#lg-msg');
    if (LG.X.length < 2 || new Set(LG.y).size < 2) { msg.className = 'msg bad'; msg.textContent = 'Add points of both classes first (Step 1).'; return; }
    lgStop();
    const r = await api('/api/reg/train', { kind: 'logistic', X: LG.X, y: LG.y, lr: LG_LR[+$('#lg-lr').value], steps: +$('#lg-steps').value, w0: LG.start.w, b0: LG.start.b, normalize: $('#lg-norm').checked });
    if (r.error) { msg.className = 'msg bad'; msg.textContent = r.error; return; }
    LG.hist = r.history; LG.diverged = r.diverged; LG.idx = 0; $('#lg-scrub').max = LG.hist.length - 1;
    const f = LG.hist[LG.hist.length - 1];
    msg.className = 'msg ' + (f.score > 0.85 ? 'good' : '');
    msg.textContent = LG.name === 'xor' ? `Accuracy only ${Math.round(f.score * 100)}% — a straight boundary cannot separate XOR. We need a neural network!` : `Final loss ${n2(f.loss, 3)}, accuracy ${Math.round(f.score * 100)}%.`;
    lgPlay();
  }
  function linFit1D() {   // ordinary least squares on the 0/1 answers (to show why it's the wrong tool)
    const xs = LG.X.map(r => r[0]), mx = mean(xs), my = mean(LG.y);
    let sxy = 0, sxx = 0; xs.forEach((x, i) => { sxy += (x - mx) * (LG.y[i] - my); sxx += (x - mx) ** 2; });
    const m = sxx ? sxy / sxx : 0; return [m, my - m * mx];
  }
  function lgLegend(P) {
    const I = lgInfo(), g = P.g; g.font = '12px sans-serif'; g.textAlign = 'left';
    [[I.cls[0], COL.c0], [I.cls[1], COL.c1]].forEach(([t, c], i) => { const x = P.l + 10, y = P.t + 16 + i * 18; g.fillStyle = c; g.beginPath(); g.arc(x, y - 4, 5, 0, 7); g.fill(); g.fillStyle = '#344054'; g.fillText(t, x + 10, y); });
  }
  function lgJit(i) { return (((i * 37) % 11) - 5) * 0.011; }
  // draw the data (and, when model=true, the model's probabilities / boundary)
  function lgDraw(P, o) {
    const I = lgInfo(); P.o.xl = I.x[0]; P.o.xr = [0, 10];
    if (LG.dim === 1) { P.o.yr = [-0.12, 1.12]; P.o.yticks = [0, 0.5, 1]; P.o.yl = o.model ? `P(${I.cls[1]})` : 'class'; } else { P.o.yr = [0, 10]; P.o.yticks = null; P.o.yl = I.x[1]; }
    const g = P.frame(); if (!g) return;
    const n = LG.X.length;
    if (LG.dim === 1) {
      P.clip();
      if (o.model) {
        const step = 4; for (let px = P.l; px < P.l + P.pw; px += step) { const p = sig(LG.w[0] * P.ix(px + step / 2) + LG.b); g.fillStyle = p >= LG.thr ? 'rgba(249,115,22,.09)' : 'rgba(37,99,235,.09)'; g.fillRect(px, P.t, step, P.ph); }
        P.seg(0, LG.thr, 10, LG.thr, '#98a2b3', 1.2, [4, 4]);
        if (Math.abs(LG.w[0]) > 1e-9) { const xb = (logit(LG.thr) - LG.b) / LG.w[0]; if (xb > 0 && xb < 10) { P.seg(xb, -0.12, xb, 1.12, '#111', 1.6, [6, 4]); } }
        if ($('#lg-lin').checked && n >= 2) { const [m, c] = linFit1D(); P.seg(0, c, 10, 10 * m + c, '#16a34a', 2.5, [7, 5]); }
        if ($('#lg-errs').checked) LG.X.forEach((r, i) => P.seg(r[0], LG.y[i], r[0], lgProb(r), 'rgba(220,38,38,.45)', 1.2, [3, 3]));
        g.strokeStyle = COL.line; g.lineWidth = 3.5; g.beginPath();
        for (let px = P.l; px <= P.l + P.pw; px += 2) { const y = P.Y(sig(LG.w[0] * P.ix(px) + LG.b)); px === P.l ? g.moveTo(px, y) : g.lineTo(px, y); } g.stroke();
      }
      LG.X.forEach((r, i) => {
        const wrong = o.model && (lgProb(r) >= LG.thr ? 1 : 0) !== LG.y[i];
        P.dot(r[0], LG.y[i] + lgJit(i), 5.5, LG.y[i] ? COL.c1 : COL.c0, wrong ? '#111' : '#fff', wrong ? 2.5 : 1.5);
      });
      P.unclip();
      if (o.model && Math.abs(LG.w[0]) > 1e-9) { const xb = (logit(LG.thr) - LG.b) / LG.w[0]; if (xb > 0 && xb < 10) P.text('boundary', xb + 0.1, 1.07, '#111', 'left', 'bold 11px sans-serif'); }
    } else {
      if (o.model) {
        const N = 40, cw = P.pw / N, ch = P.ph / N;
        for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) {
          const p = lgProb([(i + .5) * 10 / N, (j + .5) * 10 / N]);
          const c = p < .5 ? mixRGB([255, 255, 255], [37, 99, 235], (0.5 - p) * 2) : mixRGB([255, 255, 255], [249, 115, 22], (p - 0.5) * 2);
          g.fillStyle = `rgba(${c},.42)`; g.fillRect(P.l + i * cw, P.t + P.ph - (j + 1) * ch, cw + .5, ch + .5);
        }
        P.clip(); const [w1, w2] = LG.w, k = logit(LG.thr) - LG.b;
        if (Math.abs(w2) > 1e-9) P.seg(0, (k - 0 * w1) / w2, 10, (k - 10 * w1) / w2, '#111', 2.2, [7, 4]); else if (Math.abs(w1) > 1e-9) P.seg(k / w1, 0, k / w1, 10, '#111', 2.2, [7, 4]);
        P.unclip();
      }
      P.clip();
      LG.X.forEach((r, i) => { const wrong = o.model && (lgProb(r) >= LG.thr ? 1 : 0) !== LG.y[i]; P.dot(r[0], r[1], 5.5, LG.y[i] ? COL.c1 : COL.c0, wrong ? '#111' : '#fff', wrong ? 2.5 : 1.5); });
      P.unclip();
    }
    if (o.marker) {
      const t = LG.test; P.clip();
      if (LG.dim === 1) { P.seg(t[0], -0.12, t[0], 1.12, '#111', 1.2, [4, 4]); P.dot(t[0], lgProb([t[0]]), 8, '#fde047', '#111', 2.5); }
      else P.dot(t[0], t[1], 9, '#fde047', '#111', 2.5);
      P.unclip();
    }
    if (!n) P.note('Click here to add points'); lgLegend(P);
  }
  function lgMetrics() {
    const n = LG.X.length; if (!n) return null;
    let ll = 0, ok = 0, tp = 0, tn = 0, fp = 0, fn = 0;
    LG.X.forEach((r, i) => { const p = clamp(lgProb(r), 1e-12, 1 - 1e-12); ll -= LG.y[i] ? Math.log(p) : Math.log(1 - p); const pr = p >= LG.thr ? 1 : 0; ok += pr === LG.y[i]; if (pr && LG.y[i]) tp++; else if (!pr && !LG.y[i]) tn++; else if (pr) fp++; else fn++; });
    return { loss: ll / n, acc: ok / n, tp, tn, fp, fn, n };
  }
  function lgDrawFit() {
    const P = LG.pF || (LG.pF = new Plot('#lg-fit')); lgDraw(P, { model: true });
    const m = lgMetrics(), st = $('#lg-stats'), I = lgInfo();
    const eq = LG.dim === 1 ? `z = ${n2(LG.w[0])} × x ${sgnTxt(LG.b)}` : `z = ${n2(LG.w[0])}·x₁ ${sgnTxt(LG.w[1])}·x₂ ${sgnTxt(LG.b)}`;
    if (!m) { st.textContent = 'Add points in Step 1.'; return; }
    st.innerHTML = `Score: <b>${eq}</b> &nbsp;→&nbsp; probability <b>p = sigmoid(z)</b><br>Loss (log-loss): <b>${n2(m.loss, 3)}</b> &nbsp;·&nbsp; Accuracy: <b style="color:${m.acc > .9 ? COL.best : '#111'}">${Math.round(m.acc * 100)}%</b> <small>(black rings = wrong answers)</small>`;
    // confusion matrix
    const I1 = I.cls;
    $('#lg-cm').innerHTML = `<table class="cmx"><tr><th></th><th colspan="2">Model said…</th></tr><tr><th></th><th>${I1[0]}</th><th>${I1[1]}</th></tr>
      <tr><th>Really<br>${I1[0]}</th><td class="ok"><b>${m.tn}</b><br><small>correct</small></td><td class="no"><b>${m.fp}</b><br><small>false alarm</small></td></tr>
      <tr><th>Really<br>${I1[1]}</th><td class="no"><b>${m.fn}</b><br><small>miss</small></td><td class="ok"><b>${m.tp}</b><br><small>correct</small></td></tr></table>`;
    $('#lg-cmtext').innerHTML = `At threshold <b>${n2(LG.thr)}</b>: <b>${m.tp + m.tn}</b> of ${m.n} correct (<b>${Math.round(m.acc * 100)}%</b>). <span style="color:${COL.bad}">${m.fp} false alarm${m.fp === 1 ? '' : 's'}</span> and <span style="color:${COL.bad}">${m.fn} miss${m.fn === 1 ? '' : 'es'}</span>.`;
  }
  function lgDrawSurf() {
    if (LG.dim !== 1) return;
    const P = LG.pS || (LG.pS = new Plot('#lg-surf', { xl: 'w (steepness)', yl: 'b (bias)', pad: [50, 12, 12, 40] }));
    drawSurface(P, LG.grid, LGWR, LGBR, { path: LG.hist && LG.hist.map(h => [h.w[0], h.b]), start: [LG.start.w[0], LG.start.b], cur: [LG.w[0], LG.b] });
  }
  function lgDrawCurves() {
    const h = LG.hist, empty = id => { const P = new Plot(id, { xr: [0, 1], yr: [0, 1], xl: '', yl: '', pad: [50, 10, 8, 24] }); if (P.frame()) P.note('press "Learn!"'); };
    if (!h) { empty('#lg-lossc'); empty('#lg-accc'); return; }
    const xmax = +$('#lg-steps').value, L = h.map(s => s.loss), A = h.map(s => s.score);
    lineChart('#lg-lossc', [{ ys: L.slice(0, LG.idx + 1), color: COL.bad, mark: LG.idx }], { xmax, ymax: Math.max(0.8, L[0] * 1.1), xl: 'step', yl: 'loss' });
    lineChart('#lg-accc', [{ ys: A.slice(0, LG.idx + 1), color: COL.best, mark: LG.idx }], { xmax, ymax: 1, ymin: 0, xl: 'step', yl: 'accuracy' });
  }
  async function lgPredict() {
    const t1 = +$('#lg-t1').value, t2 = +$('#lg-t2').value; LG.test = [t1, t2];
    $('#lg-t1v').textContent = n2(t1, 1); $('#lg-t2v').textContent = n2(t2, 1);
    const row = LG.dim === 1 ? [t1] : [t1, t2];
    const r = await api('/api/reg/predict', { kind: 'logistic', w: LG.w, b: LG.b, X: [row] });
    const z = r.z[0], p = r.out[0], I = lgInfo(), cls = p >= LG.thr ? 1 : 0;
    const terms = LG.w.map((wi, j) => `${n2(wi)} × ${n2(row[j], 1)}`).join(' + ');
    $('#lg-calc').innerHTML = `<b>1. Score</b>&nbsp; z = ${terms} ${sgnTxt(LG.b)} = <b>${n2(z)}</b><br><b>2. Squash</b>&nbsp; p = sigmoid(${n2(z)}) = <b style="color:#b91c1c">${(p * 100).toFixed(1)}%</b><br><b>3. Decide</b>&nbsp; ${(p * 100).toFixed(1)}% ${cls ? '≥' : '<'} ${Math.round(LG.thr * 100)}% → <b>${I.cls[cls]}</b>`;
    $('#lg-gauge').innerHTML = `<b style="left:0">0%</b><b style="left:50%">50%</b><b style="left:100%">100%</b><i style="left:${p * 100}%"></i>`;
    $('#lg-predtext').innerHTML = `The model is <b>${(p * 100).toFixed(0)}% sure</b> it is <b style="color:${COL['c' + cls]}">${I.cls[1]}</b> → answer: <b style="color:${COL['c' + cls]}">${I.cls[cls]}</b>.`;
    $('#lg-predsrc').innerHTML = LG.hist ? 'Using the model learned in <b>Step 2</b>.' : 'Using the numbers from your sliders in Step 2 (not trained yet — press <b>Learn!</b> there).';
    const P = LG.pP || (LG.pP = new Plot('#lg-pred')); lgDraw(P, { model: true, marker: true });
  }
  function lgDrawAll() {
    if (!$('#p-lg-data')) return;
    const D = LG.pD || (LG.pD = new Plot('#lg-d')); lgDraw(D, { model: false });
    const I = lgInfo();
    $('#lg-dhint').innerHTML = LG.dim === 1 ? '👆 Click to <b>add</b> a point of the chosen class at that x. Click an existing point to <b>remove</b> it.' : '👆 Click to <b>add</b> a point of the chosen class. Click an existing point to <b>remove</b> it.';
    const rows = LG.X.slice(0, 8).map((r, i) => `<tr>${r.map(v => `<td>${n2(v)}</td>`).join('')}<td style="color:${LG.y[i] ? COL.c1 : COL.c0};font-weight:700;text-align:left">${I.cls[LG.y[i]]}</td></tr>`).join('');
    $('#lg-table').innerHTML = `<table class="dtable"><tr>${I.x.map(x => `<th>${esc(x)}</th>`).join('')}<th>class</th></tr>${rows}</table><div class="hint">${LG.X.length} points${LG.X.length > 8 ? ' (first 8 shown)' : ''}</div>`;
    $('#lg-setnote').innerHTML = `<b>${I.label}</b><br>${I.note}`;
    lgDrawFit(); lgDrawSurf(); lgDrawCurves();
    if ($('#p-lg-predict').classList.contains('on')) lgPredict();
  }
  function lgInit() {
    Object.entries(LG_SETS).forEach(([k, v]) => $(v.dim === 1 ? '#lg-sets1' : '#lg-sets2').append(mk(k, v.label, () => lgLoad(k))));
    const lr = $('#lg-lr'), st = $('#lg-steps'), thr = $('#lg-thr');
    const lab = () => { $('#lg-lrv').textContent = LG_LR[+lr.value]; $('#lg-stepsv').textContent = st.value; };
    lr.oninput = st.oninput = lab; lab(); lr.value = 4; lab();
    $('#lg-w1').oninput = e => lgSet([+e.target.value, ...LG.w.slice(1)], LG.b, true);
    $('#lg-w2').oninput = e => lgSet([LG.w[0], +e.target.value], LG.b, true);
    $('#lg-b').oninput = e => lgSet(LG.w, +e.target.value, true);
    $('#lg-errs').onchange = $('#lg-lin').onchange = lgDrawFit;
    thr.oninput = () => { LG.thr = +thr.value / 100; $('#lg-thrv').textContent = n2(LG.thr); lgDrawAll(); }; $('#lg-thrv').textContent = '0.50';
    $('#lg-rand').onclick = () => lgSet(LG.dim === 1 ? [+(Math.random() * 3).toFixed(2)] : [+(Math.random() * 2 - 1).toFixed(2), +(Math.random() * 2 - 1).toFixed(2)], +(Math.random() * -8).toFixed(1), true);
    $('#lg-reset').onclick = () => { LG.hist = null; lgSet(Array(LG.dim).fill(0), 0, true); };
    $('#lg-train').onclick = lgTrain;
    $('#lg-play').onclick = () => (LG.timer ? lgStop() : lgPlay());
    $('#lg-stepbtn').onclick = () => { if (!LG.hist) return; lgStop(); LG.idx = Math.min(LG.hist.length - 1, LG.idx + 1); lgApply(); };
    $('#lg-scrub').oninput = e => { if (!LG.hist) return; lgStop(); LG.idx = +e.target.value; lgApply(); };
    $('#lg-t1').oninput = $('#lg-t2').oninput = lgPredict;
    const D = new Plot('#lg-d'); LG.pD = D;
    D.cv.addEventListener('pointerdown', e => {
      const [px, py] = D.pointer(e), x = D.ix(px); if (x < 0 || x > 10) return;
      const cls = +(document.querySelector('input[name="lg-addc"]:checked') || { value: 1 }).value;
      let k = -1, bd = 100;
      LG.X.forEach((r, i) => { const d = (D.X(r[0]) - px) ** 2 + (D.Y(LG.dim === 1 ? LG.y[i] + lgJit(i) : r[1]) - py) ** 2; if (d < bd) { bd = d; k = i; } });
      if (k >= 0) { LG.X.splice(k, 1); LG.y.splice(k, 1); }
      else if (LG.dim === 1) { LG.X.push([+x.toFixed(2)]); LG.y.push(cls); }
      else { const y = D.iy(py); if (y < 0 || y > 10) return; LG.X.push([+x.toFixed(2), +y.toFixed(2)]); LG.y.push(cls); }
      lgStop(); LG.hist = null; lgRefresh();
    });
    const S = new Plot('#lg-surf', { xl: 'w (steepness)', yl: 'b (bias)', pad: [50, 12, 12, 40] }); LG.pS = S;
    let down = false; const pick = e => { const [px, py] = S.pointer(e); lgSet([+clamp(S.ix(px), LGWR[0], LGWR[1]).toFixed(2)], +clamp(S.iy(py), LGBR[0], LGBR[1]).toFixed(1), true); };
    S.cv.addEventListener('pointerdown', e => { if (LG.dim !== 1) return; down = true; S.cv.setPointerCapture(e.pointerId); pick(e); });
    S.cv.addEventListener('pointermove', e => { if (down) pick(e); });
    S.cv.addEventListener('pointerup', () => { down = false; });
    const PP = new Plot('#lg-pred'); LG.pP = PP;
    PP.cv.addEventListener('pointerdown', e => {
      const [px, py] = PP.pointer(e), x = PP.ix(px); if (x < 0 || x > 10) return; $('#lg-t1').value = x.toFixed(1);
      if (LG.dim === 2) { const y = PP.iy(py); if (y < 0 || y > 10) return; $('#lg-t2').value = y.toFixed(1); }
      lgPredict();
    });
    lgSync();
  }

  /* ====================== small widgets on the Learn page ====================== */
  function sigDraw() {
    const cv = $('#lg-sig'); if (!cv) return;
    const P = new Plot(cv, { xr: [-8, 8], yr: [0, 1], yticks: [0, 0.5, 1], xticks: [-8, -4, 0, 4, 8], xl: 'score z', yl: 'sigmoid(z)', pad: [50, 12, 12, 40] });
    const g = P.frame(); if (!g) return;
    const z = +$('#lg-sigz').value; P.seg(-8, .5, 8, .5, '#98a2b3', 1, [4, 4]);
    g.strokeStyle = COL.line; g.lineWidth = 3.5; g.beginPath();
    for (let px = P.l; px <= P.l + P.pw; px += 2) { const y = P.Y(sig(P.ix(px))); px === P.l ? g.moveTo(px, y) : g.lineTo(px, y); } g.stroke();
    P.seg(z, 0, z, sig(z), '#111', 1.2, [4, 4]); P.seg(-8, sig(z), z, sig(z), '#111', 1.2, [4, 4]); P.dot(z, sig(z), 7, '#ef4444', '#fff', 2.5);
    $('#lg-sigv').textContent = n2(z, 1); $('#lg-sigout').textContent = `sigmoid(${n2(z, 1)}) = ${n2(sig(z))}`;
  }
  function llDraw() {
    const p = +$('#lg-llp').value / 100, l = -Math.log(p);
    $('#lg-llv').textContent = Math.round(p * 100) + '%';
    $('#lg-llbar').style.width = Math.min(100, l / 4.6 * 100) + '%';
    $('#lg-llout').innerHTML = `Loss = −log(${n2(p)}) = <b>${n2(l)}</b> ${p > .8 ? '😀 confident &amp; right' : p > .4 ? '😐 unsure' : '😱 confident &amp; wrong'}`;
  }

  /* ====================== build the page ====================== */
  function walkHTML(blocks) {
    return blocks.map(b => `<details class="cb"${b.open ? ' open' : ''}><summary>${b.title}</summary><p class="cintro">${b.intro}</p><table class="ct">${b.rows.map(([c, w]) => `<tr><td><code>${esc(c)}</code></td><td>${w}</td></tr>`).join('')}</table></details>`).join('');
  }
  function learnHTML(c) {
    return `${c.before}
    <div class="card"><h2>The code, line by line (plain English)</h2>
      <p class="lead">Everything lives in <code>regression.py</code>. Left: the real code. Right: what it does. Click a heading to expand or collapse.</p>
      <div class="note"><b>Notation cheat-sheet:</b> <code>X</code> the inputs (a table, one row per example) · <code>y</code> the true answers · <code>w</code>, <code>b</code> the weight(s) and bias the model learns · <code>@</code> multiply-and-add · <code>.mean()</code> average · <code>dw</code>, <code>db</code> "how should w and b change" (the gradient).</div>
      ${walkHTML(c.walk)}</div>
    ${c.after}`;
  }

  function init() {
    const nav = $('#nav'); if (!nav) return;
    nav.insertAdjacentHTML('beforebegin', `
      <div id="topicbar"><div class="tb-in"><span class="tb-label">Learn</span>
        ${EXTRA.filter(t => t.first).map(t => `<button data-topic="${t.key}"><b>${t.label}</b><small>${t.sub}</small></button>`).join('')}
        <button data-topic="linear"><b>📈 Linear Regression</b><small>Machine Learning · predict a number</small></button>
        <button data-topic="logistic"><b>🔀 Logistic Regression</b><small>Machine Learning · predict a category</small></button>
        <button data-topic="cnn" class="on"><b>🧠 CNN</b><small>Deep Learning · recognise images</small></button>
        ${EXTRA.filter(t => !t.first).map(t => `<button data-topic="${t.key}"><b>${t.label}</b><small>${t.sub}</small></button>`).join('')}
        <span class="tb-tip">💡 Easiest order: Linear → Logistic → CNN → Transformer · stuck on a word? Open 📖 Terminology</span></div></div>`);
    let navs = '';
    Object.entries(TABS).forEach(([t, tabs]) => { navs += `<div class="nav2" id="nav-${t}">${tabs.map(([id, n, l]) => `<button data-pt="${id}"><span>${n}</span>${l}</button>`).join('')}</div>`; });
    nav.insertAdjacentHTML('afterend', navs);
    $('main').insertAdjacentHTML('beforeend', linearHTML() + logisticHTML() + EXTRA.map(t => t.html()).join(''));
    $('#lin-learn-body').innerHTML = learnHTML(window.MLC.linear);
    $('#lg-learn-body').innerHTML = learnHTML(window.MLC.logistic);
    $$('#topicbar button').forEach(b => b.onclick = () => setTopic(b.dataset.topic));
    $$('.nav2 button').forEach(b => b.onclick = () => showPtab(b.dataset.pt));
    linInit(); lgInit(); EXTRA.forEach(t => t.init());
    $('#lg-sigz').oninput = sigDraw; $('#lg-llp').oninput = llDraw; llDraw();
    let rz; window.addEventListener('resize', () => { clearTimeout(rz); rz = setTimeout(redrawAll, 120); });
    const start = (location.hash || '').slice(1);
    linLoad('study'); lgLoad('pass');
    setTopic(['linear', 'logistic', 'cnn', ...EXTRA.map(t => t.key)].includes(start) ? start : 'cnn');
  }
  init();
})();
