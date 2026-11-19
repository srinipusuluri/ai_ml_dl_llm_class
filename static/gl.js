/* Terminology topic: searchable glossary, big-picture page and quiz.
   Registers itself as the first topic; ml.js adds it to the top bar. */
(function () {
  'use strict';
  const $ = s => document.querySelector(s);
  const $$ = s => [...document.querySelectorAll(s)];
  const esc = s => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
  const plain = h => h.replace(/<[^>]+>/g, '');
  const escRe = s => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const { CATS, TERMS } = window.GLOSSARY;
  const slug = t => 'gl-row-' + t.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '');
  const BY = Object.fromEntries(TERMS.map(t => [t[0], t]));
  const CAT_ORDER = Object.keys(CATS);
  const GL = { q: '', cat: 'all', sort: 'az' };

  const chip = term => BY[term] ? `<button class="glchip" data-term="${esc(term)}">${esc(term.replace(/\s*\(\S*?\)/g, ''))}</button>` : esc(term);
  const appChip = (topic, tab, label) => `<button class="glchip try" data-app="${topic}|${tab}">▶ ${esc(label)}</button>`;

  /* ====================== markup ====================== */
  function html() {
    const catChips = (id) => `<button class="chip2 on" data-c="all">All</button>` + CAT_ORDER.map(c => `<button class="chip2" data-c="${c}"><span class="catpill c-${c}" style="margin:0">${CATS[c]}</span></button>`).join('');
    return `
<section class="ptab" id="p-gl-terms">
  <div class="card">
    <h2>Terminology — AI words in plain English</h2>
    <p class="lead"><b>${TERMS.length}</b> key words from machine learning, deep learning and large language models. Search, filter by group, or click a <i>Related</i> chip to jump to a word. <b>▶ Try it</b> buttons open the matching lesson so you can <i>see</i> the idea.</p>
    <div class="glbar"><input id="gl-search" type="search" placeholder="🔍 Search a word or idea, e.g. overfitting, weights, attention…" autocomplete="off">
      <span class="seg" id="gl-sort"><button class="on" data-s="az">A–Z</button><button data-s="cat">By group</button></span></div>
    <div class="setrow" id="gl-cats" style="margin-top:2px">${catChips()}</div>
    <div class="hint" id="gl-count" style="margin:8px 0"></div>
    <table class="gltable"><thead><tr><th>Term</th><th>What it means (plain English)</th><th>Example or analogy</th></tr></thead><tbody id="gl-body"></tbody></table>
  </div>
</section>

<section class="ptab" id="p-gl-map">
  <div class="card">
    <h2>The big picture: AI ⊃ ML ⊃ DL ⊃ LLM</h2>
    <p class="lead">These four terms are often mixed up. Each is a <b>smaller, more specialised</b> piece of the one before.</p>
    <div class="row" style="align-items:center">
      <div style="flex:1.2 1 420px">
        <div class="nest n1"><b>Artificial Intelligence (AI)</b><small>Any machine doing tasks that need human-like intelligence — even old rule-based programs.</small>
          <div class="nest n2"><b>Machine Learning (ML)</b><small>AI that <i>learns patterns from data</i>. Examples: linear and logistic regression.</small>
            <div class="nest n3"><b>Deep Learning (DL)</b><small>ML with <i>many-layered neural networks</i>. Examples: CNNs for images, Transformers.</small>
              <div class="nest n4"><b>Large Language Models (LLM)</b><small>Giant Transformers trained to predict the next word. Examples: ChatGPT, Claude.</small></div>
            </div></div></div>
      </div>
      <div style="flex:1 1 320px">
        <h3>Where each lesson in this app fits</h3>
        <table class="ot"><tr><td>${appChip('linear', 'lin-fit', 'Linear Regression')}<br>${appChip('logistic', 'lg-fit', 'Logistic Regression')}</td><td><b>Machine learning</b> — the simplest learning models</td></tr>
          <tr><td>${appChip('cnn', 'train', 'CNN')}</td><td><b>Deep learning</b> — a neural network for images</td></tr>
          <tr><td>${appChip('transformer', 'tf-predict', 'Transformer')}</td><td><b>Deep learning → LLMs</b> — the design behind ChatGPT/Claude</td></tr></table>
        <div class="note">Words: ${chip('Artificial Intelligence (AI)')} ${chip('Machine Learning (ML)')} ${chip('Deep Learning (DL)')} ${chip('Large Language Model (LLM)')}</div>
      </div>
    </div>
  </div>

  <div class="card">
    <h2>The life of a model, step by step</h2>
    <p class="lead">Almost every ML project follows this path. Click a word to read it.</p>
    <div class="lifeflow">
      <div class="lifestep"><span class="n">1</span><h4>Collect data</h4><p>Gather examples with answers.</p>${chip('Dataset')} ${chip('Feature')} ${chip('Label (Target)')}</div>
      <div class="lifestep"><span class="n">2</span><h4>Prepare &amp; split</h4><p>Clean it; hide some for testing.</p>${chip('Preprocessing')} ${chip('Training Set')} ${chip('Validation Set')} ${chip('Test Set')}</div>
      <div class="lifestep"><span class="n">3</span><h4>Choose a model</h4><p>Line? Neural network? Transformer?</p>${chip('Model')} ${chip('Neural Network')} ${chip('Hyperparameter')}</div>
      <div class="lifestep"><span class="n">4</span><h4>Train</h4><p>Guess → measure error → adjust, many times.</p>${chip('Weight')} ${chip('Loss Function')} ${chip('Gradient Descent')} ${chip('Learning Rate')} ${chip('Epoch')} ${chip('Backpropagation')}</div>
      <div class="lifestep"><span class="n">5</span><h4>Evaluate</h4><p>Score it on data it never saw.</p>${chip('Accuracy')} ${chip('Confusion Matrix')} ${chip('Generalisation')}</div>
      <div class="lifestep"><span class="n">6</span><h4>Fix problems</h4><p>Too memorised? Too simple?</p>${chip('Overfitting')} ${chip('Underfitting')} ${chip('Regularisation')} ${chip('Early Stopping')}</div>
      <div class="lifestep"><span class="n">7</span><h4>Use it</h4><p>Predict on brand-new inputs.</p>${chip('Inference')} ${chip('Prompt')} ${chip('Hallucination')}</div>
    </div>
  </div>

  <div class="card">
    <h2>Which kind of problem is it?</h2>
    <table class="ot"><tr><th>You want to…</th><th>It is called</th><th>Example</th><th>Try it</th></tr>
      <tr><td>predict a <b>number</b></td><td>${chip('Regression')}</td><td>score from study hours</td><td>${appChip('linear', 'lin-fit', 'Linear Regression')}</td></tr>
      <tr><td>choose a <b>category</b></td><td>${chip('Classification')}</td><td>spam / not spam; letter A–Z</td><td>${appChip('logistic', 'lg-fit', 'Logistic')} ${appChip('cnn', 'predict', 'CNN')}</td></tr>
      <tr><td>find <b>groups</b> with no labels</td><td>${chip('Clustering')} (${chip('Unsupervised Learning')})</td><td>grouping similar songs</td><td>—</td></tr>
      <tr><td>learn from <b>rewards</b></td><td>${chip('Reinforcement Learning')}</td><td>a game-playing program</td><td>—</td></tr>
      <tr><td>generate <b>text</b> one word at a time</td><td>${chip('Language Model')} / ${chip('Large Language Model (LLM)')}</td><td>chatbots</td><td>${appChip('transformer', 'tf-predict', 'Transformer')}</td></tr></table>
  </div>

  <div class="card">
    <h2>Easily confused pairs</h2>
    <table class="ot"><tr><th>Pair</th><th>The difference</th></tr>
      <tr><td>${chip('Weight')} vs ${chip('Bias (in a model)')}</td><td>A weight <b>scales</b> an input; the bias <b>shifts</b> the result. In <code>y = w·x + b</code>, w tilts the line and b slides it up or down.</td></tr>
      <tr><td>${chip('Bias (in a model)')} vs ${chip('Bias (unfairness in AI)')}</td><td>Same word, different idea: a number the model learns <i>vs</i> unfair treatment caused by skewed data.</td></tr>
      <tr><td>${chip('Parameter')} vs ${chip('Hyperparameter')}</td><td>Parameters are learned <b>by the model</b>; hyperparameters are chosen <b>by you</b> before training.</td></tr>
      <tr><td>${chip('Epoch')} vs ${chip('Batch')} vs ${chip('Step (Iteration)')}</td><td>Epoch = one pass over <i>all</i> data. Batch = a small group. Step = one weight update (one batch).</td></tr>
      <tr><td>${chip('Training')} vs ${chip('Inference')}</td><td>Training <b>changes</b> the weights. Inference <b>uses</b> them (no learning).</td></tr>
      <tr><td>${chip('Loss Function')} vs ${chip('Accuracy')}</td><td>Loss is a smooth "how wrong" number the computer uses to learn. Accuracy is the easy-to-read % right that humans use to report.</td></tr>
      <tr><td>${chip('Overfitting')} vs ${chip('Underfitting')}</td><td>Overfitting = memorised, too complex. Underfitting = too simple to learn the pattern.</td></tr>
      <tr><td>${chip('Precision')} vs ${chip('Recall')}</td><td>Precision: of my "yes" answers, how many were right? Recall: of all real "yes", how many did I find?</td></tr>
      <tr><td>${chip('Validation Set')} vs ${chip('Test Set')}</td><td>Validation is for <i>tuning</i> while you build. The test set is the final exam — used once.</td></tr>
      <tr><td>${chip('Token')} vs word</td><td>A token can be a whole word, part of a word or a symbol; LLMs read tokens, not words.</td></tr></table>
  </div>
</section>

<section class="ptab" id="p-gl-quiz">
  <div class="card">
    <h2>Quiz yourself</h2>
    <p class="lead">You see a meaning — pick the word it describes. The word is hidden as ▢▢▢ inside the clue.</p>
    <div class="setrow" id="gl-qcats">${catChips()}</div>
    <div style="margin:10px 0" class="qscore" id="gl-qscore"></div>
    <div class="qbox" id="gl-qbox"></div>
  </div>
</section>`;
  }

  /* ====================== glossary table ====================== */
  function filtered() {
    const q = GL.q.trim().toLowerCase();
    return TERMS.filter(t => (GL.cat === 'all' || t[1] === GL.cat) && (!q || (t[0] + ' ' + plain(t[2]) + ' ' + plain(t[3])).toLowerCase().includes(q)));
  }
  function rowHTML(t) {
    const rel = (t[4] || []).map(r => `<button class="glchip" data-term="${esc(r)}">${esc(r)}</button>`).join('');
    const app = t[5] ? appChip(t[5][0], t[5][1], 'Try it: ' + t[5][2].replace(/^[^→]*→\s*/, '').replace(/^/, t[5][2].split(' → ')[0] + ' → ')) : '';
    return `<tr id="${slug(t[0])}"><td class="gl-term"><b>${esc(t[0])}</b><br><span class="catpill c-${t[1]}">${CATS[t[1]]}</span></td>
      <td>${t[2]}<div class="gl-links">${app}${rel ? '<span class="lbl">Related:</span>' + rel : ''}</div></td><td class="gl-ex">${t[3]}</td></tr>`;
  }
  function renderTerms() {
    let list = filtered().sort((a, b) => a[0].toLowerCase().localeCompare(b[0].toLowerCase()));
    if (GL.sort === 'cat') list.sort((a, b) => CAT_ORDER.indexOf(a[1]) - CAT_ORDER.indexOf(b[1]) || a[0].toLowerCase().localeCompare(b[0].toLowerCase()));
    let last = '', out = '';
    list.forEach(t => {
      const head = GL.sort === 'cat' ? CATS[t[1]] : t[0][0].toUpperCase();
      if (head !== last) { out += `<tr class="glhead"><td colspan="3">${esc(head)}</td></tr>`; last = head; }
      out += rowHTML(t);
    });
    $('#gl-body').innerHTML = out || `<tr><td colspan="3" class="glempty">No word matches “${esc(GL.q)}”. Try a shorter search or <b>All</b> groups.</td></tr>`;
    $('#gl-count').textContent = `Showing ${list.length} of ${TERMS.length} words`;
  }

  /* ====================== navigation helpers ====================== */
  function goTerm(name) {
    const nav = document.querySelector('#nav-glossary [data-pt=gl-terms]');
    if (document.body.dataset.topic !== 'glossary') document.querySelector('#topicbar [data-topic=glossary]').click();
    if (nav) nav.click();
    GL.q = ''; GL.cat = 'all'; $('#gl-search').value = ''; setCatChips('#gl-cats', 'all'); renderTerms();
    const row = document.getElementById(slug(name)); if (!row) return;
    row.scrollIntoView({ behavior: 'smooth', block: 'center' });
    row.classList.remove('flash'); void row.offsetWidth; row.classList.add('flash');
  }
  function openApp(spec) {
    const [topic, tab] = spec.split('|');
    document.querySelector(`#topicbar [data-topic=${topic}]`).click();
    const b = topic === 'cnn' ? document.querySelector(`#nav [data-t=${tab}]`) : document.querySelector(`#nav-${topic} [data-pt=${tab}]`);
    if (b) b.click();
    window.scrollTo(0, 0);
  }
  function setCatChips(sel, c) { $$(sel + ' .chip2').forEach(b => b.classList.toggle('on', b.dataset.c === c)); }

  /* ====================== quiz ====================== */
  const Q = { cat: 'all', asked: 0, right: 0, streak: 0, cur: null, answered: false, used: new Set() };
  function mask(t) {
    const base = t[0].replace(/\s*\(.*?\)/g, '').trim(), acr = (t[0].match(/\(([^)]+)\)/) || [])[1];
    const words = [base, acr && !/\s/.test(acr) ? acr : null].filter(Boolean).map(escRe);
    return t[2].replace(new RegExp('\\b(' + words.join('|') + ')(s|es)?\\b', 'gi'), '▢▢▢');
  }
  const shuffle = a => { a = [...a]; for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; };
  function nextQ() {
    let pool = TERMS.filter(t => Q.cat === 'all' || t[1] === Q.cat);
    let fresh = pool.filter(t => !Q.used.has(t[0])); if (!fresh.length) { Q.used.clear(); fresh = pool; }
    const ans = fresh[Math.floor(Math.random() * fresh.length)]; Q.used.add(ans[0]);
    let others = shuffle(TERMS.filter(t => t[1] === ans[1] && t !== ans)).slice(0, 3);
    if (others.length < 3) others = others.concat(shuffle(TERMS.filter(t => t !== ans && !others.includes(t))).slice(0, 3 - others.length));
    Q.cur = { ans, opts: shuffle([ans, ...others]) }; Q.answered = false; drawQ();
  }
  function drawQ() {
    const { ans, opts } = Q.cur;
    $('#gl-qscore').textContent = Q.asked ? `Score: ${Q.right} / ${Q.asked}${Q.streak > 1 ? ` · 🔥 streak ${Q.streak}` : ''}` : 'Pick the term that matches the meaning.';
    $('#gl-qbox').innerHTML = `<span class="catpill c-${ans[1]}" style="margin:0">${CATS[ans[1]]}</span><div class="qdef">${mask(ans)}</div>
      <div class="qopts">${opts.map((o, i) => `<button class="qopt" data-i="${i}">${esc(o[0])}</button>`).join('')}</div><div id="gl-qfb" style="margin-top:14px"></div>`;
    $$('#gl-qbox .qopt').forEach(b => b.onclick = () => answer(+b.dataset.i));
  }
  function answer(i) {
    if (Q.answered) return; Q.answered = true;
    const { ans, opts } = Q.cur, ok = opts[i] === ans;
    Q.asked++; if (ok) { Q.right++; Q.streak++; } else Q.streak = 0;
    $$('#gl-qbox .qopt').forEach((b, k) => { b.disabled = true; if (opts[k] === ans) b.classList.add('right'); else if (k === i) b.classList.add('wrong'); });
    $('#gl-qfb').innerHTML = `<div class="note ${ok ? '' : 'warn'}">${ok ? '✅ <b>Correct!</b>' : `❌ It was <b>${esc(ans[0])}</b>.`} <i>Example:</i> ${ans[3]}</div>
      <button class="btn" id="gl-qnext">Next question →</button> <button class="glchip" data-term="${esc(ans[0])}">Open in glossary</button>`;
    $('#gl-qnext').onclick = nextQ;
    $('#gl-qscore').textContent = `Score: ${Q.right} / ${Q.asked}${Q.streak > 1 ? ` · 🔥 streak ${Q.streak}` : ''}`;
  }

  /* ====================== wiring ====================== */
  function init() {
    renderTerms();
    $('#gl-search').oninput = e => { GL.q = e.target.value; renderTerms(); };
    $$('#gl-sort button').forEach(b => b.onclick = () => { GL.sort = b.dataset.s; $$('#gl-sort button').forEach(x => x.classList.toggle('on', x === b)); renderTerms(); });
    $$('#gl-cats .chip2').forEach(b => b.onclick = () => { GL.cat = b.dataset.c; setCatChips('#gl-cats', GL.cat); renderTerms(); });
    $$('#gl-qcats .chip2').forEach(b => b.onclick = () => { Q.cat = b.dataset.c; Q.used.clear(); setCatChips('#gl-qcats', Q.cat); nextQ(); });
    // one delegated handler for every "related word" and "try it" chip on the glossary pages
    ['#p-gl-terms', '#p-gl-map', '#p-gl-quiz'].forEach(sel => $(sel).addEventListener('click', e => {
      const t = e.target.closest('[data-term]'), a = e.target.closest('[data-app]');
      if (t) goTerm(t.dataset.term); else if (a) openApp(a.dataset.app);
    }));
    nextQ();
  }

  (window.MLTopics = window.MLTopics || []).push({
    key: 'glossary', first: true, label: '📖 Terminology', sub: 'Every key AI word, in plain English',
    head: ['📖 AI Terminology for Everyone', `${TERMS.length} key words from machine learning, deep learning and LLMs — explained simply`],
    tabs: [['gl-terms', '1', 'Glossary (A–Z)'], ['gl-map', '2', 'The big picture'], ['gl-quiz', '3', 'Quiz yourself']],
    html, init, redraw: () => { },
  });
})();
