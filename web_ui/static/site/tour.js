/* tour.js - guided tour. The first time a page is opened it explains the parts of that page, one at a time (Next / Back / Skip).
   It can be reopened with the "Page guide" button in the menu. Inside a frame it does not open by itself.
   The "already seen" state is kept in localStorage (key augpilot-tour-<page>). */
(function () {
  var TOURS = {
    '/': [
      { t: 'Welcome to AugPilot', b: 'AugPilot helps you choose and use a data augmentation algorithm, that is, a method that generates new data similar to yours. This guide shows the parts of each page. You can skip it now and reopen it later with the guide button in the menu.' },
      { s: '.sitenav', t: 'Menu', b: 'From here you reach every section. The name AugPilot at the top always brings you back to the home page.' },
      { s: 'a.choice[href="/copilot"]', t: 'AI assistant', b: 'If you do not know what to choose: describe your problem in a chat and get advice backed by measured numbers.' },
      { s: 'a.choice[href="/guided"]', t: 'Guided path', b: 'If you know what to do: in a few steps you choose the type of data, the dataset and the algorithms, with the recommendations of the system.' },
      { s: '#home-kinds', t: 'What the tool contains', b: 'The types of data you can use, with how many algorithms and datasets are available for each.' },
      { s: '#home-state', t: 'Status', b: 'It tells whether the AI assistant is available. If it is not, the other sections still work.' }
    ],
    '/guided': [
      { t: 'Guided path', b: 'Here you go from a dataset to a recommended algorithm, one step at a time.' },
      { s: '#stepper', t: 'The steps', b: 'The steps of the path. Completed ones are green, the one you are on is blue; faded ones are not available yet. You can click a step to go back to it.' },
      { s: '#strip', t: 'Your choices', b: 'A summary of what you have chosen so far: type of data, dataset, algorithms, run.' },
      { s: '#main', t: 'The current step', b: 'Here you make your choice for the current step. At the algorithms step you find the button for recommendations, the Profile row to say what matters most to you, and "Why?" to see how a score is computed.' },
      { s: '#btn-next', t: 'Next step', b: 'When you have made your choice, press here to go to the next step. If the button is off, the message next to it says what is missing.' },
      { s: '#as-open', t: 'Help in chat', b: 'If you have a doubt, open the AI assistant here without leaving the path.' }
    ],
    '/copilot': [
      { t: 'AI assistant', b: 'A chat with an assistant that answers using measured benchmark results: every number it quotes comes from a tool of the system.' },
      { s: '#composer', t: 'Write here', b: 'Describe the data, the goal and the constraints in your own words, then send. The answer can take up to a minute.' },
      { s: '#shortcuts', t: 'Shortcuts', b: 'Ready-made questions to get you started.' },
      { s: '#log > :first-child', t: 'The conversation', b: 'Here appear the answers and the tools the assistant used. Before starting a heavy run it asks for confirmation.' },
      { s: '#drawer-btn', t: 'Algorithms and datasets', b: 'Opens a panel with the list of algorithms and datasets, useful to name them in your question.' },
      { s: '#reset', t: 'New conversation', b: 'Clears the chat and starts again.' }
    ],
    '/catalog': [
      { t: 'Catalog', b: 'All the algorithms and datasets of the system, with a card for each.' },
      { s: '#facets', t: 'Filters', b: 'Narrow the list by type of data, status, strategy, GPU, licence or task, or search by name.' },
      { s: '#grid > :first-child', t: 'The cards', b: 'Each card says what the algorithm does, when it fits and when to avoid it. You can select some of them.' },
      { s: '#tray', t: 'The selection', b: 'With the selected algorithms you can open the Guided path, ask the AI assistant, compare them or run them.' }
    ],
    '/evidence': [
      { t: 'Benchmarking', b: 'The benchmark measurements: how the algorithms behave on the datasets they were run on.' },
      { s: '#seg-mod', t: 'Modality', b: 'Choose tables, time series or graphs.' },
      { s: '#seg-prof', t: 'Score profile', b: 'Choose what matters most: the score is recomputed with different weights on the same measurements.' },
      { s: '#scatter', t: 'Quality and time', b: 'Each point is an algorithm: the best are at the top, the fastest on the left.' },
      { s: '#heat', t: 'Score by dataset', b: 'The score of each algorithm on each dataset: the stronger the colour, the higher the score.' }
    ],
    '/control': [
      { t: 'Control room', b: 'Here you follow what the system is doing: runs, machines and the status of the tool.' },
      { s: '#cells', t: 'Status strip', b: 'This computer, the remote machines, runs in progress, the queue, the outcomes and the AI assistant, at a glance.' },
      { s: '#run-form', t: 'New run', b: 'Start a run from here: choose the type of data, the dataset and the algorithms. The run starts on this computer.' },
      { s: '#t-runs', t: 'Runs', b: 'The recorded runs, most recent first, with their outcome and time. You can filter them.' },
      { s: '#t-mach', t: 'Machines', b: 'The machines you registered and their status. From here you can open the full Machines page.' }
    ],
    '/machines': [
      { t: 'Machines', b: 'Register the computers where runs can be sent. Everything stays on this copy of the tool.' },
      { s: '.header-actions', t: 'Add machines', b: 'Add one machine or several at once, or export and import the list as JSON.' },
      { s: '#rows', t: 'Machine list', b: 'Your machines and their status. Use Check to test the connection.' }
    ]
  };

  var path = location.pathname.replace(/\/+$/, '') || '/';
  var ALL = TOURS[path], steps = ALL;
  if (!ALL) return;

  var css = document.createElement('style');
  css.textContent =
    '.tour-dim{position:fixed;inset:0;background:rgba(15,20,30,.45);z-index:9998}' +
    '.tour-hl{position:relative;z-index:9999!important;outline:3px solid #f5a524;outline-offset:4px;border-radius:8px;box-shadow:0 0 0 9999px rgba(15,20,30,.45)}' +
    '.tour-box{position:fixed;z-index:10000;width:400px;max-width:calc(100vw - 20px);box-sizing:border-box;background:#fff;color:#1d2433;border-radius:12px;padding:16px 18px;box-shadow:0 10px 30px rgba(0,0,0,.25);font:15px/1.45 system-ui,Segoe UI,sans-serif}' +
    '.tour-box h4{margin:0 0 6px;font-size:16px;color:#3b4cca}.tour-box p{margin:0 0 12px}' +
    '.tour-row{display:flex;gap:8px;align-items:center;flex-wrap:nowrap}.tour-row span{margin-inline-end:auto;color:#6b7385;font-size:13px;white-space:nowrap}' +
    '.tour-row button{white-space:nowrap;flex:0 0 auto;width:auto!important;border:1px solid #c9cfdc;background:#f3f5f9;color:#1d2433;border-radius:8px;padding:6px 12px;cursor:pointer;font:inherit}' +
    '.tour-row button.p{background:#3b4cca;border-color:#3b4cca;color:#fff}.tour-lang{width:auto!important;max-width:92px!important;flex:0 0 auto!important;border:1px solid #c9cfdc;background:#f3f5f9;color:#1d2433;border-radius:8px;padding:5px 6px;font:inherit;font-size:13px}' +
    '.sitenav .tour-help{border:1px solid var(--sn-line);background:var(--sn-bg);color:var(--sn-text);border-radius:8px;padding:4px 10px;margin-inline-start:8px;font:inherit;font-size:13px;cursor:pointer}';
  document.head.appendChild(css);

  var i = 0, dim, box, hl, waited = 0;
  function T(s) { return window.t ? window.t(s) : s; }
  function clean() { if (hl) hl.classList.remove('tour-hl'); hl = null; if (box) box.remove(); if (dim) dim.remove(); box = dim = null; }
  function end() { clean(); var hb = document.querySelector('.tour-help'); if (hb) hb.focus(); }
  function show() {
    clean();
    var st = steps[i];
    var el = st.s ? document.querySelector(st.s) : null;
    if (st.s && (!el || el.getBoundingClientRect().width < 8) && waited < 40) { waited++; setTimeout(show, 250); return; }       // not drawn yet
    waited = 0;
    if (st.s && (!el || !el.getClientRects().length || el.getBoundingClientRect().width < 8)) {           // element missing or hidden: step skipped
      if (i < steps.length - 1) { i++; return show(); } return end();
    }
    if (el) { hl = el; el.classList.add('tour-hl'); el.scrollIntoView({ block: 'center', behavior: 'instant' }); }
    else { dim = document.createElement('div'); dim.className = 'tour-dim'; document.body.appendChild(dim); }
    box = document.createElement('div'); box.className = 'tour-box'; box.setAttribute('role', 'dialog'); box.setAttribute('aria-modal', 'true'); box.setAttribute('aria-labelledby', 'tour-title');
    box.setAttribute('data-no-i18n', '');
    box.innerHTML = '<h4></h4><p></p><div class="tour-row"><select class="tour-lang"></select><span></span>' +
      (i > 0 ? '<button type="button" data-a="b"></button>' : '') +
      '<button type="button" data-a="x"></button>' +
      '<button type="button" class="p" data-a="n"></button></div>';
    var sel = box.querySelector('.tour-lang'), L = window.AugLang || { names: {}, lang: 'en' }; sel.setAttribute('aria-label', T('Language'));
    Object.keys(L.names).forEach(function (k) { var o = document.createElement('option'); o.value = k; o.textContent = L.names[k]; if (k === L.lang) o.selected = true; sel.appendChild(o); });
    sel.addEventListener('change', function () { try { sessionStorage.setItem('augpilot-tour-resume', '1'); } catch (e) { /* ignore */ } L.set(sel.value); });
    box.querySelector('h4').id = 'tour-title'; box.querySelector('h4').textContent = T(st.t);
    box.querySelector('p').textContent = T(st.b);
    box.querySelector('span').innerHTML = '<bdi dir="ltr">' + (i + 1) + ' / ' + steps.length + '</bdi>';      // digits stay in this order also in right-to-left languages
    var bb = box.querySelector('[data-a="b"]'); if (bb) bb.textContent = T('Back');
    box.querySelector('[data-a="x"]').textContent = T('Skip');
    box.querySelector('[data-a="n"]').textContent = T(i === steps.length - 1 ? 'Finish' : 'Next');
    box.addEventListener('click', function (e) {
      var a = e.target.getAttribute('data-a');
      if (a === 'n') { if (i < steps.length - 1) { i++; show(); } else end(); }
      else if (a === 'b') { i--; show(); }
      else if (a === 'x') end();
    });
    document.body.appendChild(box);
    place(el);
    box.querySelector('button.p').focus();
  }
  function place(el) {
    var bw = box.offsetWidth, bh = box.offsetHeight, W = innerWidth, H = innerHeight, x, y, m = 10, rtl = document.documentElement.dir === 'rtl';
    if (!el) { x = (W - bw) / 2; y = (H - bh) / 2; }
    else {
      var r = el.getBoundingClientRect();
      var vr = { l: Math.max(r.left, 0), t: Math.max(r.top, 0), r: Math.min(r.right, W), b: Math.min(r.bottom, H) };      // the part that is on screen
      var cl = function (v, lo, hi) { return Math.max(lo, Math.min(v, hi)); };
      var cands = [
        { x: cl(rtl ? vr.r - bw : vr.l, m, W - bw - m), y: vr.b + 14 },                      // below
        { x: cl(rtl ? vr.r - bw : vr.l, m, W - bw - m), y: vr.t - bh - 14 },                 // above
        { x: vr.r + 14, y: cl(vr.t, m, H - bh - m) },                      // right
        { x: vr.l - bw - 14, y: cl(vr.t, m, H - bh - m) }                  // left
      ];
      var ok = cands.filter(function (c) { return c.x >= m && c.y >= m && c.x + bw <= W - m && c.y + bh <= H - m; })[0];
      if (ok) { x = ok.x; y = ok.y; }
      else {                                                                 // no free side: the corner of the screen that overlaps least
        var ov = function (c) { return Math.max(0, Math.min(c.x + bw, vr.r) - Math.max(c.x, vr.l)) * Math.max(0, Math.min(c.y + bh, vr.b) - Math.max(c.y, vr.t)); };
        var best = [{ x: m, y: m }, { x: W - bw - m, y: m }, { x: m, y: H - bh - m }, { x: W - bw - m, y: H - bh - m }]
          .sort(function (a, b) { return ov(a) - ov(b); })[0];
        x = best.x; y = best.y;
      }
    }
    x = Math.max(m, Math.min(x, W - bw - m)); y = Math.max(m, Math.min(y, H - bh - m));      // the box always stays inside the screen
    box.style.left = x + 'px'; box.style.top = y + 'px';
  }
  function start() {
    var rd = window.AugLang && window.AugLang.ready ? window.AugLang.ready : Promise.resolve();
    rd.then(start2);
  }
  function start2() {
    steps = ALL.filter(function (st) {                // a step on a child ("#grid > :first-child") stays if its container is there: the child may come later
      if (!st.s) return true; var e = document.querySelector(st.s) || (st.s.indexOf(' > ') > 0 && document.querySelector(st.s.split(' > ')[0]));
      return e && e.getClientRects().length;
    });
    i = 0; show();
  }
  document.addEventListener('keydown', function (e) { if (e.key === 'Escape' && box) end(); });

  function init() {
    var b = document.createElement('button');
    b.className = 'tour-help'; b.type = 'button'; b.textContent = T('Page guide'); b.setAttribute('data-no-i18n', '');
    b.onclick = start;
    var nav = document.querySelector('.sitenav'); if (nav) nav.appendChild(b); else document.body.appendChild(b);
    if (window.AugLang && window.AugLang.ready) window.AugLang.ready.then(function () { b.textContent = T('Page guide'); });
    var resume = false; try { resume = sessionStorage.getItem('augpilot-tour-resume') === '1'; sessionStorage.removeItem('augpilot-tour-resume'); } catch (e) { /* ignore */ }
    if (location.hash === '#guide') { start(); return; }            // immediate opening (tests)
    if (window.self !== window.top) return;
    // first opening of this copy of the tool: the tour starts by itself, in the chosen language (English by default).
    // The "seen" flag is written on the server as soon as the tour appears, so the next opening never shows it again;
    // changing the language inside the tour reloads the page and the tour restarts in the new language.
    fetch('/api/tour').then(function (r) { return r.json(); }).catch(function () { return { seen: true }; }).then(function (j) {
      if (j.seen && !resume) return;
      if (!j.seen) fetch('/api/tour', { method: 'POST' }).catch(function () { /* ignore */ });
      var ready = window.AugLang && window.AugLang.ready ? window.AugLang.ready : Promise.resolve();
      ready.then(function () { b.textContent = T('Page guide'); setTimeout(start, 900); });       // after the dictionary, and leaving the page time to draw itself
    });
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init); else init();
})();
