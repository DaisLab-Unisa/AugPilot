/* home.js - the "What the tool contains" cards and the assistant status (read-only: /api/modalities and /api/assistant/status). */
(function () {
  'use strict';
  var kinds = document.getElementById('home-kinds'), state = document.getElementById('home-state');
  function get(u) { return fetch(u).then(function (r) { if (!r.ok) throw new Error('HTTP ' + r.status); return r.json(); }); }
  function el(tag, cls, text) { var e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; }
  var ABOUT = {
    tabular: 'Tables of data, for example patients or customers. Useful when a class has few examples.',
    ts: 'Series of measurements over time, for example signals or sensors.',
    graph: 'Networks of nodes and links, for example molecules or social networks.'
  };
  Promise.all([
    get('/api/modalities').catch(function () { return null; }),
    get('/api/assistant/status').catch(function () { return null; })
  ]).then(function (r) {
    kinds.textContent = '';
    if (Array.isArray(r[0]) && r[0].length) {
      r[0].filter(function (m) { return (m.n_datasets || 0) > 0 || ((m.counts || {}).executable || 0) > 0; }).forEach(function (m) {
        var c = m.counts || {}, card = el('div', 'kind k-' + m.id);
        card.appendChild(el('h3', null, m.name || m.id));
        card.appendChild(el('p', 'kd', ABOUT[m.id] || ''));
        card.appendChild(el('p', 'kn', (m.n_datasets || 0) > 0
          ? (c.executable || 0) + ' algorithms available, ' + m.n_datasets + ' datasets you can try (the benchmark measurements cover only part of them)'
          : (c.executable || 0) + ' algorithms available. No dataset of this type is on this computer yet: the benchmark measurements are in Benchmarking.'));      // one English text: the dictionary translates it as a whole
        kinds.appendChild(card);
      });
    } else kinds.appendChild(el('p', 'empty', 'Cannot read the list of available data.'));

    state.textContent = '';
    var on = r[1] && r[1].mode === 'online';
    state.appendChild(el('span', 'pill ' + (on ? 'ok' : 'warn'), on ? 'AI assistant available' : 'AI assistant not available'));
    state.appendChild(el('p', null, on ? 'You can use every section.'
      : 'The Guided path, the Catalog and Benchmarking work anyway; the AI assistant is back as soon as the service answers.'));
  });
})();
