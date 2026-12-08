/* shared.js - functions common to the pages: prefill between pages (query string), short descriptions (/api/catalog_info/<modality>),
 * labels and formatting of the dataset statistics (window.Stats) and markdown rendering (window.Md).
 * Exposes window.Prefill, window.CatalogInfo, window.Stats, window.Md, window.Evidence (profiles, contribution bars, "Why?" panel)
 * and window.Upload (upload of the user's own dataset). No mandatory dependency: Md uses marked and DOMPurify if present. */
(function () {
  'use strict';
  var SAFE = /^[A-Za-z0-9_.\-]+$/;

  /* ---------- Prefill ----------
   * Query string format: ?mod=ts&datasets=a,b&algos=x,y  (optional &from=catalog). */
  var Prefill = {
    read: function () {
      var p; try { p = new URLSearchParams(window.location.search); } catch (e) { return null; }
      var mod = p.get('mod');
      var list = function (k) { return (p.get(k) || '').split(',').map(function (x) { return x.trim(); }).filter(function (x) { return SAFE.test(x); }); };
      var datasets = list('datasets'), algos = list('algos');
      if (!mod || !SAFE.test(mod) || (!datasets.length && !algos.length)) return null;
      return { mod: mod, datasets: datasets, algos: algos, from: p.get('from') || '' };
    },
    url: function (page, sel) {
      var q = ['mod=' + encodeURIComponent(sel.mod)];
      if (sel.datasets && sel.datasets.length) q.push('datasets=' + sel.datasets.map(encodeURIComponent).join(','));
      if (sel.algos && sel.algos.length) q.push('algos=' + sel.algos.map(encodeURIComponent).join(','));
      q.push('from=catalog');
      return page + '?' + q.join('&');
    },
    go: function (page, sel) { window.location.href = Prefill.url(page, sel); },
    /* Removes the prefill from the address bar, so that a reload does not apply it again. */
    clean: function () { try { window.history.replaceState(null, '', window.location.pathname); } catch (e) { /* ignore */ } }
  };

  /* ---------- Markdown (marked + DOMPurify, if loaded; otherwise plain text) ---------- */
  var mdHooked = false;
  var Md = {
    available: function () {
      return typeof window.marked !== 'undefined' && typeof window.marked.parse === 'function' &&
        typeof window.DOMPurify !== 'undefined' && typeof window.DOMPurify.sanitize === 'function';
    },
    /* Sanitized HTML, or null if the libraries are missing or fail. */
    html: function (text) {
      if (!Md.available()) return null;
      try {
        if (!mdHooked && window.DOMPurify.addHook) {
          window.DOMPurify.addHook('afterSanitizeAttributes', function (n) {
            if (n.tagName === 'A') { n.setAttribute('target', '_blank'); n.setAttribute('rel', 'noopener noreferrer'); }
          });
          mdHooked = true;
        }
        var raw = window.marked.parse(String(text == null ? '' : text), { gfm: true, breaks: true });
        return window.DOMPurify.sanitize(raw, { USE_PROFILES: { html: true } });
      } catch (e) { return null; }
    },
    /* Puts the text in the element: rendered markdown if possible, plain text otherwise. It can be called several times (streaming). */
    render: function (el, text) {
      var s = String(text == null ? '' : text), h = Md.html(s);
      if (h === null) { el.classList.remove('md'); el.textContent = s; }
      else { el.classList.add('md'); el.innerHTML = h; }
      return el;
    }
  };

  /* ---------- Dataset statistics: readable labels and formatting ---------- */
  var STAT_LABELS = {
    // tabular (catalog_info/datasets_tabular.json)
    n_rows: 'Rows', n_cols: 'Columns', class_column: 'Class column', class_column_is_named_class: 'Column named "class"',
    n_numeric_features: 'Numeric features', n_categorical_features: 'Categorical features',
    n_numeric_low_cardinality_le10: 'Numeric with at most 10 values', n_missing_values: 'Missing values',
    n_classes: 'Classes', class_distribution: 'Class distribution', imbalance_ratio: 'Imbalance ratio',
    // time series
    n_series: 'Series', length_T: 'Length of each series (T)', dims_D: 'Channels (D)', has_labels: 'Has labels',
    value_min: 'Minimum value', value_max: 'Maximum value',
    // graphs
    level: 'Level', n_nodes: 'Nodes', n_edges: 'Edges', n_features: 'Features per node', avg_degree: 'Average degree',
    n_train: 'Training nodes', n_val: 'Validation nodes', n_test: 'Test nodes',
    class_distribution_train: 'Class distribution (training)', imbalance_ratio_train: 'Imbalance ratio (training)',
    n_graphs: 'Graphs', avg_nodes: 'Average nodes per graph', avg_edges: 'Average edges per graph', max_nodes: 'Maximum nodes in a graph',
    // result of analyze_dataset
    rows: 'Rows', columns: 'Columns', column_names: 'Column names', missing_values_total: 'Missing values',
    columns_with_missing: 'Columns with missing values', numeric_columns: 'Numeric columns', categorical_columns: 'Categorical columns',
    duplicate_rows: 'Duplicate rows', label_column: 'Class column', label_column_basis: 'How it was detected',
    class_counts: 'Class distribution', minority_class: 'Minority class', sampled: 'Sample', note: 'Note', warning: 'Warning',
    size_kb: 'Size (KB)', file: 'File', modality: 'Modality', series: 'Series', length: 'Length', channels: 'Channels',
    kind: 'Type', nodes: 'Nodes', edges: 'Edges', features: 'Features', graphs: 'Graphs', mean_nodes: 'Average nodes per graph',
    mean_edges: 'Average edges per graph', arrays: 'Arrays in the file',
    // plans and task status
    stato: 'Status', durata_s: 'Duration (s)', errore: 'Error', algoritmi: 'Algorithms', dataset: 'Dataset', algorithms: 'Algorithms',
    datasets: 'Datasets', epochs: 'Epochs', n_samples: 'Samples to generate', device: 'Device'
  };
  var STAT_HINTS = {
    imbalance_ratio: 'Most frequent class divided by the least frequent: 1 = balanced.',
    imbalance_ratio_train: 'Like the imbalance ratio, computed on the training set only.'
  };
  var STAT_VALUES = { level: { node: 'nodes', graph: 'graphs' } };
  var NUM_FMT = null;
  function numFmt() { if (!NUM_FMT) { try { NUM_FMT = new Intl.NumberFormat('en-US', { maximumFractionDigits: 2 }); } catch (e) { NUM_FMT = { format: String }; } } return NUM_FMT; }
  function isDist(v) {
    if (!v || typeof v !== 'object' || Array.isArray(v)) return false;
    var k = Object.keys(v); if (!k.length) return false;
    return k.every(function (x) { return typeof v[x] === 'number' && isFinite(v[x]) && v[x] >= 0; });
  }
  var Stats = {
    /* Label in English; for unknown keys it cleans up the name (n_foo_bar -> "Foo bar"). */
    label: function (k) {
      if (Object.prototype.hasOwnProperty.call(STAT_LABELS, k)) return STAT_LABELS[k];
      var t = String(k).replace(/^n_/, '').replace(/_+/g, ' ').replace(/([a-z])([A-Z])/g, '$1 $2').trim();
      return t ? t.charAt(0).toUpperCase() + t.slice(1) : String(k);
    },
    hint: function (k) { return STAT_HINTS[k] || ''; },
    /* Text of a simple value (not a distribution). */
    format: function (k, v) {
      if (v === null || v === undefined || v === '') return '–';
      if (typeof v === 'boolean') return window.t ? window.t(v ? 'yes' : 'no') : (v ? 'yes' : 'no');
      if (typeof v === 'number') return numFmt().format(v);
      if (Array.isArray(v)) return v.map(function (x) { return typeof x === 'number' ? numFmt().format(x) : String(x); }).join(', ');
      if (typeof v === 'object') return Object.keys(v).map(function (x) { return x + ': ' + (typeof v[x] === 'number' ? numFmt().format(v[x]) : String(v[x])); }).join(' | ');
      var m = STAT_VALUES[k]; if (m && m[String(v)]) return m[String(v)];
      return String(v);
    },
    isDistribution: isDist,
    /* Horizontal bars with the class label, count and percentage (classes sorted by size). */
    distBars: function (dist) {
      var keys = Object.keys(dist).sort(function (a, b) { return dist[b] - dist[a]; });
      var total = keys.reduce(function (s, x) { return s + dist[x]; }, 0), max = keys.length ? dist[keys[0]] : 0;
      var box = document.createElement('div'); box.className = 'dist'; box.setAttribute('role', 'list');
      var shown = keys.slice(0, 12);
      shown.forEach(function (c) {
        var pct = total ? 100 * dist[c] / total : 0;
        var row = document.createElement('div'); row.className = 'dist-row'; row.setAttribute('role', 'listitem');
        row.title = 'Class ' + c + ': ' + numFmt().format(dist[c]) + ' (' + numFmt().format(pct) + '%)';
        var lab = document.createElement('span'); lab.className = 'dist-lab'; lab.textContent = c;
        var bar = document.createElement('span'); bar.className = 'dist-bar';
        var fill = document.createElement('i'); fill.style.width = Math.max(2, max ? Math.round(100 * dist[c] / max) : 0) + '%'; bar.appendChild(fill);
        var val = document.createElement('span'); val.className = 'dist-val'; val.textContent = numFmt().format(dist[c]) + ' · ' + numFmt().format(pct) + '%';
        row.appendChild(lab); row.appendChild(bar); row.appendChild(val); box.appendChild(row);
      });
      if (keys.length > shown.length) {
        var more = document.createElement('p'); more.className = 'dist-more'; more.textContent = '... and ' + (keys.length - shown.length) + ' more classes';
        box.appendChild(more);
      }
      return box;
    },
    /* <dl> definition list with readable labels. opts.skip = keys to omit, opts.cls = class of the <dl>,
     * opts.maxArray = beyond this length arrays are not shown. Distributions become bars. */
    list: function (obj, opts) {
      opts = opts || {};
      var skip = opts.skip || [], dl = document.createElement('dl'); dl.className = opts.cls || 'ci-stats';
      var order = Object.keys(STAT_LABELS);
      var pos = function (k) { var i = order.indexOf(k); return i < 0 ? 1e6 : i; };
      Object.keys(obj || {}).sort(function (a, b) { return pos(a) - pos(b); }).forEach(function (k) {   // stable sort: known keys first, in the order of the labels
        if (skip.indexOf(k) >= 0) return;
        var v = obj[k];
        if (v === null || v === undefined || v === '') return;
        if (Array.isArray(v) && v.length > (opts.maxArray || 12)) return;
        var dt = document.createElement('dt'); dt.textContent = Stats.label(k);
        var hint = Stats.hint(k); if (hint) dt.title = hint;
        var dd = document.createElement('dd');
        if (isDist(v)) { dd.className = 'dist-dd'; dd.appendChild(Stats.distBars(v)); dt.className = 'dist-dt'; }
        else if (typeof v === 'object' && !Array.isArray(v) && Object.keys(v).length > 12) return;
        else dd.textContent = Stats.format(k, v);
        dl.appendChild(dt); dl.appendChild(dd);
      });
      return dl;
    }
  };

  /* ---------- Short descriptions ---------- */
  var cache = {};
  var EMPTY = { algorithms: {}, datasets: {} };
  var CatalogInfo = {
    NA: 'not documented',
    load: function (mod) {
      if (!cache[mod]) {
        cache[mod] = fetch('/api/catalog_info/' + encodeURIComponent(mod))
          .then(function (r) { return r.ok ? r.json() : EMPTY; })
          .then(function (j) { return { algorithms: (j && j.algorithms) || {}, datasets: (j && j.datasets) || {} }; })
          .catch(function () { return EMPTY; });
      }
      return cache[mod];
    },
    /* Developer notes in the catalog texts (empty-field markers, library and file names, test timings) are not for the user:
     * the sentences that contain them are dropped, and a field left empty is not shown. */
    DEV: /not documented|undocumented|wrapper|FALLBACK|imblearn|imbalanced-learn|README|\.md\b|\bworker\b|envs\/|Algorithms\/|\.py\b|\btorch \d|sklearn \d|\d+(\.\d+)? s on \d+ rows|\bepochs?\b|\bkamino\b.*testdata/i,
    clean: function (t) {
      if (typeof t !== 'string') return null;
      if (window.t) t = window.t(t);               // the sentences are filtered after the translation, so the dictionary still finds the whole text
      t = t.replace(/\s*\([^)]*(?:README|\.md\b|imbalanced-learn|\.py\b)[^)]*\)/g, '');      // a technical remark in brackets goes, the sentence stays
      var out = t.split(/(?<=[.;])\s+/).filter(function (x) { return x.trim() && !CatalogInfo.DEV.test(x); }).join(' ').trim();
      return out || null;
    },
    /* Rows [label, text|null] of an algorithm. */
    algoRows: function (e) {
      e = e || {};
      return [['What it does', e.what], ['When to use it', e.good_for]].map(function (r) {
        return [r[0], CatalogInfo.clean(r[1])];
      });
    },
    unverified: function (e) { return !!e && e.verified === false; },
    /* DOM element with the three rows of an algorithm. */
    algoBlock: function (e) {
      var box = document.createElement('div'); box.className = 'ci';
      CatalogInfo.algoRows(e).forEach(function (r) {
        if (!r[1]) return;                       // an empty field is not shown
        var p = document.createElement('p'); p.className = 'ci-row';
        var b = document.createElement('b'); b.textContent = r[0] + ': '; p.appendChild(b);
        var s = document.createElement('span'); s.textContent = r[1]; p.appendChild(s);
        box.appendChild(p);
      });
      return box;
    },
    /* A short line of text for tooltips. */
    algoTitle: function (e) { return (e && CatalogInfo.clean(e.what)) || ''; },
    /* DOM element with the numbers and 'uses' of a dataset. */
    datasetBlock: function (e) {
      var box = document.createElement('div'); box.className = 'ci';
      var st = e && e.stats && typeof e.stats === 'object' ? e.stats : null;
      var keys = st ? Object.keys(st) : [];
      if (keys.length) {
        box.appendChild(Stats.list(st, { cls: 'ci-stats' }));
      }
      var uses = e && e.uses;
      if (Array.isArray(uses)) uses = uses.join('; ');
      uses = CatalogInfo.clean(uses);
      if (uses) {
        var u = document.createElement('p'); u.className = 'ci-row';
        var b = document.createElement('b'); b.textContent = (window.t ? window.t('Uses') : 'Uses') + ': '; u.appendChild(b);
        var s = document.createElement('span'); s.textContent = uses; u.appendChild(s); box.appendChild(u);
      }
      return box;
    }
  };


  /* ---------- Evidence of the recommender: profiles, contribution bars, "Why?" panel ----------
   * Used by the Guided path and the Copilot (same rendering). The data are those of recommend_algorithms / explain_recommendation
   * (assistant/recommender.py, assistant/tools.py): nothing is computed here, it is only formatted. Styles: site.css (.evx). */
  function el(tag, cls, text) { var e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined && text !== null) e.textContent = text; return e; }
  /* scores, contributions and differences: already on a 0-100 scale from the recommender (raw metrics stay with n3) */
  function sc(v) { return (v === null || v === undefined || !isFinite(v)) ? '–' : Number(v).toLocaleString((window.AugLang && window.AugLang.lang) || 'en', { minimumFractionDigits: 1, maximumFractionDigits: 1 }); }
  function n3(v) { return (v === null || v === undefined || !isFinite(v)) ? '–' : Number(v).toFixed(3); }
  function pct(v) { return (v === null || v === undefined || !isFinite(v)) ? '–' : Math.round(100 * v) + '%'; }
  var AXES = ['utility', 'fidelity', 'diversity', 'privacy', 'speed'];
  function tt(s) { return window.t ? window.t(s) : s; }                       // texts built here go through the same dictionary as the page
  var AXIS_LABEL = {};
  [['utility', 'Utility'], ['fidelity', 'Fidelity'], ['diversity', 'Diversity'], ['privacy', 'Privacy'], ['speed', 'Speed']].forEach(function (x) {
    Object.defineProperty(AXIS_LABEL, x[0], { enumerable: true, get: function () { return tt(x[1]); } });   // translated when read, after the dictionary is loaded
  });
  var AXIS_HINT = {
    utility: 'How much the generated data helps a classifier (TRTR vs TR+S).',
    fidelity: 'How closely the generated data resembles the real data.',
    diversity: 'How well the generated data covers the variety of the real data.',
    privacy: 'How far the generated data stays from individual real records.',
    speed: 'Percentile of the run time: faster means higher.'
  };
  var PROFILES = [['balanced', 'Balanced'], ['utility', 'Utility'], ['fidelity', 'Fidelity'], ['diversity', 'Diversity'], ['privacy', 'Privacy'], ['speed', 'Speed']];
  var DIR_TXT = { lower: 'lower is better', higher: 'higher is better', target1: 'ideal is 1', neutral: 'not rankable' };
  var Evidence = {
    AXES: AXES, AXIS_LABEL: AXIS_LABEL, PROFILES: PROFILES,
    profileLabel: function (p) { var f = PROFILES.filter(function (x) { return x[0] === p; })[0]; return f ? tt(f[1]) : String(p || ''); },
    /* When the recommendation does not come from the KB (evidence === 'nessuna') or the explanation does not exist. */
    fallbackNote: function (method) {
      var d = el('div', 'evx-fallback'); d.setAttribute('role', 'note');
      d.appendChild(el('b', null, 'No benchmark evidence. '));
      d.appendChild(document.createTextNode('This recommendation is a fallback: it ranks the algorithms using the older available results or the runs alone, ' +
        'but there is no score measured by the benchmark for this modality, so there is nothing to break down or explain.'));
      if (method) { var m = el('details', 'evx-more'); m.appendChild(el('summary', null, 'How it was ranked')); m.appendChild(el('p', null, method)); d.appendChild(m); }
      return d;
    },
    /* Stacked bar of the contributions per axis: total length = score (sum of the contributions), scale 0..100.
     * The legend is also the table of the numbers: weight, axis score, contribution. */
    contribBars: function (item, weights) {
      var contrib = (item && item.contributions) || {}, ax = (item && item.axis_scores) || {}, w = weights || {};
      var axes = AXES.filter(function (a) { return contrib[a] !== undefined && contrib[a] !== null; });
      var score = item && typeof item.score === 'number' ? item.score : axes.reduce(function (t, a) { return t + (contrib[a] || 0); }, 0);
      var box = el('div', 'evx-contrib');
      if (!axes.length) { box.appendChild(el('p', 'evx-empty', 'No per-axis contribution in this result.')); return box; }
      var track = el('div', 'evx-track'); track.setAttribute('role', 'img');
      track.setAttribute('aria-label', 'Score ' + sc(score) + ' out of 100: ' + axes.map(function (a) { return AXIS_LABEL[a] + ' ' + sc(contrib[a]); }).join(', '));
      axes.forEach(function (a) {
        var seg = el('span', 'evx-seg evx-' + a); seg.style.width = Math.max(0, contrib[a]) + '%';
        seg.title = AXIS_LABEL[a] + ': ' + tt('weight') + ' ' + pct(w[a]) + ' × ' + tt('score') + ' ' + sc(ax[a]) + ' = ' + sc(contrib[a]);
        if (contrib[a] >= 10) seg.appendChild(el('span', 'evx-seg-t', sc(contrib[a])));
        track.appendChild(seg);
      });
      box.appendChild(track);
      var scale = el('div', 'evx-scale'); scale.setAttribute('aria-hidden', 'true');
      ['0', '0.5', '1'].forEach(function (t) { scale.appendChild(el('span', null, t)); });
      box.appendChild(scale);
      var tbl = el('table', 'evx-legend');
      tbl.appendChild(el('caption', 'evx-sr', 'Contributions by axis: profile weight, axis score (0-1 percentile among the measured algorithms) and contribution'));
      var head = el('tr'); ['Axis', 'Weight', 'Score', 'Contribution'].forEach(function (t) { var th = el('th', null, t); th.scope = 'col'; head.appendChild(th); });
      var thead = el('thead'); thead.appendChild(head); tbl.appendChild(thead);
      var tb = el('tbody');
      axes.forEach(function (a) {
        var tr = el('tr'), th = el('th'); th.scope = 'row';
        var sw = el('i', 'evx-sw evx-' + a); sw.setAttribute('aria-hidden', 'true'); th.appendChild(sw);
        var nm = el('span', null, AXIS_LABEL[a]); nm.title = AXIS_HINT[a]; th.appendChild(nm); tr.appendChild(th);
        [pct(w[a]), sc(ax[a]), sc(contrib[a])].forEach(function (t) { tr.appendChild(el('td', null, t)); });
        tb.appendChild(tr);
      });
      var tot = el('tr', 'evx-total'); var tth = el('th', null, 'Score (sum)'); tth.scope = 'row'; tot.appendChild(tth); tot.appendChild(el('td')); tot.appendChild(el('td'));
      tot.appendChild(el('td', null, sc(score))); tb.appendChild(tot);
      tbl.appendChild(tb); box.appendChild(tbl);
      var miss = AXES.filter(function (a) { return axes.indexOf(a) < 0; });
      if (miss.length) box.appendChild(el('p', 'evx-note', 'Axes without measurements (removed from the score, weights renormalized): ' + miss.map(function (a) { return AXIS_LABEL[a]; }).join(', ') + '.'));
      return box;
    },
    /* Legend of the axis colors (for the small bars of a list, where there is no table). */
    axisLegend: function (weights) {
      var w = weights || {}, ul = el('ul', 'evx-axleg'); ul.setAttribute('aria-label', 'Axis colors');
      AXES.filter(function (a) { return w[a] !== undefined; }).forEach(function (a) {
        var li = el('li'); var sw = el('i', 'evx-sw evx-' + a); sw.setAttribute('aria-hidden', 'true'); li.appendChild(sw);
        li.appendChild(document.createTextNode(AXIS_LABEL[a] + ' (' + tt('weight') + ' ' + pct(w[a]) + ')')); li.title = AXIS_HINT[a]; ul.appendChild(li);
      });
      return ul;
    },
    /* List of warnings (null if there are none). */
    warnings: function (list) {
      list = (list || []).filter(Boolean); if (!list.length) return null;
      var ul = el('ul', 'evx-warn'); list.forEach(function (t) { ul.appendChild(el('li', null, String(t))); }); return ul;
    },
    /* "Why?" panel. `expl` = result of explain_recommendation (or {error, method} without evidence);
     * `fallback` = entry of the recommend_algorithms ranking, used to show at least the contributions when the full explanation is not there;
     * `ctx` = {evidence, method, weights} from the result of recommend_algorithms. */
    explainPanel: function (expl, fallback, ctx) {
      var root = el('section', 'evx-panel'); root.setAttribute('aria-label', 'Why this recommendation');
      ctx = ctx || {};
      if (!expl || expl.error) {
        var noEv = ctx.evidence === 'nessuna' || (expl && /nessuna prova|no evidence|no benchmark evidence/i.test(expl.error || ''));
        if (noEv) { root.appendChild(Evidence.fallbackNote((expl && expl.method) || ctx.method)); return root; }
        if (fallback && fallback.contributions) {
          root.appendChild(el('p', 'evx-note', (expl && expl.error ? expl.error + ' ' : '') + 'Showing only what the recommendation already contains: the per-axis contributions.'));
          root.appendChild(Evidence.contribBars(fallback, ctx.weights));
          var wf = Evidence.warnings(fallback.warnings); if (wf) root.appendChild(wf);
        } else root.appendChild(el('div', 'evx-fallback', (expl && expl.error) || 'No explanation available.'));
        return root;
      }
      var head = el('div', 'evx-head');
      head.appendChild(el('b', null, expl.name || expl.algorithm));
      head.appendChild(el('span', 'evx-tag', '#' + expl.rank + ' ' + tt('of') + ' ' + expl.n_ranked));
      head.appendChild(el('span', 'evx-tag', tt('profile') + ' ' + Evidence.profileLabel(expl.profile)));
      head.appendChild(el('span', 'evx-tag', tt('score') + ' ' + sc(expl.score)));
      root.appendChild(head);
      root.appendChild(el('p', 'evx-note', 'Scope: ' + (expl.scope || '–') + '.'));
      root.appendChild(Evidence.contribBars(expl, expl.weights));
      var ax = expl.axis_scores || {}, ranked = AXES.filter(function (a) { return typeof ax[a] === 'number' && expl.weights && expl.weights[a] !== undefined; })
        .sort(function (a, b) { return ax[b] - ax[a]; });
      if (ranked.length > 2) root.appendChild(el('p', 'evx-sum', 'Strongest on ' + AXIS_LABEL[ranked[0]] + ' and ' + AXIS_LABEL[ranked[1]] + ', weakest on ' + AXIS_LABEL[ranked[ranked.length - 1]] + '.'));
      var more = el('details', 'evx-more'); more.appendChild(el('summary', null, 'Technical details'));
      function metricList(title, arr) {
        var d = el('div', 'evx-col'); d.appendChild(el('h4', null, title));
        if (!arr || !arr.length) { d.appendChild(el('p', 'evx-empty', 'no metrics')); return d; }
        var ul = el('ul', 'evx-metrics');
        arr.forEach(function (m) {
          var li = el('li'); li.appendChild(el('code', null, m.metric));
          li.appendChild(el('span', 'evx-ax', AXIS_LABEL[m.axis] || m.axis || ''));
          li.appendChild(el('span', 'evx-v', tt('score') + ' ' + sc(m.score) + (m.value !== undefined && m.value !== null ? ' · ' + tt('value') + ' ' + n3(m.value) : '')));
          li.title = DIR_TXT[m.direction] || '';
          ul.appendChild(li);
        });
        d.appendChild(ul); return d;
      }
      var two = el('div', 'evx-two');
      two.appendChild(metricList('Strongest metrics', expl.strongest_metrics));
      two.appendChild(metricList('Weakest metrics', expl.weakest_metrics));
      more.appendChild(two);
      var cmp = expl.comparison || [];
      var cs = el('div', 'evx-sec'); cs.appendChild(el('h4', null, 'Comparison with the next ranked'));
      if (!cmp.length) cs.appendChild(el('p', 'evx-empty', 'No other ranked algorithm to compare with.'));
      cmp.forEach(function (c) {
        var row = el('div', 'evx-cmp');
        var diff = c.score_diff;
        row.appendChild(el('b', null, '#' + c.rank + ' ' + (c.name || c.algorithm)));
        row.appendChild(el('span', null, ' score ' + sc(c.score) + ' (' + (diff >= 0 ? (expl.name || expl.algorithm) + ' is ahead by ' + sc(diff) : 'is ahead by ' + sc(-diff)) + ')'));
        var d = c.contribution_diff_by_axis || {};
        var parts = Object.keys(d).map(function (a) { var v = d[a]; return (AXIS_LABEL[a] || a) + ' ' + (v >= 0 ? '+' : '−') + sc(Math.abs(v)); });
        if (parts.length) row.appendChild(el('div', 'evx-note', 'Contribution difference (this − the other): ' + parts.join(', ') + '.'));
        cs.appendChild(row);
      });
      more.appendChild(cs);
      var ds = el('div', 'evx-sec'); ds.appendChild(el('h4', null, 'Datasets used as evidence'));
      var sim = expl.similar_datasets || [];
      if (sim.length) {
        var t = el('table', 'evx-sim'); var th = el('tr'); ['Similar dataset', 'Distance', 'Weight'].forEach(function (x) { var c = el('th', null, x); c.scope = 'col'; th.appendChild(c); });
        var thead = el('thead'); thead.appendChild(th); t.appendChild(thead);
        var tb = el('tbody'); sim.forEach(function (x) { var r = el('tr'); r.appendChild(el('td', null, x.dataset)); r.appendChild(el('td', null, n3(x.distance))); r.appendChild(el('td', null, pct(x.weight))); tb.appendChild(r); });
        t.appendChild(tb); ds.appendChild(t);
        ds.appendChild(el('p', 'evx-note', 'The dataset is not in the benchmark: the score is the weighted average (1/distance) of the closest datasets by standardized meta-features.'));
      } else ds.appendChild(el('p', null, 'The dataset is in the benchmark: the score uses its runs (' + 'runs: ' + (expl.n_runs || '?') + ', seeds: ' + (expl.n_seeds || '?') + ').'));
      more.appendChild(ds);
      root.appendChild(more);
      var w = Evidence.warnings(expl.warnings);
      if (w) { var ws = el('div', 'evx-sec'); ws.appendChild(el('h4', null, 'Warnings')); ws.appendChild(w); root.appendChild(ws); }
      if (expl.note) root.appendChild(el('p', 'evx-note', expl.note));
      return root;
    }
  };

  /* ---------- Upload of the user's own dataset (POST /api/datasets/upload) ----------
   * Upload.box(modality, onDone) -> element. Tabular: CSV with the class in the last column; time series: .npz with `data` (N,T,D)
   * and optional `labels`; graphs: no upload (the interface says so). */
  var Upload = {
    MAX_MB: 50,
    accept: function (mod) { return mod === 'tabular' ? '.csv' : mod === 'ts' ? '.npz' : ''; },
    help: function (mod) {
      if (mod === 'tabular') return 'CSV with a header row, comma separator and the class in the last column. Maximum 50 MB. The file is used as is.';
      if (mod === 'ts') return '.npz file with the "data" array of shape (N series, T time steps, D channels) and, optionally, "labels" of shape (N). Maximum 50 MB.';
      return 'For graphs there is no upload: use the datasets already on disk.';
    },
    send: function (mod, file) {
      var fd = new FormData(); fd.append('modality', mod); fd.append('file', file);
      return fetch('/api/datasets/upload', { method: 'POST', body: fd }).then(function (r) {
        return r.json().catch(function () { return {}; }).then(function (j) {
          if (!r.ok || !j.ok) throw new Error(j.error || ('HTTP ' + r.status));
          return j.dataset;
        });
      });
    },
    box: function (mod, onDone) {
      var box = el('div', 'evx-upload');
      box.appendChild(el('h4', null, 'Upload your own dataset'));
      box.appendChild(el('p', 'evx-note', Upload.help(mod)));
      if (mod !== 'tabular' && mod !== 'ts') return box;
      var id = 'up-' + Math.random().toString(36).slice(2, 8);
      var lab = el('label', 'evx-sr', 'Dataset file (' + Upload.accept(mod) + ')'); lab.htmlFor = id;
      var inp = document.createElement('input'); inp.type = 'file'; inp.id = id; inp.accept = Upload.accept(mod);
      var btn = el('button', 'evx-btn', 'Upload'); btn.type = 'button';
      var msg = el('div', 'evx-upmsg'); msg.setAttribute('role', 'status');
      if (Upload.last && Upload.last.mod === mod) { msg.className = 'evx-upmsg ok'; msg.textContent = Upload.last.text; }  // the card is redrawn after the upload: the message stays
      btn.addEventListener('click', function () {
        var f = inp.files && inp.files[0];
        if (!f) { msg.className = 'evx-upmsg bad'; msg.textContent = 'Choose a ' + Upload.accept(mod) + ' file first.'; return; }
        if (f.size > Upload.MAX_MB * 1024 * 1024) { msg.className = 'evx-upmsg bad'; msg.textContent = 'File too large: maximum ' + Upload.MAX_MB + ' MB.'; return; }
        btn.disabled = true; msg.className = 'evx-upmsg'; msg.textContent = 'Uploading and checking the file...';
        Upload.send(mod, f).then(function (d) {
          var v = d.validation || {};
          msg.className = 'evx-upmsg ok';
          msg.textContent = 'Uploaded as "' + d.name + '"' + (d.renamed ? ' (name already in use: a suffix was added)' : '') + '. ' +
            (mod === 'tabular' ? v.rows + ' rows, ' + v.columns + ' columns, ' + v.n_classes + ' classes.' : v.series + ' series, T=' + v.length + ', D=' + v.channels + '.') +
            ((v.warnings || []).length ? ' Warning: ' + v.warnings.join(' ') : '');
          inp.value = ''; fname.textContent = tt('No file chosen'); Upload.last = { mod: mod, text: msg.textContent };
          if (onDone) onDone(d);
        }).catch(function (e) { msg.className = 'evx-upmsg bad'; msg.textContent = 'Not uploaded: ' + e.message; })
          .then(function () { btn.disabled = false; });
      });
      // the browser's own "Choose File / No file chosen" is not translated: hidden input, our button and file name instead
      inp.style.display = 'none';
      var tt = function (s) { return window.t ? window.t(s) : s; };
      var pick = el('button', 'evx-btn', tt('Choose file')); pick.type = 'button'; pick.setAttribute('data-no-i18n', '');
      var fname = el('span', 'evx-note', tt('No file chosen')); fname.setAttribute('data-no-i18n', '');
      pick.addEventListener('click', function () { inp.click(); });
      inp.addEventListener('change', function () { fname.textContent = inp.files && inp.files[0] ? inp.files[0].name : tt('No file chosen'); });
      var row = el('div', 'evx-uprow'); row.appendChild(lab); row.appendChild(inp); row.appendChild(pick); row.appendChild(fname); row.appendChild(btn);
      box.appendChild(row); box.appendChild(msg);
      return box;
    }
  };

  window.Evidence = Evidence;
  window.Upload = Upload;
  window.Prefill = Prefill;
  window.CatalogInfo = CatalogInfo;
  window.Stats = Stats;
  window.Md = Md;
})();
