/* theme.js - light/dark switch for every page.
 * The page styles choose their palette with @media (prefers-color-scheme: dark). This script keeps that default (the system
 * setting) until the user presses the button; then it switches those @media rules on or off, so no stylesheet needs to change.
 * The choice is stored in localStorage ('augpilot_theme': 'light' or 'dark'). */
(function () {
  'use strict';
  var KEY = 'augpilot_theme', root = document.documentElement;
  var saved = null;
  try { saved = localStorage.getItem(KEY); } catch (e) { /* storage not available */ }
  if (saved !== 'light' && saved !== 'dark') saved = null;
  var original = new WeakMap();                    // CSSMediaRule -> its original media text

  function eachRule(list, fn) {
    for (var i = 0; i < list.length; i++) {
      var r = list[i];
      if (r.type === 4 && /prefers-color-scheme\s*:\s*dark/.test(r.media.mediaText + (original.get(r) || ''))) fn(r);
      else if (r.cssRules && r.type !== 4) eachRule(r.cssRules, fn);
    }
  }
  function apply(mode) {
    Array.prototype.forEach.call(document.styleSheets, function (sh) {
      var rules; try { rules = sh.cssRules; } catch (e) { return; }      // a cross-origin sheet (icons) cannot be read
      eachRule(rules, function (r) {
        if (!original.has(r)) original.set(r, r.media.mediaText);
        r.media.mediaText = mode === 'dark' ? 'all' : mode === 'light' ? 'not all' : original.get(r);
      });
    });
    if (mode) root.setAttribute('data-theme', mode); else root.removeAttribute('data-theme');
    root.style.colorScheme = mode || '';
  }
  function current() {
    return saved || (window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light');
  }
  function button() {
    var nav = document.querySelector('.sitenav');
    if (!nav || nav.querySelector('.sn-theme')) return;
    var b = document.createElement('button');
    b.type = 'button'; b.className = 'sn-theme'; b.setAttribute('data-no-i18n', '');
    function label() {
      var dark = current() === 'dark';
      b.textContent = window.t ? window.t(dark ? 'Light mode' : 'Dark mode') : (dark ? 'Light mode' : 'Dark mode');
      b.setAttribute('aria-pressed', String(dark));
    }
    b.addEventListener('click', function () {
      saved = current() === 'dark' ? 'light' : 'dark';
      try { localStorage.setItem(KEY, saved); } catch (e) { /* ignore */ }
      apply(saved);
      label();
      if (location.pathname === '/evidence') location.reload();            // the charts take their colours when they are drawn
    });
    nav.appendChild(b);
    label();
    window.addEventListener('load', function () { if (window.AugLang && window.AugLang.ready) window.AugLang.ready.then(label); });   // i18n.js may load after this script
    if (window.AugLang && window.AugLang.ready) window.AugLang.ready.then(label);        // after the translator has loaded its dictionary
  }
  function init() { apply(saved); button(); }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init); else init();
  window.addEventListener('load', function () { apply(saved); });
})();
