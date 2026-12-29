// The results site's behaviour. Every comparison is already in the page (written by `synaptext site`); this module adds
// the filters, "Expand all", the row drawer (runs and setup, from data/site.json) and the control charts.
import { drawCharts } from './charts.js';

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
const el = (tag, attrs = {}, ...kids) => {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) if (v != null) e.setAttribute(k, v);
  for (const k of kids.flat()) if (k != null) e.append(k instanceof Node ? k : document.createTextNode(String(k)));
  return e;
};

// ---- filters --------------------------------------------------------------------------------------------------
function applyFilters() {
  const f = Object.fromEntries($$('[data-filter]').map((i) => [i.dataset.filter, i.value.trim().toLowerCase()]));
  const active = Object.values(f).some(Boolean);
  let shown = 0, total = 0;
  for (const tr of $$('table.rows tbody tr')) {
    total++;
    const ok = (!f.family || tr.dataset.family === f.family) && (!f.dataset || tr.dataset.dataset.toLowerCase() === f.dataset)
      && (!f.metric || tr.dataset.metric.toLowerCase() === f.metric) && (!f.q || tr.dataset.search.includes(f.q));
    tr.hidden = !ok;
    if (ok) shown++;
  }
  for (const d of $$('details.exp')) {
    const n = $$('tbody tr', d).filter((tr) => !tr.hidden).length;
    d.hidden = n === 0;
    if (active && n > 0) d.open = true;
  }
  for (const s of $$('#measured section.family, #audit section.family')) s.hidden = $$('details.exp', s).every((d) => d.hidden);
  const out = $('.filters .shown');
  if (out) out.textContent = active ? `${shown} of ${total} rows shown` : '';
}
$$('[data-filter]').forEach((i) => i.addEventListener(i.tagName === 'INPUT' ? 'input' : 'change', applyFilters));

const expand = $('[data-expand]');
if (expand) {
  expand.addEventListener('click', () => {
    const open = expand.textContent === 'Expand all';
    $$('details.exp').forEach((d) => { if (!d.hidden) d.open = open; });
    expand.textContent = open ? 'Collapse all' : 'Expand all';
  });
}

// ---- copy BibTeX ----------------------------------------------------------------------------------------------
$$('[data-copy]').forEach((b) => b.addEventListener('click', async () => {
  const pre = document.getElementById(b.dataset.copy);
  let ok = false;
  try { await navigator.clipboard.writeText(pre.textContent); ok = true; } catch { getSelection().selectAllChildren(pre); }
  b.textContent = ok ? 'Copied' : 'Selected: copy with your keyboard';
  setTimeout(() => { b.textContent = 'Copy BibTeX'; }, 2000);
}));

// ---- data and drawer ------------------------------------------------------------------------------------------
// site.json carries the measured side only: no published value, gap or tolerance reaches the page.
const fmt = (v, d = 4) => (v == null ? '—' : String(+(+v).toFixed(d)));
const duration = (s) => {
  if (s == null) return null;
  const h = Math.floor(s / 3600), m = Math.round((s % 3600) / 60);
  return h ? `${h} h ${m} min` : `${m} min`;
};

// "owner/repo@sha" (or "name: owner/repo@sha") as a link to that commit of the upstream code on GitHub.
const pinLink = (u) => {
  const m = /([\w.-]+\/[\w.-]+)@([0-9a-f]{7,40})/.exec(u);
  return m ? el('a', { href: `https://github.com/${m[1]}/tree/${m[2]}` }, el('code', {}, u)) : el('code', {}, u);
};

// Text with `code` in backticks (setup notes, written in Markdown) as nodes.
const withCode = (t) => t.split(/`([^`]+)`/).map((x, i) => (i % 2 ? el('code', {}, x) : x));

let site = null;
const drawer = $('#drawer');
let lastFocus = null;

function closeDrawer() {
  drawer.hidden = true;
  if (location.hash.startsWith('#c-')) history.replaceState(null, '', location.pathname + location.search);
  if (lastFocus) lastFocus.focus();
}

function openDrawer(id, push = true) {
  if (!site) return;
  const r = site.rows.find((x) => x.id === id);
  if (!r) return;
  lastFocus = document.activeElement;
  $('#drawer-title').textContent = `${r.name ?? r.experiment ?? '—'} · ${r.metric} · ${r.condition_text}`;
  const body = $('.drawer-body', drawer);
  body.replaceChildren();
  const rec = r.record ? site.records[r.record] : null;
  const repo = site.repository;
  const link = (href, text) => (href ? el('a', { href }, text) : text);
  const github = (path) => (repo && path ? `${repo}/blob/main/${path}` : null);

  body.append(el('p', {}, r.method_label, el('br'), el('small', {}, `${r.family_name} · `, el('code', {}, r.id))));

  const dl = el('dl');
  const item = (k, ...v) => { if (v.some((x) => x != null && x !== '')) dl.append(el('dt', {}, k), el('dd', {}, ...v)); };
  item('Measured', r.measured == null ? 'not yet run' : fmt(r.measured),
    r.seed_sd != null ? ` ± ${fmt(r.seed_sd)}` : null,
    r.seeds && r.seeds > 1 ? (r.seed_sd != null ? ` (mean ± SD over ${r.seeds} seeds)` : ` (from ${r.seeds} seeds; the record gives no SD)`) : null);
  item('Data', r.dataset, rec?.dataset ? el('br') : null, rec?.dataset ? el('small', {}, rec.dataset) : null);
  item('Held-out unit', [r.held_out_unit, r.n].filter(Boolean).join(' · '));
  if (rec) {
    // One record can hold values with other held-out units, or from one seed: its split and seeds are not theirs.
    item('Split', r.record_split !== false && rec.split.length ? el('ul', {}, rec.split.map(([k, v]) => el('li', {}, el('code', {}, k), `: ${v}`))) : null);
    item('Upstream code', rec.upstream.length ? el('ul', {}, rec.upstream.map((u) => el('li', {}, pinLink(u)))) : null,
      rec.upstream_lock ? ['the record names no commit; the pinned commits are in ', link(github(rec.upstream_lock), el('code', {}, rec.upstream_lock))] : null);
    item('Pipeline', rec.pipeline);
    item('Our patches', rec.patches.length ? el('ul', {}, rec.patches.map((p) => el('li', {}, el('code', {}, p)))) : `the record has no list of patches${/\bpatch/i.test(rec.pipeline ?? '') ? '; its pipeline names one' : ''}`);
    item('Seeds', rec.seeds && !(r.measured_only && r.seeds == null) ? rec.seeds.join(', ') : null);
    item('Hardware', rec.hardware ?? 'not in the record',
      r.measured_only && rec.hardware ? el('small', {}, ' (of all the runs in the record, not of this value alone)') : null);
    item('Wall time', duration(rec.wall_secs) ?? 'no total in the record');
  }
  const inRecord = r.setup_notes_in_record
    ? el('small', {}, `${r.setup_notes_in_record} more ${r.setup_notes_in_record === 1 ? 'note cites' : 'notes cite'} a paper, a table or figure, or a published value; ${r.setup_notes_in_record === 1 ? 'it is' : 'they are'} in ${r.measured_only ? 'pipeline/experiments.toml' : 'results/index.json'}.`)
    : null;
  item('Setup notes', r.setup_notes?.length ? el('ul', {}, r.setup_notes.map((x) => el('li', {}, withCode(x)))) : null, inRecord);
  body.append(dl);

  body.append(el('h3', {}, `Runs (${r.runs.length})`));
  if (r.runs.length) {
    const t = el('table', {}, el('thead', {}, el('tr', {}, ['Run', 'Date (UTC)', 'Commit', 'Measured'].map((h) => el('th', {}, h)))));
    const tb = el('tbody');
    for (const x of r.runs) {
      const xr = site.records[x.record];
      tb.append(el('tr', { class: x.run_id === r.run_id ? 'shown' : null },
        el('td', {}, link(github(xr?.source_path), el('code', {}, x.run_id))),
        el('td', {}, (x.date || '').slice(0, 10) || '—'),
        el('td', {}, x.commit ? el('code', {}, x.commit.replace(/^([0-9a-f]{7})[0-9a-f]+/, '$1')) : '—'),
        el('td', { class: 'r' }, fmt(x.measured))));
    }
    t.append(tb);
    // The commit is not linked: a record names a commit of the repository its run was made in, so far always the
    // development repository, which is private.
    body.append(t, el('p', {}, el('small', {}, r.run_id ? 'The marked run is the one the row shows. ' : 'No run is shown yet. ',
      'A run made in the development repository names a commit of that repository, not of this one: see ', el('a', { href: 'docs/provenance.html' }, 'Provenance'), '.')));
  } else {
    body.append(el('p', {}, 'No run has written a record for this value yet.'));
  }

  if (rec) body.append(el('h3', {}, 'Record'), el('p', {}, link(github(rec.source_path), el('code', {}, rec.source_path))));
  const cite = `Synaptext${site.commit ? `, commit ${site.commit.slice(0, 7)}` : ''}, ${r.experiment} ${r.method} ${r.metric} (${r.condition_text})${r.run_id ? `, run ${r.run_id}` : ''}.`;
  body.append(el('h3', {}, 'Cite this value'), el('p', { class: 'cite' }, cite));

  drawer.hidden = false;
  $('[data-close]', drawer).focus();
  if (push) history.replaceState(null, '', `#c-${encodeURIComponent(id)}`);
}

document.addEventListener('click', (ev) => {
  const b = ev.target.closest('[data-open]');
  const tr = ev.target.closest('table.rows tbody tr');
  if (b) openDrawer(b.dataset.open);
  else if (tr && !ev.target.closest('a')) openDrawer(tr.dataset.id);
  else if (ev.target.closest('[data-close]')) closeDrawer();
});
document.addEventListener('keydown', (ev) => {
  if (ev.key === 'Escape' && !drawer.hidden) closeDrawer();
  const tr = ev.target.closest?.('table.rows tbody tr');
  if (tr && ev.key === 'Enter') openDrawer(tr.dataset.id);
});

fetch('data/site.json').then((r) => {
  if (!r.ok) throw new Error(`data/site.json: HTTP ${r.status}`);
  return r.json();
}).then((data) => {
  site = data;
  if (location.hash.startsWith('#c-')) {
    const id = decodeURIComponent(location.hash.slice(3));
    const tr = $$('table.rows tbody tr').find((x) => x.dataset.id === id);
    if (tr) { tr.closest('details').open = true; tr.scrollIntoView({ block: 'center' }); }
    openDrawer(id, false);
  }
  return drawCharts(data);
}).catch((e) => {
  for (const f of $$('figure[data-chart]')) f.append(el('p', { class: 'sub' }, 'The chart data did not load. The values are in the tables above or in the run records.'));
  console.error(e);
});
