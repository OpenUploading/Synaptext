// The control charts of the results site. Each reads data/site.json: the measured rows and,
// where a chart needs cells that are not rows, the cells `synaptext site` took from the run records. Measured values and
// our own controls only (chance, permutation nulls, noise and shuffled input). Titles are descriptive, captions are
// numbers, and every chart names its data in a footer. Lines join ordered values with straight segments; bars are
// ±1 SD across seeds, never confidence intervals.
import d3 from '../vendor/d3/d3.js';

const ACC = 'var(--accent)', SEC = 'var(--second)';
const pct = d3.format('.1%'), pct0 = d3.format('.0%'), f3 = d3.format('.3f'), f2 = d3.format('.2f');
const sgn = (v, d = 1) => (v > 0 ? '+' : v < 0 ? '−' : '') + Math.abs(v).toFixed(d);
const CHANCE4 = 0.25; // four classes in the inner-speech data

export async function drawCharts(site) {
  const rows = site.rows;
  const row = (exp, cond, metric) => rows.find((r) => r.experiment === exp && r.condition === cond && r.metric === metric);
  const val = (exp, cond, metric, field = 'measured') => { const r = row(exp, cond, metric); return r && r[field] != null ? +r[field] : null; };
  // An experiment's display name (`name` in site.json), the id only while it has none.
  const name = (exp) => rows.find((r) => r.experiment === exp)?.name ?? exp;
  const ctx = { site, rows, row, val, name };
  for (const fig of document.querySelectorAll('figure[data-chart]')) {
    const draw = CHARTS[fig.dataset.chart];
    if (!draw) continue;
    try {
      await draw(fig, ctx);
    } catch (e) {
      fig.append(Object.assign(document.createElement('p'), { className: 'sub', textContent: 'This chart could not be drawn. Its values are in the tables above or in data/site.json.' }));
      console.error(fig.dataset.chart, e);
    }
  }
}

// ---- pieces ---------------------------------------------------------------------------------------------------
function caption(fig, text) {
  const p = document.createElement('p');
  p.textContent = text;
  fig.querySelector('figcaption').append(p);
}
// "Data: E1.1 · run 2026…-h1 · commit 431a2e7 · CSV", one entry per experiment, from the run each row shows.
function foot(fig, ctx, exps, extra = []) {
  const div = document.createElement('div');
  div.className = 'data-foot';
  const parts = exps.map((e) => {
    const rs = ctx.rows.filter((r) => r.experiment === e && r.run_id);
    const runs = [...new Set(rs.map((r) => r.run_id))], commits = [...new Set(rs.map((r) => r.commit).filter(Boolean).map((x) => x.slice(0, 7)))];
    return `${e} · run ${runs.join(', ') || '—'}${commits.length ? ` · commit ${commits.join(', ')}` : ''}`;
  }).concat(extra);
  div.append(`Data: ${parts.join('; ')} · `);
  const a = document.createElement('a');
  a.href = 'data/measured.csv';
  a.textContent = 'CSV';
  div.append(a);
  fig.append(div);
}
function legend(host, items) {
  const lg = d3.select(host).append('div').attr('class', 'legend');
  for (const [label, color, kind] of items) {
    const s = lg.append('span');
    s.append('i').attr('class', kind || null).style('background', color).style('color', color);
    s.append('span').text(label);
  }
}
const widthOf = (el) => Math.max(160, el.getBoundingClientRect().width || 480);

// Rows of marks on one horizontal value axis. rows: [{label, sub, pts: [{v, e, color, ring, small, text}]}].
// Shared domain; optional dashed reference line and grey band. Value labels go right of the row's marks, or with
// valueCol in a column at the right edge. With `stack`, a chart too narrow for its label column has each row's label and
// sub line above the marks.
function dotRows(host, o) {
  const w = widthOf(host), stacked = o.stack && w < 2 * (o.labelW || 120);
  const rowH = (o.rowH || 30) + (stacked ? 24 : 0), m = { t: 22, r: o.padR ?? 56, b: o.ref ? 20 : 4, l: stacked ? 8 : o.labelW || 120 };
  const h = m.t + rowH * o.rows.length + m.b;
  const svg = d3.select(host).append('svg').attr('width', w).attr('height', h).attr('viewBox', `0 0 ${w} ${h}`).attr('role', 'img').attr('aria-label', o.aria);
  const x = d3.scaleLinear().domain(o.domain).range([m.l, w - m.r]);
  if (o.band) svg.append('rect').attr('class', 'band').attr('x', x(o.band[0])).attr('width', x(o.band[1]) - x(o.band[0])).attr('y', m.t).attr('height', h - m.t - m.b);
  for (const t of x.ticks(o.ticks || Math.max(3, Math.floor((w - m.l - m.r) / 80)))) {
    svg.append('line').attr('class', 'grid').attr('x1', x(t)).attr('x2', x(t)).attr('y1', m.t).attr('y2', h - m.b);
    svg.append('text').attr('x', x(t)).attr('y', m.t - 8).attr('text-anchor', 'middle').text(o.fmt(t));
  }
  if (o.ref) {
    svg.append('line').attr('class', 'ref').attr('x1', x(o.ref.v)).attr('x2', x(o.ref.v)).attr('y1', m.t).attr('y2', h - m.b);
    svg.append('text').attr('x', x(o.ref.v)).attr('y', h - 5).attr('text-anchor', 'middle').text(o.ref.label);
  }
  o.rows.forEach((r, i) => {
    const cy = m.t + (i + 1) * rowH - (stacked ? 12 : rowH / 2);
    const [lx, ly, anchor] = stacked ? [0, cy - 24, 'start'] : [m.l - 10, cy, 'end'];
    svg.append('text').attr('class', 'v').attr('x', lx).attr('y', ly).attr('dy', r.sub ? '-0.15em' : '0.32em').attr('text-anchor', anchor).text(r.label);
    if (r.sub) svg.append('text').attr('x', lx).attr('y', ly).attr('dy', '1.05em').attr('text-anchor', anchor).text(r.sub);
    for (const p of r.pts) {
      if (p.v == null) continue;
      const y = cy + (p.dy || 0);
      if (p.e) svg.append('line').attr('x1', x(p.v - p.e)).attr('x2', x(p.v + p.e)).attr('y1', y).attr('y2', y).style('stroke', p.color).style('stroke-width', 1.5);
      svg.append('circle').attr('cx', x(p.v)).attr('cy', y).attr('r', p.small ? 2.5 : 4.5)
        .style('fill', p.ring ? 'var(--bg)' : p.color).style('stroke', p.color).style('stroke-width', p.ring ? 1.5 : 0);
    }
    // A value label starts right of every mark of its row, so it never covers a ring or another dot.
    const right = d3.max(r.pts.filter((p) => p.v != null), (p) => x(p.v) + (p.e ? Math.abs(x(p.v + p.e) - x(p.v)) : 0));
    for (const p of r.pts.filter((q) => q.v != null && q.text)) {
      svg.append('text').attr('class', 'v').attr('x', o.valueCol ? w - m.r + 8 : right + 8).attr('y', cy + (p.dy || 0)).attr('dy', '0.32em').text(p.text);
    }
  });
}

// Values over ordered categories, straight segments, labels at the right end. series: [{label, color, dash, values}].
function lineChart(host, o) {
  const h = o.h || 220, m = { t: 10, r: 64, b: 36, l: 44 }, w = widthOf(host);
  const svg = d3.select(host).append('svg').attr('width', w).attr('height', h).attr('viewBox', `0 0 ${w} ${h}`).attr('role', 'img').attr('aria-label', o.aria);
  const y = d3.scaleLinear().domain(o.domain).range([h - m.b, m.t]);
  const x = d3.scalePoint().domain(o.x.map((p) => p.key)).range([m.l + 12, w - m.r - 6]);
  for (const t of y.ticks(5)) {
    svg.append('line').attr('class', 'grid').attr('x1', m.l).attr('x2', w - m.r).attr('y1', y(t)).attr('y2', y(t));
    svg.append('text').attr('x', m.l - 6).attr('y', y(t)).attr('dy', '0.32em').attr('text-anchor', 'end').text(o.fmt(t));
  }
  o.x.forEach((p) => svg.append('text').attr('x', x(p.key)).attr('y', h - m.b + 16).attr('text-anchor', 'middle').text(p.label));
  svg.append('text').attr('x', (m.l + w - m.r) / 2).attr('y', h - 4).attr('text-anchor', 'middle').text(o.xTitle);
  if (o.ref) {
    svg.append('line').attr('class', 'ref').attr('x1', m.l).attr('x2', w - m.r).attr('y1', y(o.ref.v)).attr('y2', y(o.ref.v));
    svg.append('text').attr('x', m.l + 4).attr('y', y(o.ref.v) - 4).text(o.ref.label);
  }
  const ends = [];
  for (const s of o.series) {
    const pts = o.x.map((p, i) => ({ k: p.key, v: s.values[i] })).filter((d) => d.v != null);
    svg.append('path').attr('d', d3.line().curve(d3.curveLinear).x((d) => x(d.k)).y((d) => y(d.v))(pts))
      .style('fill', 'none').style('stroke', s.color).style('stroke-width', 2).style('stroke-dasharray', s.dash ? '2 4' : null);
    for (const d of pts) {
      svg.append('circle').attr('cx', x(d.k)).attr('cy', y(d.v)).attr('r', 3.5).style('fill', s.dash ? 'var(--bg)' : s.color).style('stroke', s.color).style('stroke-width', 1.5);
    }
    if (pts.length) ends.push({ y: y(pts[pts.length - 1].v), text: o.fmt2(pts[pts.length - 1].v) });
  }
  ends.sort((a, b) => a.y - b.y).forEach((e, i, all) => { if (i && e.y - all[i - 1].y < 13) e.y = all[i - 1].y + 13; });
  for (const e of ends) svg.append('text').attr('class', 'v').attr('x', w - m.r + 6).attr('y', e.y).attr('dy', '0.32em').text(e.text);
}

function table(host, head, body) {
  const t = d3.select(host).append('div').attr('class', 'tablewrap').append('table');
  t.append('thead').append('tr').selectAll('th').data(head).join('th').attr('class', (d, i) => (i ? 'r' : null)).text((d) => d);
  const tb = t.append('tbody');
  for (const r of body) tb.append('tr').selectAll('td').data(r).join('td').attr('class', (d, i) => (i ? 'r' : null)).text((d) => d);
}

// ---- the charts -----------------------------------------------------------------------------------------------
const CHARTS = {
  // Reading EEG: E2.2 and E2.3 cells from their records' summaries (BLEU-1 on BART subwords, mean ± SD over seeds).
  'e22-inputs': async (fig, c) => {
    const cells = await readingCells(c);
    if (!cells.length) return;
    const INPUTS = [['eeg', 'EEG'], ['noise', 'Noise'], ['zero', 'Zeros'], ['shuffled', 'Shuffled pairs']];
    const all = cells.flatMap((x) => Object.values(x.cells)).filter((v) => v && v.m != null);
    const lo = d3.min(all, (v) => v.m - (v.sd || 0)), hi = d3.max(all, (v) => v.m + (v.sd || 0));
    const domain = [Math.max(0, lo - 0.02), hi + 0.03];
    legend(fig, cells.map((x, i) => [x.label, i ? SEC : ACC]));
    const panels = d3.select(fig).append('div').attr('class', 'panels');
    for (const [mode, title] of [['tf', 'Teacher forcing'], ['ar', 'Autoregressive']]) {
      const p = panels.append('div');
      p.append('h4').text(title);
      dotRows(p.node(), {
        aria: `${title}: BLEU-1 by input for ${cells.map((x) => x.label).join(' and ')}`, domain, fmt: f2, ticks: 4, labelW: 96, padR: 8, rowH: 34,
        rows: INPUTS.map(([k, label]) => ({
          label,
          pts: cells.map((x, i) => {
            const v = x.cells[`${mode}_${k}`];
            return { v: v?.m, e: v?.sd, color: i ? SEC : ACC, dy: i ? 5 : -5 };
          }),
        })),
      });
    }
    caption(fig, cells.map((x) => `${x.label}, teacher forcing: EEG ${f3(x.cells.tf_eeg?.m)}, noise ${f3(x.cells.tf_noise?.m)}, zeros ${f3(x.cells.tf_zero?.m)}, shuffled ${f3(x.cells.tf_shuffled?.m)}.`).join(' '));
    foot(fig, c, cells.map((x) => x.exp));
  },
  'e22-diff': async (fig, c) => {
    const cells = await readingCells(c);
    if (!cells.length) return;
    const rowsOut = [];
    for (const [mode, mlabel] of [['tf', 'teacher forcing'], ['ar', 'autoregressive']]) {
      for (const [k, label] of [['noise', 'noise'], ['zero', 'zeros'], ['shuffled', 'shuffled']]) {
        rowsOut.push({ label: `EEG − ${label}`, sub: mlabel, pts: cells.map((x, i) => {
          const v = x.cells[`${mode}_eeg_minus_${k}`];
          return { v: v?.m == null ? null : v.m * 100, e: v?.sd == null ? null : v.sd * 100, color: i ? SEC : ACC, dy: i ? 5 : -5 };
        }) });
      }
    }
    const ext = Math.ceil(d3.max(rowsOut.flatMap((r) => r.pts), (p) => (p.v == null ? 0 : Math.abs(p.v) + (p.e || 0))) * 1.15) || 1;
    legend(fig, cells.map((x, i) => [x.label, i ? SEC : ACC]));
    dotRows(fig, { aria: 'BLEU-1 difference between EEG input and each control input, in points', domain: [-ext, ext], fmt: (t) => sgn(t, 0), labelW: 110, padR: 8, rowH: 36, ref: { v: 0, label: 'no difference' }, rows: rowsOut });
    caption(fig, cells.map((x) => `${x.label}, teacher forcing, EEG minus noise: ${sgn((x.cells.tf_eeg_minus_noise?.m ?? 0) * 100, 2)} ± ${((x.cells.tf_eeg_minus_noise?.sd ?? 0) * 100).toFixed(2)} BLEU-1 points.`).join(' '));
    foot(fig, c, cells.map((x) => x.exp));
  },
  // GLIM: one small panel per metric, each on its own scale; chance marked where the metric has one we can state.
  'e21-glim': (fig, c) => {
    const M = [['bleu1_mtv', 'BLEU-1 (MTV)'], ['bleu2_mtv', 'BLEU-2 (MTV)'], ['rouge1_raw', 'ROUGE-1'], ['retrieval_acc1_batch', 'Retrieval, top-1 of 24', 1 / 24],
      ['retrieval_acc5_batch', 'Retrieval, top-5 of 24', 5 / 24], ['sentiment_acc1', 'Sentiment accuracy'], ['relation_acc1', 'Relation accuracy'], ['corpus_acc', 'Corpus accuracy']];
    const panels = d3.select(fig).append('div').attr('class', 'panels');
    const capt = [];
    for (const [k, title, chance] of M) {
      const e = c.row('E2.1', 'eeg', k), n = c.row('E2.1', 'noise', k);
      if (!e && !n) continue;
      const vals = [e?.measured, n?.measured, chance].filter((v) => v != null).map(Number);
      const span = d3.max(vals) - d3.min(vals) || 0.05;
      const p = panels.append('div');
      p.append('h4').text(title);
      dotRows(p.node(), {
        aria: `GLIM ${title}: EEG and noise input`, domain: [Math.max(0, d3.min(vals) - span * 0.4), Math.min(1, d3.max(vals) + span * 0.6)],
        fmt: pct0, ticks: 3, labelW: 52, padR: 40, rowH: 28, ref: chance ? { v: chance, label: 'chance' } : undefined,
        rows: [['EEG', e], ['Noise', n]].filter(([, r]) => r).map(([label, r]) => ({ label, pts: [{ v: r.measured, color: label === 'EEG' ? ACC : SEC, text: r.measured == null ? null : pct(r.measured) }] })),
      });
      if (e?.measured != null && n?.measured != null) capt.push(`${title}: EEG ${pct(e.measured)}, noise ${pct(n.measured)}`);
    }
    caption(fig, `Test set, released checkpoint. ${capt.join('; ')}.`);
    foot(fig, c, ['E2.1']);
  },

  // Inner-speech EEG (the leakage audit's analyses, rows of E1.x).
  'e11-unit': (fig, c) => {
    const U = [['trial_cv', 'Trial', 'random 5-fold'], ['session_holdout', 'Session', 'one held out'], ['loso', 'Participant', 'one held out']];
    legend(fig, [['Inner speech', ACC], ['Pronounced speech', SEC]]);
    dotRows(fig, { aria: 'Accuracy of inner and pronounced speech under three held-out units', domain: [0.15, 0.45], fmt: pct0, labelW: 96, rowH: 40, ref: { v: CHANCE4, label: 'chance 25%' },
      rows: U.map(([k, label, sub]) => ({ label, sub, pts: [{ v: c.val('E1.1', 'inner', k), color: ACC, dy: -4 }, { v: c.val('E1.1', 'pronounced', k), color: SEC, dy: 4 }] })) });
    caption(fig, `Inner speech: ${U.map(([k]) => pct(c.val('E1.1', 'inner', k))).join(', ')}; pronounced speech: ${U.map(([k]) => pct(c.val('E1.1', 'pronounced', k))).join(', ')} (trial, session, participant held out); chance 25%.`);
    foot(fig, c, ['E1.1']);
  },
  'e14-step': (fig, c) => {
    const X = [['0.25', '0.25 s'], ['0.5', '0.5 s'], ['1.0', '1.0 s']].map(([key, label]) => ({ key, label }));
    const S = [['pronounced', 'leaky', 'Pronounced, windows of a trial on both sides', SEC, false], ['pronounced', 'grouped', 'Pronounced, grouped by trial', SEC, true],
      ['inner', 'leaky', 'Inner, windows of a trial on both sides', ACC, false], ['inner', 'grouped', 'Inner, grouped by trial', ACC, true]];
    legend(fig, [['Inner speech', ACC], ['Pronounced speech', SEC], ['Grouped by trial', 'var(--ink2)', 'dash']]);
    lineChart(fig, { aria: 'Accuracy by window step, windows grouped by trial or not', xTitle: 'Window step', fmt: pct0, fmt2: pct, domain: [0, 1], ref: { v: CHANCE4, label: 'chance' },
      x: X, series: S.map(([cond, k, label, color, dash]) => ({ label, color, dash, values: X.map((p) => c.val('E1.4', cond, `${k}_step${p.key}`)) })) });
    caption(fig, `Step 0.25 s: pronounced ${pct(c.val('E1.4', 'pronounced', 'leaky_step0.25'))} with windows of a trial on both sides, ${pct(c.val('E1.4', 'pronounced', 'grouped_step0.25'))} grouped by trial; inner ${pct(c.val('E1.4', 'inner', 'leaky_step0.25'))} and ${pct(c.val('E1.4', 'inner', 'grouped_step0.25'))}.`);
    foot(fig, c, ['E1.4']);
  },
  'e17-exg': (fig, c) => {
    const cols = [['exg_only', 'EXG only'], ['eeg', 'EEG'], ['eeg_regressed', 'EEG, EXG regressed out'], ['fusion', 'EEG and EXG']];
    const conds = [['pronounced', 'Pronounced'], ['visualized', 'Visualized'], ['inner', 'Inner']];
    table(fig, ['Condition', ...cols.map((x) => x[1])], conds.map(([k, label]) => [label, ...cols.map(([m]) => { const v = c.val('E1.7', k, m); return v == null ? '—' : pct(v); })]));
    caption(fig, `Session held out, 10 participants, chance 25%. EXG only: pronounced ${pct(c.val('E1.7', 'pronounced', 'exg_only'))}, inner ${pct(c.val('E1.7', 'inner', 'exg_only'))}.`);
    foot(fig, c, ['E1.7']);
  },
  'e18-band': (fig, c) => {
    const X = ['1-12', '12-20', '20-40', '40-100'].map((b) => ({ key: b, label: `${b.replace('-', '–')} Hz` }));
    legend(fig, [['Pronounced speech', ACC], ['Inner speech', SEC]]);
    lineChart(fig, { aria: 'Accuracy by frequency band, all 128 EEG channels', xTitle: 'Frequency band', fmt: pct0, fmt2: pct, domain: [0.2, 0.45], ref: { v: CHANCE4, label: 'chance' }, x: X,
      series: [['pronounced', 'Pronounced', ACC], ['inner', 'Inner', SEC]].map(([k, label, color]) => ({ label, color, values: X.map((p) => c.val('E1.8', k, `${p.key}.all`)) })) });
    caption(fig, `All 128 EEG channels, session held out. Pronounced speech: ${X.map((p) => pct(c.val('E1.8', 'pronounced', `${p.key}.all`))).join(', ')} from the lowest band to the highest.`);
    foot(fig, c, ['E1.8']);
  },
  'e12-null': (fig, c) => {
    const S = [['E1.2', 'trial_cv_C1', 'Trial CV', 'C = 1'], ['E1.2', 'trial_cv_C001', 'Trial CV', 'C = 0.01'], ['E1.2', 'trial_cv_pca32', 'Trial CV', 'PCA 32'],
      ['E1.2', 'session_C1', 'Session', 'C = 1'], ['E1.2', 'session_C001', 'Session', 'C = 0.01'],
      ['E1.3', 'balanced_C1', 'Balanced folds', 'C = 1'], ['E1.3', 'balanced_C001', 'Balanced folds', 'C = 0.01'], ['E1.3', 'imbalanced_C001', 'Imbalanced folds', 'C = 0.01']];
    const pts = S.map(([e, k, label, sub]) => ({ label, sub, d: c.val(e, 'inner', `${k}.obs_minus_null`), n: c.val(e, 'inner', `${k}.n_sig`) }));
    const ext = Math.max(3, Math.ceil(d3.max(pts, (p) => Math.abs(p.d ?? 0) * 100) + 1));
    dotRows(fig, { aria: 'Observed accuracy minus the permutation-null mean, inner speech', domain: [-ext, ext], fmt: (t) => sgn(t, 0), labelW: 110, padR: 110, rowH: 32, ref: { v: 0, label: 'null mean' },
      rows: pts.map((p) => ({ label: p.label, sub: p.sub, pts: [{ v: p.d == null ? null : p.d * 100, color: ACC, text: p.d == null ? null : `${sgn(p.d * 100, 2)} pts · ${p.n}/10 significant` }] })) });
    caption(fig, `Inner speech, in points from the permutation-null mean; ${pts.map((p) => `${p.label} ${p.sub}: ${p.n}/10`).join(', ')} participants significant.`);
    foot(fig, c, ['E1.2', 'E1.3']);
  },
  'e16-eegnet': (fig, c) => {
    const rs = c.rows.filter((r) => r.experiment === 'E1.6');
    table(fig, ['Condition · metric', 'Measured', '± SD across seeds'], rs.map((r) => [
      `${r.condition} · ${r.metric}`, r.measured == null ? '—' : (+r.measured).toFixed(4), r.seed_sd == null ? '—' : (+r.seed_sd).toFixed(4)]));
    caption(fig, `${rs.length} measured quantities of ${c.name('E1.6')}${rs[0]?.seeds ? `, ${rs[0].seeds} seeds` : ''}; 10 participants; chance 25% for the accuracies. A gap is EEGNet's accuracy minus the Riemannian classifier's.`);
    foot(fig, c, ['E1.6']);
  },

  // Listening MEG and EEG: the family's measured values, ±1 SD across seeds where a run has several. The experiments
  // marked measured only have several models in one table, with their controls beside each value; the caption names them.
  meg: (fig, c) => {
    const family = c.rows.filter((r) => r.family === 'listening_meg');
    const rs = family.filter((r) => !r.measured_only);
    const apart = [...new Set(family.filter((r) => r.measured_only).map((r) => `${r.experiment} (${r.name})`))];
    dotRows(fig, { aria: 'Listening MEG and EEG: measured values', domain: [0, 1], fmt: f2, labelW: 270, stack: true, padR: 70, rowH: 30,
      rows: rs.map((r) => ({ label: r.name ?? r.experiment, sub: `${r.condition_text} · ${r.metric.replaceAll('_', ' ')}`,
        pts: [{ v: r.measured, e: r.seed_sd, color: ACC, text: r.measured == null ? 'not yet run' : f3(r.measured) }] })) });
    const idle = rs.filter((r) => r.measured == null).map((r) => `${r.name ?? r.experiment} (${r.condition})`);
    caption(fig, `${rs.length - idle.length} measured values${idle.length ? `; not yet run: ${idle.join(', ')}` : ''}.${apart.length ? ` The values of ${apart.join(' and ')} are in the table above only.` : ''}`);
    foot(fig, c, [...new Set(rs.map((r) => r.experiment))]);
  },

  // Semantic fMRI: S1 (E5.2) and S2, S3 (E5.3), four metrics; the null mean is measured from 200 random sequences.
  'tang-subjects': (fig, c) => {
    const M = [['wer', 'WER (error rate)'], ['bleu1', 'BLEU-1'], ['meteor', 'METEOR'], ['bertscore', 'BERTScore']];
    const S = [['E5.2', 'S1'], ['E5.3', 'S2'], ['E5.3', 'S3']];
    legend(fig, [['Measured', ACC], ['Null mean, 200 random sequences', SEC]]);
    const panels = d3.select(fig).append('div').attr('class', 'panels');
    for (const [k, title] of M) {
      const vals = S.flatMap(([e, s]) => [c.val(e, s, k), c.val(e, s, `null_mean.${k}`)]).filter((v) => v != null);
      const lo = d3.min(vals), hi = d3.max(vals), pad = (hi - lo) * 0.25 || 0.01;
      const p = panels.append('div');
      p.append('h4').text(title);
      dotRows(p.node(), { aria: `Tang 2023 ${title}: measured and null mean for S1 to S3`, domain: [lo - pad, hi + pad], fmt: f2, ticks: 3, labelW: 32, padR: 50, rowH: 28, valueCol: true,
        rows: S.map(([e, s]) => ({ label: s, pts: [{ v: c.val(e, s, `null_mean.${k}`), color: SEC, small: true }, { v: c.val(e, s, k), color: ACC, text: f3(c.val(e, s, k)) }] })) });
    }
    caption(fig, `Held-out story. BERTScore, measured: ${S.map(([e, s]) => `${s} ${f3(c.val(e, s, 'bertscore'))}`).join(', ')}; null mean: ${S.map(([e, s]) => `${s} ${f3(c.val(e, s, 'null_mean.bertscore'))}`).join(', ')}.`);
    foot(fig, c, ['E5.2', 'E5.3']);
  },
  'tang-shuffle': async (fig, c) => {
    const recs = Object.keys(c.site.records).filter((k) => k.startsWith('semantic_fmri/tang2023_controls/')).sort()
      .map((k) => ({ k, r: c.site.records[k] })).filter((x) => x.r.cells?.shuffle_z);
    const M = [['wer', 'WER'], ['bleu1', 'BLEU-1'], ['meteor', 'METEOR'], ['bertscore', 'BERTScore']];
    const out = [];
    for (const subj of ['S1', 'S2', 'S3']) {
      const mine = recs.filter((x) => x.r.cells.shuffle_z[subj]);
      if (!mine.length) continue;
      const seed0 = mine.find((x) => !/-seed\d+$/.test(x.r.run_id));
      const later = mine.filter((x) => /-seed\d+$/.test(x.r.run_id));
      for (const [m, label] of M) {
        const z = (x) => x?.r.cells.shuffle_z[subj]?.[m];
        out.push({ label: `${subj} · ${label}`, pts: [...later.map((x) => ({ v: z(x), color: SEC, small: true })), { v: z(seed0), color: ACC, text: z(seed0) == null ? null : f2(z(seed0)) }] });
      }
    }
    if (!out.length) return;
    const all = out.flatMap((r) => r.pts.map((p) => p.v)).filter((v) => v != null);
    legend(fig, [['Seed 0, the registered run', ACC], ['Seeds 1 to 3, added after it', SEC]]);
    dotRows(fig, { aria: 'Story-level z of the shuffled-story control against z = 2', domain: [Math.min(-1, d3.min(all) - 0.5), Math.max(4, d3.max(all) + 0.5)], fmt: (t) => String(t), labelW: 120, padR: 48, rowH: 24, valueCol: true, ref: { v: 2, label: 'z = 2' }, rows: out });
    const n0 = out.filter((r) => r.pts.at(-1).v != null && r.pts.at(-1).v >= 2).length;
    caption(fig, `TR order of the test responses shuffled, decoded and scored against 200 null sequences. Seed 0: ${n0} of ${out.length} subject and metric pairs at z ≥ 2.`);
    foot(fig, c, [], recs.length ? [`E5.5 · runs ${recs.map((x) => x.r.run_id).join(', ')}`] : []);
  },
};

// E2.2 and E2.3 cells, taken by `synaptext site` from the records the rows name: summary.<mode>_<input>.bleu1_nltk_bpe (and
// its SD over seeds).
async function readingCells(c) {
  const out = [];
  for (const exp of ['E2.2', 'E2.3']) {
    const label = c.name(exp);
    const r = c.rows.find((x) => x.experiment === exp && x.record);
    const cells = r && c.site.records[r.record]?.cells?.bleu1;
    if (cells) out.push({ exp, label, cells });
  }
  return out;
}
