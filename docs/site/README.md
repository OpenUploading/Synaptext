# Results site

The public results page: every measured value, grouped by family and experiment, with its spread across seeds,
held-out unit, n and runs; the inner-speech leakage audit apart; the control charts; coverage; and how to build on the
bench, for research and for applications. GitHub Pages serves it. `synaptext site` builds it from this directory,
`results/index.json` and the run records; nothing on it is typed in by hand except the fixed text of `index.html`.

The site shows measured values only, with our own controls (`docs/protocol.md` §1). It shows no published value, gap, tolerance or within/outside state; published values stay as data in
`pipeline/published/targets.csv`, the run records and `results/index.json`. The build leaves those fields out: it reads the index rows without them, writes `data/site.json` and
`data/measured.csv` from an allowlist, and does not copy the records. A test of `crates/bench-cli/src/report/site.rs`
checks the built page and data of this checkout for them.

| File | What it is |
|---|---|
| `index.html` | The page. `<!-- synaptext:meta -->`, `filters`, `measured`, `audit`, `community`, `coverage` and `quickstart` (README.md's quick-start block) mark the generated parts; `{{repository}}`, `{{commit}}` and `{{commit7}}` are filled in from `pipeline/dashboard.toml` and the checkout's commit |
| `community.html` | The community board: every submission under `results/submissions/`. `<!-- synaptext:board -->` marks the generated part; the same placeholders as `index.html` |
| `404.html` | The page GitHub Pages serves for an address the site does not hold; `{{base}}` is the site's own address |
| `assets/synaptext.css` | Styles, light and dark |
| `assets/main.js` | ES module: filters, "Expand all", the row drawer (runs and setup, from `data/site.json`), copy BibTeX |
| `assets/charts.js` | ES module: the control charts |
| `docs.html` | The documentation page template (`src/report/docs.rs`): `<!-- synaptext:title -->`, `description`, `sidebar`, `doc` and `source` mark the generated parts |
| `assets/docs.css` | Styles of the documentation pages |
| `vendor/d3/` | d3 7.9.0 as released (`d3.min.js`, ISC licence in `LICENSE`), and `d3.js`, which exports it as an ES module. The sha256 is checked by the tests of `crates/bench-cli/src/report/site.rs` |

## Build and preview

```bash
synaptext site --out /tmp/synaptext-site
python3 -m http.server --directory /tmp/synaptext-site 8000    # then open http://localhost:8000
```

The page needs an HTTP server, not `file://`: browsers do not load ES modules or `data/site.json` from a file. Every
value of the tables and of the control lists is in the HTML itself, so they read without JavaScript. The charts need it,
and some values they draw are in `data/site.json` only: the shuffled-story z of E5.5, the BLEU-1 differences of E2.2 and
E2.3, E2.3's autoregressive BLEU-1 per input, and the SDs across seeds of the control inputs of E2.2 and E2.3.

The build writes, next to `index.html`, `community.html`, `404.html`, `.nojekyll`, `assets/`, `vendor/` and:

- `data/site.json`: every row of the page's tables: those of `results/index.json` (their measured side) and those of the
  experiments measured only (`measured_only`, from the panels of `pipeline/figure.toml`), with the experiment's display
  name (`name`), what the page calls the condition (`condition_text`), its runs, newest first, each with the date it
  started, and its setup notes (`setup_differences` of the index, or of `pipeline/experiments.toml` for a row measured
  only). A note that cites the paper, a table or figure, or a published value is left out, since such notes carry the
  paper's numbers; the row says how many were left out, and they stay in that file. `record_split` is false for a value
  whose held-out unit is not the one its record's split names (E9.1 and E9.3, participants held out). For each run
  record, the parts the drawer shows (code, patches, data, split, seeds, hardware, wall time, as far as the record has them) and the cells the
  charts draw that are not rows (BLEU-1 per input of E2.2 and E2.3, the shuffled-story z of E5.5);
- `data/measured.csv`: one line per row, with the path of its run record in the repository.
- `docs/`: the documentation pages. README.md (`docs/index.html`), AGENTS.md, CONTRIBUTING.md, every `docs/*.md` but
  docs/README.md and every `docs/design/*.md` that shows no published value (a page that quotes one of
  `pipeline/published/targets.csv` is left out; today none is),
  the CLI guide (`crates/bench-cli/README.md`), the CLI reference built from the CLI's own definition
  (`docs/cli.html`) and the Python API reference (`docs/python-api.md`, written by
  `scripts/docs/python_reference.py`), each with a sidebar of every page; images they show are copied under
  `docs/files/`. Links to other files of the repository go to the repository at the build's commit.

The build fails when a local link of any page names a file the site does not have or an anchor the page does not
hold, when a Markdown link names a path the repository does not hold, and when the CLI offers a command the CLI guide
does not name.

It fails when a row names a run whose record is missing, when `index.html` lacks one of its markers or has more than
one, or when `results/index.json` has another schema version. It reads no clock: one commit gives the same files.

## What the page shows

The outline follows the agreed results-page outline, measured side only. Each row has its measured value, ± one SD across seeds where the
run has several, and a strip that places the value on its group's scale (0 to 1, or symmetric around zero for a group
with a difference below zero). The count line follows `docs/protocol.md` §1: experiments, measured, not yet run, and runs. Family names and
order, each experiment's method label, the leakage audit's title and the repository address are in
`pipeline/dashboard.toml`.

## The community board

`community.html` shows every submission under `results/submissions/`, the ones results/README.md's "Community results" section
shows, apart from the bench's own measurements; the main page links it. `results/index.json` holds none of them: the
board reads each submission's `submission.toml`, `record.json` and `compare.json`. An overview table has one row per
submission, in order of kind, protocol and submission date, never ranked by value:

- the protocol or data, the held-out unit, n and the seeds;
- the measured value on real input, ± one SD across seeds;
- the chance level or null, and real input minus each control (the difference in differences for a dev run);
- the tier, whether and when it was preregistered, and its test uses;
- the submitter and the declared licence.

Below the table each submission has its block, the one results/README.md shows, with its files and how to cite it (its
directory and the page's commit). Like the main page, it shows no published value, gap or tolerance.

## Publishing

`.github/workflows/pages.yml` builds the site with the pinned Rust toolchain and deploys it on every push to main
that changes `results/`, `pipeline/`, `docs/site/` or the CLI. Both jobs are skipped while the repository is
private. At publication, Settings → Pages → Source is set to GitHub Actions; the address is the `[site] url` of
`pipeline/dashboard.toml`, which README.md's results section links.
