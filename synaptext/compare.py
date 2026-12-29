"""`synaptext compare`: a dev-layer variant against its same-machine anchor under a locked protocol (dev layer M1a).

Design: docs/design/dev-layer.md 3.4 (protocol) and 3.9 (statistics and the comparison outcome); the inputs and the
request are the "Comparison sidecars" contract in the same document; docs/compare.md describes the result document.

Each arm is one evaluation dir, `<run_dir>/<split>/`, holding the run's dev `record.json` and its per-unit sidecar
`units.jsonl.gz`: one row per (unit, seed, cell) with the sufficient statistics of every metric (synaptext/unit_stats.py).
The controls are cells of the same run (`ar_zero`, `ar_shuffled`, ...) and enter the verdict only through the
difference-in-differences; teacher-forced cells (`tf_*`) are shown and never enter a verdict.

A cell is `<decoding prefix>_<input>`: `ar` for autoregressive decoding, `cls` for a classifier (one label per sample,
e.g. LibriBrain's speech windows), `tf` for teacher forcing; the input is the protocol's real input (`eeg` unless the
protocol's `input` names another, e.g. `meg`) or a control.

Statistics, on the protocol's real cell (`ar_eeg` under autoregressive decoding, `cls_meg` for a MEG classifier):
  - per metric, the seed-averaged difference variant - anchor, seeds paired, tested by synaptext.audit.swap_test with one
    coin per unit (the unit's rows of every seed swap arms together) or, under `compare.unit = "text"`, one coin per
    reference text (the split manifest's text_key_sha256: every unit of the text, whoever read it, swaps together);
    two-sided p, from the two one-sided p values of the same draws. Each seed's own p is reported too;
  - Holm across the primary metrics; the verdict reads the preregistered headline metric only, and needs |diff|
    above both arms' seed SDs (the E2.x criterion) in either direction (so at least two seeds);
  - per control in `brain_specific`, the difference-in-differences (V_real - V_ctrl) - (A_real - A_ctrl), arms
    swapped jointly per coin on the real and the control cell; one-sided p (the variant's gain over the control is
    larger). `better` needs every one positive, with p < alpha and |DiD| above both arms' seed SDs of
    (real - control) (all of them, so no further correction), and the protocol must name at least one such control;
  - per participant, the headline's two-sided p with Benjamini-Hochberg across participants, reported as k of n.

Invoked by `synaptext compare` (Rust) as `python -m synaptext.compare` with the request as JSON on stdin. The last line on
stdout is the result: the verdict document ({"ok": true, "verdict", "exit_code", ...}) or {"ok": false, "error"}.
Everything else goes to stderr. Exit codes: 0 better, better_not_brain_specific, worse, no_detectable_difference;
5 invalid; 6 inconclusive; 1 not comparable, a bad request or an error. Python callers can use compare(request).
"""
import argparse
import contextlib
import gzip
import hashlib
import json
import math
import sys
import traceback
import zlib
from pathlib import Path

import numpy as np

from . import unit_stats
from .audit import _rng, _value, swap_test

SCHEMA = 1
VERDICT_EXIT = {"better": 0, "better_not_brain_specific": 0, "worse": 0, "no_detectable_difference": 0,
                "invalid": 5, "inconclusive": 6}
ATTESTATION_LEVELS = ("none", "counts", "ids")
CONSISTENCY_TOL = 1e-9
REAL_INPUT = "eeg"  # the real cell's input when the protocol names none (the M1a protocols)
SWAP_UNITS = {"sample": "unit", "text": "reference text"}  # compare.unit -> what one coin swaps
DECODING_PREFIX = {"autoregressive": "ar", "classify": "cls", "teacher_forced": "tf"}
TEACHER_FORCED_PREFIX = "tf_"
# the result document's statistics, dropped again when they cannot be completed
STATISTICS_KEYS = ("metrics", "did", "per_participant", "cells", "teacher_forced", "nulls")
# record fields the result echoes (Arm.describe, "split"): like the summary, they must hold finite numbers only
ECHOED = (("run_id",), ("config",), ("split",), ("lineage", "kind"), ("method_env", "gpu"), ("attestation", "level"))
# JSON read from an evaluation dir nests at most this deep, so nothing that walks or prints it can recurse too far
MAX_DEPTH = 64
# what a record must share with the other arm's (docs/design/dev-layer.md 3.9, Refusals)
SAME = (("protocol", "id"), ("protocol", "sha256"), ("protocol", "manifest_sha256"), ("protocol", "labels_sha256"),
        ("protocol", "scorers"), ("protocol", "controls"), ("method_env", "lock_sha256"), ("lineage", "base", "upstream_tree"),
        ("split",), ("units", "metrics"))


class CompareError(Exception):
    """A bad request or a refusal: exit 1, nothing compared."""


class NotComparable(CompareError):
    def __init__(self, msg):
        super().__init__(f"not comparable: {msg}")


class Invalid(Exception):
    """An arm's evidence cannot be trusted (exit 5): a guard failed, or the sidecar does not match its record."""


def log(msg):
    print(f"[compare] {msg}", file=sys.stderr, flush=True)


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _get(d, path):
    for k in path:
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d


def _tname(x):
    return type(x).__name__


def _non_finite(x, path=()):
    """The path of the first number in a JSON value that is not finite (NaN, Infinity, or an integer too large for a
    float), or None. Booleans are not numbers here."""
    if isinstance(x, bool):
        return None
    if isinstance(x, (int, float)):
        try:
            return None if math.isfinite(float(x)) else path
        except OverflowError:
            return path
    items = x.items() if isinstance(x, dict) else enumerate(x) if isinstance(x, list) else ()
    for k, v in items:
        found = _non_finite(v, path + (str(k),))
        if found is not None:
            return found
    return None


def _echo(x):
    """A record value as the result echoes it: unchanged, or None when it holds a number that is not finite. Such a
    record is invalid (check_record names the field), and the result stays strict JSON."""
    return x if _non_finite(x) is None else None


def _loads(text):
    """json.loads, refusing with a ValueError a value nested more than MAX_DEPTH deep (a RecursionError from the parser
    included), so that every later walk, repr or dump of it is shallow, and a string or key that is not valid Unicode
    (JSON's "\\ud800" decodes to a lone surrogate, which no UTF-8 output can carry)."""
    try:
        x = json.loads(text)
    except RecursionError:
        raise ValueError(f"nested more than {MAX_DEPTH} levels deep") from None
    stack = [(x, 1)]
    while stack:
        v, depth = stack.pop()
        if isinstance(v, str):
            _unicode(v)
        elif isinstance(v, (dict, list)):
            if depth > MAX_DEPTH:
                raise ValueError(f"nested more than {MAX_DEPTH} levels deep")
            if isinstance(v, dict):
                for k in v:
                    _unicode(k)
                v = v.values()
            stack.extend((w, depth + 1) for w in v)
    return x


def _unicode(s):
    try:
        s.encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError("a string holds a lone surrogate, which is not valid Unicode") from None


def holm(p):
    """Holm-adjusted p values (step-down, monotone, capped at 1)."""
    p = np.asarray(p, dtype=float)
    adj, run = np.empty(len(p)), 0.0
    for rank, i in enumerate(np.argsort(p, kind="stable")):
        run = max(run, (len(p) - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def bh(p):
    """Benjamini-Hochberg adjusted p values (q values; step-up, monotone, capped at 1)."""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p, kind="stable")
    adj, run = np.empty(len(p)), 1.0
    for rank in range(len(p) - 1, -1, -1):
        i = order[rank]
        run = min(run, p[i] * len(p) / (rank + 1))
        adj[i] = run
    return adj


# ----------------------------------------------------------------------------- one arm
class Arm:
    """One evaluation dir: its record and its sidecar rows, checked against each other."""

    def __init__(self, role, path):
        self.role, self.dir = role, Path(path)
        rp = self.dir / "record.json"
        if not rp.is_file():
            raise CompareError(f"{role}: {self.dir} has no record.json (expected an evaluation dir <run_dir>/<split>/)")
        self.problem = None
        try:
            self.record = _loads(rp.read_text(encoding="utf-8"))  # UTF-8 whatever the locale
        except ValueError as e:  # bad JSON, bad UTF-8, or nested too deeply
            self.record, self.problem = {}, f"record.json cannot be read ({e})"
        if not isinstance(self.record, dict):
            self.record, self.problem = {}, f"record.json is not an object (got {_tname(self.record)})"
        self.rows = None

    @property
    def run_id(self):
        return self.record.get("run_id")

    @property
    def units(self):
        u = self.record.get("units")
        return u if isinstance(u, dict) else {}

    @property
    def metrics(self):
        m = self.units.get("metrics")
        return m if isinstance(m, dict) else {}

    @property
    def plugin_metrics(self):
        """Plugin metric name -> the sha256 of the code that scored it, from the record's `plugins` (records.py)."""
        ps = self.record.get("plugins")
        return {p["name"]: p.get("sha256") for p in ps if isinstance(p, dict) and p.get("kind") == "metric"
                and isinstance(p.get("name"), str)} if isinstance(ps, list) else {}

    def check_record(self):
        """The record's fields that compare reads have the shapes docs/design/dev-layer.md 3.11 gives them; a record that
        does not is invalid evidence (exit 5), checked before anything reads it."""
        if self.problem:
            raise Invalid(f"{self.role}: {self.problem}")
        r, who = self.record, self.role
        units = r.get("units")
        if not isinstance(units, dict):
            raise Invalid(f"{who}: record.units is not an object (got {_tname(units)})")
        if not isinstance(units.get("metrics"), dict):
            raise Invalid(f"{who}: record.units.metrics is not an object (got {_tname(units.get('metrics'))})")
        if not isinstance(units.get("path", "units.jsonl.gz"), str):
            raise Invalid(f"{who}: record.units.path is not a string")
        if units.get("sha256") is not None and not isinstance(units["sha256"], str):
            raise Invalid(f"{who}: record.units.sha256 is not a string")
        if units.get("n") is not None and (isinstance(units["n"], bool) or not isinstance(units["n"], int)):
            raise Invalid(f"{who}: record.units.n is not an integer")
        for name, decl in units["metrics"].items():
            if not isinstance(decl, dict):
                raise Invalid(f"{who}: units.metrics[{name!r}] is not an object (got {decl!r})")
            try:
                unit_stats.stats_len(decl)
            except unit_stats.StatsError as e:
                raise Invalid(f"{who}: units.metrics[{name!r}]: {e}") from None
            if not isinstance(decl.get("higher_is_better"), bool):
                raise Invalid(f"{who}: units.metrics[{name!r}] has no boolean higher_is_better "
                              f"(got {decl.get('higher_is_better')!r}); compare will not guess a metric's direction")
            if ":" in name and name not in self.plugin_metrics:
                raise Invalid(f"{who}: metric {name!r} is a plugin's, but the record's `plugins` does not list it with "
                              "its provenance (docs/plugins.md §3)")
        g = r.get("guards")
        if g is not None:
            if not isinstance(g, dict):
                raise Invalid(f"{who}: record.guards is not an object (got {_tname(g)})")
            failed = g.get("failed")
            if failed is not None and not (isinstance(failed, list) and all(isinstance(x, str) for x in failed)):
                raise Invalid(f"{who}: record.guards.failed is not a list of guard names (got {failed!r})")
            if g.get("ok") is not None and not isinstance(g["ok"], bool):
                raise Invalid(f"{who}: record.guards.ok is not a boolean (got {g['ok']!r})")
        seeds = r.get("seeds")
        if not (isinstance(seeds, list) and seeds and all(isinstance(x, int) and not isinstance(x, bool) for x in seeds)):
            raise Invalid(f"{who}: record.seeds is not a non-empty list of integers (got {seeds!r})")
        for path in ECHOED:
            bad = _non_finite(_get(r, path), path)
            if bad is not None:
                raise Invalid(f"{who}: record.{'.'.join(bad)} is not a finite number (NaN, Infinity or too large)")
        summary = r.get("summary")
        if not isinstance(summary, dict):
            raise Invalid(f"{who}: the record's summary is not an object (got {_tname(summary)})")
        bad = _non_finite(summary)
        if bad is not None:
            raise Invalid(f"{who}: summary.{'.'.join(bad)} is not a finite number (NaN, Infinity or too large)")

    def guard_failures(self):
        g = self.record.get("guards") or {}  # its shape is checked by check_record
        failed = list(g.get("failed") or [])
        if g.get("ok") is False and not failed:
            failed = ["guards.ok is false"]
        return failed

    def load(self):
        """Read and check the sidecar: sha256 and row count as the record states, well-formed rows."""
        f = self.dir / self.units.get("path", "units.jsonl.gz")
        if not f.is_file():
            raise Invalid(f"{self.role}: the sidecar {f.name} is missing")
        if self.units.get("sha256") and _sha256(f) != self.units["sha256"]:
            raise Invalid(f"{self.role}: the sidecar's sha256 is not the one its record states")
        rows, line_no = [], 0
        try:
            with gzip.open(f, "rt", encoding="utf-8") as fh:
                for line_no, line in enumerate(fh, 1):
                    if line.strip():
                        rows.append(_loads(line))
        # not gzip, a corrupt deflate stream (zlib.error), truncated, bad UTF-8, bad JSON or nested too deeply
        except (OSError, EOFError, zlib.error, ValueError) as e:
            raise Invalid(f"{self.role}: the sidecar cannot be read (line {line_no}): {e}") from None
        if self.units.get("n") is not None and len(rows) != self.units["n"]:
            raise Invalid(f"{self.role}: the sidecar has {len(rows)} rows, its record states {self.units['n']}")
        self.rows, who = {}, {}
        for r in rows:
            if not isinstance(r, dict) or any(k not in r for k in ("id", "participant", "seed", "cell", "scores")):
                raise Invalid(f"{self.role}: a sidecar row is not an object with id, participant, seed, cell and "
                              f"scores: {str(r)[:200]}")
            if not all(isinstance(r[k], str) for k in ("id", "participant", "cell")):
                raise Invalid(f"{self.role}: a sidecar row's id, participant and cell must be strings: {str(r)[:200]}")
            if isinstance(r["seed"], bool) or not isinstance(r["seed"], int):
                raise Invalid(f"{self.role}: unit {r['id']} (cell {r['cell']}) has seed {r['seed']!r}, not an integer")
            key, part, scores = (r["cell"], r["seed"], r["id"]), r["participant"], r["scores"]
            if key in self.rows:
                raise Invalid(f"{self.role}: two sidecar rows for cell {key[0]}, seed {key[1]}, unit {key[2]}")
            if who.setdefault(key[2], part) != part:
                raise Invalid(f"{self.role}: unit {key[2]} has two participants ({who[key[2]]}, {part})")
            for name, decl in self.metrics.items():
                try:
                    unit_stats.check_unit(decl, scores.get(name) if isinstance(scores, dict) else None)
                except unit_stats.StatsError as e:
                    raise Invalid(f"{self.role}: unit {key[2]} (cell {key[0]}, seed {key[1]}) has no valid {name} "
                                  f"stats: {e}") from None
            self.rows[key] = r
        self.participant = who
        seeds = sorted({k[1] for k in self.rows})
        if sorted(self.record["seeds"]) != seeds:  # a list of integers: check_record
            raise Invalid(f"{self.role}: the sidecar's seeds {seeds} are not the record's {self.record.get('seeds')}")
        self.seeds = seeds
        return self

    def cells(self):
        return sorted({k[0] for k in self.rows})

    def keys(self, cell):
        return {(s, i) for c, s, i in self.rows if c == cell}

    def check_summary(self):
        """Every (cell, metric, seed) value recomputed from the stats must equal the record's summary, for every cell
        the sidecar has and every cell the summary covers for a sidecar metric."""
        summary = self.record["summary"]  # an object of finite numbers: check_record
        groups = {}
        for (c, s, _), r in self.rows.items():
            groups.setdefault((c, s), []).append(r["scores"])
        summarised = {c for c, v in summary.items() if isinstance(v, dict) and any(n in v for n in self.metrics)}
        for cell in sorted(set(self.cells()) | summarised):
            for name, decl in self.metrics.items():
                for seed in self.seeds:
                    rows = groups.get((cell, seed))
                    if not rows:
                        raise Invalid(f"{self.role}: the sidecar has no {cell} rows for seed {seed}, which the record "
                                      f"lists (seeds {self.seeds}, summary cells {sorted(summarised)})")
                    try:
                        got = unit_stats.value(decl, [sc[name] for sc in rows])
                    except unit_stats.StatsError as e:
                        raise Invalid(f"{self.role}: {cell} / {name} / seed {seed}: {e}") from None
                    want = _get(summary, (cell, name, "seeds", str(seed)))
                    if not isinstance(want, (int, float)) or isinstance(want, bool):
                        raise Invalid(f"{self.role}: the record's summary has no {cell} / {name} / seed {seed}")
                    if not math.isfinite(got):
                        raise Invalid(f"{self.role}: {cell} / {name} / seed {seed} is not a finite number "
                                      f"({got!r} from the stats, {want!r} in the summary)")
                    if abs(got - want) > CONSISTENCY_TOL:
                        raise Invalid(f"{self.role}: the sidecar does not match its record: {cell} / {name} / seed "
                                      f"{seed} is {got!r} from the stats, {want!r} in the summary")

    def describe(self):
        r = self.record
        return {"dir": str(self.dir), "run_id": _echo(r.get("run_id")), "config": _echo(r.get("config")),
                "lineage": _echo(_get(r, ("lineage", "kind"))), "gpu": _echo(_get(r, ("method_env", "gpu"))),
                "attestation": _echo(_get(r, ("attestation", "level"))), "smoke": bool(r.get("smoke"))}


# ----------------------------------------------------------------------------- the paired table
class _Sums:
    """synaptext.audit's Metric interface over sufficient statistics: called with row indices into `stats`, it returns the
    metric over those rows (or, for a DiD, the metric on the real cell's rows minus that on the control's)."""

    def __init__(self, decl, stats, cell=None, did=None):
        self.decl, self.stats, self.cell, self.did = decl, stats, cell, did
        self.lower_is_better = not decl["higher_is_better"]  # a boolean: Arm.load refuses anything else

    def value(self, idx):
        return unit_stats.aggregate(self.decl, self.stats[idx].sum(axis=0).tolist(), len(idx))

    def __call__(self, t, p):
        if self.did is None:
            return self.value(p)
        c = self.cell[p]
        return self.value(p[c == self.did[0]]) - self.value(p[c == self.did[1]])

    def better(self, a, b):
        """a - b, signed so that > 0 means a is better."""
        return (b - a) if self.lower_is_better else (a - b)


class Paired:
    """The rows both arms share for some cells, aligned: row i of the variant and row n + i of the anchor are the same
    (cell, seed, unit). `coin` labels the rows that swap arms together: the unit, or its reference text when `text`
    (unit -> text key) is given."""

    def __init__(self, va, an, cells, text=None):
        keys = sorted((c, s, i) for c in cells for s, i in va.keys(c))
        self.keys, self.va, self.an, self.n = keys, va, an, len(keys)
        self.cell = np.array([k[0] for k in keys], dtype=object)
        self.seed = np.array([k[1] for k in keys])
        self.unit = np.array([k[2] for k in keys], dtype=object)
        self.coin = self.unit if text is None else np.array([text[i] for i in self.unit], dtype=object)
        self.iv, self.ia = np.arange(self.n), np.arange(self.n, 2 * self.n)

    def metric(self, name, did=None):
        st = [self.va.rows[k]["scores"][name] for k in self.keys] + [self.an.rows[k]["scores"][name] for k in self.keys]
        return _Sums(self.va.metrics[name], np.asarray(st, dtype=float), np.concatenate([self.cell, self.cell]), did)

    def per_seed(self, m, arm, mask=None):
        """The metric per seed for one arm ("variant" or "against"), over the rows in mask (default: all)."""
        idx, seed = (self.iv if arm == "variant" else self.ia), self.seed
        if mask is not None:
            idx, seed = idx[mask], seed[mask]
        return _value(m, idx, idx, seed)[1]


def _two_sided(m, pr, mask, n_perm, rng_seed, salt):
    """Seed-averaged difference (better-oriented) and its two-sided swap p over the rows in mask, with the one-sided
    p values of the same draws (the second call replays the first's coins with the arms exchanged)."""
    iv, ia, seed, coin = pr.iv[mask], pr.ia[mask], pr.seed[mask], pr.coin[mask]
    obs, p_better = swap_test(m, iv, iv, ia, seed, n_perm, _rng(rng_seed, *salt), pair=coin)
    _, p_worse = swap_test(m, iv, ia, iv, seed, n_perm, _rng(rng_seed, *salt), pair=coin)
    return obs, min(1.0, 2 * min(p_better, p_worse)), p_better, p_worse


def _sd(vals):
    return float(np.std(vals, ddof=1)) if len(vals) > 1 else None


# ----------------------------------------------------------------------------- the request
def _request(req):
    if not isinstance(req, dict):
        raise CompareError("the request must be a JSON object")
    if req.get("paired", True) is not True:
        raise CompareError("unpaired comparisons (--against zoo:...) are not implemented yet; M1a compares paired runs")
    for k in ("variant", "against", "protocol"):
        if not req.get(k):
            raise CompareError(f"the request has no {k!r}")
    proto = req["protocol"]
    metrics = proto.get("metrics") or {}
    primary, report = list(metrics.get("primary") or []), list(metrics.get("report") or [])
    if not primary:
        raise CompareError("protocol.metrics.primary is empty")
    headline = proto.get("headline") or (primary[0] if len(primary) == 1 else None)
    if headline not in primary:
        raise CompareError(f"protocol.headline {headline!r} must be one of the primary metrics {primary}")
    cmp = dict(proto.get("compare") or {})
    for k, want in (("test", "swap"), ("correction", "holm"), ("per_participant", "bh")):
        if cmp.get(k, want) != want:
            raise CompareError(f"compare.{k} = {cmp[k]!r} is not implemented (M1a: {want!r})")
    unit, manifest = cmp.get("unit", "sample"), proto.get("manifest")
    if unit not in SWAP_UNITS:
        raise CompareError(f"compare.unit = {unit!r} is not one of {tuple(SWAP_UNITS)}")
    if manifest is not None and not (isinstance(manifest, dict)
                                     and all(isinstance(manifest.get(k), str) for k in ("path", "sha256"))):
        raise CompareError(f"protocol.manifest must be an object with the strings path and sha256, got {manifest!r}")
    if unit == "text" and manifest is None:
        raise CompareError("compare.unit = 'text' needs protocol.manifest (path, sha256): the split manifest says which "
                           "units share a reference text")
    n, alpha, smin = cmp.get("n", 10000), cmp.get("alpha", 0.05), cmp.get("seeds_min", 3)
    if not isinstance(n, int) or isinstance(n, bool) or n < 1:
        raise CompareError(f"compare.n must be a positive integer, got {n!r}")
    if not isinstance(alpha, (int, float)) or not 0 < alpha < 1:
        raise CompareError(f"compare.alpha must be in (0, 1), got {alpha!r}")
    if not isinstance(smin, int) or isinstance(smin, bool) or smin < 2:
        raise CompareError(f"compare.seeds_min must be an integer >= 2 (the verdict compares |diff| with the seed SDs, "
                           f"which need two seeds), got {smin!r}")
    brain = cmp.get("brain_specific")
    if not isinstance(brain, list) or not brain or not all(isinstance(c, str) and c for c in brain):
        raise CompareError(f"compare.brain_specific must name at least one control, got {brain!r}: better needs a "
                           f"difference-in-differences against a control (docs/design/dev-layer.md 3.9)")
    decoding = proto.get("decoding", "autoregressive")
    if decoding not in DECODING_PREFIX or decoding == "teacher_forced":
        raise CompareError(f"protocol.decoding {decoding!r}: the comparison outcome needs autoregressive decoding or a "
                           f"classifier (classify)")
    real_input = proto.get("input", REAL_INPUT)
    if not isinstance(real_input, str) or not real_input.isidentifier() or not real_input.islower() \
            or real_input in brain:
        raise CompareError(f"protocol.input must be a lower-case name that is not a control, got {real_input!r}")
    level = proto.get("attestation")
    if level is not None and level not in ATTESTATION_LEVELS:
        raise CompareError(f"protocol.attestation {level!r} is not one of {ATTESTATION_LEVELS}")
    rng_seed = req.get("rng_seed", 0)
    if not isinstance(rng_seed, int) or isinstance(rng_seed, bool) or rng_seed < 0:
        raise CompareError(f"rng_seed must be a non-negative integer, got {rng_seed!r}")
    return {"primary": primary, "report": [m for m in report if m not in primary], "headline": headline, "n": n,
            "alpha": float(alpha), "seeds_min": smin, "prefix": DECODING_PREFIX[decoding], "decoding": decoding,
            "input": real_input, "unit": unit, "manifest": manifest,
            "required": list(_get(proto, ("controls", "required")) or []),
            "brain_specific": list(brain), "attestation": level,
            "id": proto.get("id"), "sha256": proto.get("sha256"), "rng_seed": rng_seed}


def _text_keys(manifest, ids):
    """Unit id -> the key of its reference text (text_key_sha256), from the split manifest the protocol names; every
    unit of `ids` must be in it."""
    p = Path(manifest["path"])
    try:
        got = _sha256(p)
        if got != manifest["sha256"]:
            raise CompareError(f"the split manifest {p} has sha256 {got}, the protocol states {manifest['sha256']}")
        units = _get(_loads(p.read_text(encoding="utf-8")), ("units",))
    except (OSError, ValueError) as e:
        raise CompareError(f"the split manifest {p} cannot be read: {e}") from None
    if not isinstance(units, list) or not all(
            isinstance(u, dict) and isinstance(u.get("id"), str) and isinstance(u.get("text_key_sha256"), str)
            for u in units):
        raise CompareError(f"the split manifest {p} has no list of units with id and text_key_sha256")
    keys = {u["id"]: u["text_key_sha256"] for u in units}
    lacking = sorted(set(ids) - set(keys))
    if lacking:
        raise CompareError(f"the split manifest {p.name} does not list {len(lacking)} of the runs' units (first: "
                           f"{lacking[0]})")
    return keys


def _comparable(rule, va, an):
    for path in SAME:
        a, b = _get(va.record, path), _get(an.record, path)
        if a != b:
            raise NotComparable(f"{'.'.join(path)} differs ({a!r} vs {b!r})")
    for k in ("id", "sha256"):
        if rule[k] is not None and _get(va.record, ("protocol", k)) != rule[k]:
            raise NotComparable(f"the runs' protocol.{k} {_get(va.record, ('protocol', k))!r} is not the "
                                f"request's {rule[k]!r}")
    if va.record.get("split") not in ("val", "test"):
        raise NotComparable(f"split {va.record.get('split')!r} is not val or test")
    missing = [m for m in rule["primary"] + rule["report"] if m not in va.metrics]
    if missing:
        raise NotComparable(f"the runs do not score {missing} (units.metrics has {sorted(va.metrics)})")
    for m in rule["primary"] + rule["report"]:  # a plugin metric: the same code scored both arms
        if ":" in m and va.plugin_metrics.get(m) != an.plugin_metrics.get(m):
            raise NotComparable(f"plugin metric {m} was scored by different code in the two arms (sha256 "
                                f"{va.plugin_metrics.get(m)} vs {an.plugin_metrics.get(m)})")


def _check_reference_side(va, an, shared):
    """Both arms score the same labels, so the statistics that depend on the reference alone (BLEU's ref_len, a
    ratio's denominator; unit_stats.reference_side) must be identical per (cell, seed, unit). Then no swap of arms
    changes a ratio's denominator, and a metric defined on the observed data is defined on every draw."""
    for name, decl in va.metrics.items():
        idx = unit_stats.reference_side(decl)
        if not idx:
            continue
        for c in shared:
            for s, i in sorted(va.keys(c)):
                a = [va.rows[(c, s, i)]["scores"][name][j] for j in idx]
                b = [an.rows[(c, s, i)]["scores"][name][j] for j in idx]
                if a != b:
                    raise Invalid(f"the arms' reference-side {name} statistics differ for unit {i} (cell {c}, seed "
                                  f"{s}): {a} vs {b}; both arms score the same labels")


# ----------------------------------------------------------------------------- the comparison
def compare(req):
    """Compare the request's variant with its anchor; returns the verdict document (see docs/compare.md)."""
    rule = _request(req)
    va, an = Arm("variant", req["variant"]), Arm("against", req["against"])
    doc = {"ok": True, "schema": SCHEMA, "exploratory": bool(req.get("exploratory")),
           "split": _echo(va.record.get("split")), "test_use": req.get("test_use"), "protocol": {"id": rule["id"], "sha256": rule["sha256"]},
           "rule": _rule_doc(rule), "arms": {"variant": va.describe(), "against": an.describe()}, "scale": "fraction",
           "reasons": []}
    try:  # a malformed record is invalid evidence, whatever else differs
        for arm in (va, an):
            arm.check_record()
    except Invalid as e:
        return _finish(doc, "invalid", [str(e)])
    _comparable(rule, va, an)

    try:
        for arm in (va, an):
            failed = arm.guard_failures()
            if failed:
                raise Invalid(f"{arm.role}: guard(s) failed: {', '.join(failed)}")
        for arm in (va, an):
            arm.load()
            arm.check_summary()
    except Invalid as e:
        return _finish(doc, "invalid", [str(e)])

    if va.seeds != an.seeds:
        raise NotComparable(f"seed lists differ ({va.seeds} vs {an.seeds})")
    real = f"{rule['prefix']}_{rule['input']}"
    shared = sorted(set(va.cells()) & set(an.cells()))
    if real not in shared:
        raise NotComparable(f"both runs need the real cell {real}")
    for c in shared:
        if va.keys(c) != an.keys(c):
            raise NotComparable(f"cell {c}: the runs do not cover the same (unit, seed) pairs")
    try:
        _check_reference_side(va, an, shared)
    except Invalid as e:
        return _finish(doc, "invalid", [str(e)])
    only = {arm.role: sorted(set(arm.cells()) - set(shared)) for arm in (va, an)}
    doc["seeds"] = va.seeds
    doc["n_units"] = len({i for s, i in va.keys(real)})
    doc["n_participants"] = len({va.participant[i] for s, i in va.keys(real)})
    text = None  # unit -> its reference text, when one coin swaps a text
    if rule["manifest"] is not None:
        try:
            keys = _text_keys(rule["manifest"], {i for c in shared for _, i in va.keys(c)})
        except CompareError as e:
            if rule["unit"] == "text":
                raise
            log(f"the units' texts are not counted: {e}")
        else:
            doc["n_texts"] = len({keys[i] for _, i in va.keys(real)})
            if rule["unit"] == "text":
                text = keys
            elif rule["decoding"] == "autoregressive" and doc["n_texts"] < doc["n_units"]:
                doc["note"] = (f"the {doc['n_units']} units hold {doc['n_texts']} reference texts, and this protocol "
                               "counts every unit as independent: its p values are too small when several people read "
                               "the same text. A protocol with compare.unit = \"text\" swaps each text once, for "
                               "everyone who read it.")

    reasons = []
    if len(va.seeds) < rule["seeds_min"]:
        reasons.append(f"{len(va.seeds)} seed{'' if len(va.seeds) == 1 else 's'}, the protocol needs "
                       f"{rule['seeds_min']}")
    for c in rule["required"]:
        cell = f"{rule['prefix']}_{c}"
        lacking = [arm.role for arm in (va, an) if cell not in arm.cells()]
        if lacking:
            reasons.append(f"required control {c}: no {cell} cell in the {' and '.join(lacking)} run")
    if rule["attestation"] is not None:
        for arm in (va, an):
            lvl = _get(arm.record, ("attestation", "level"))
            if lvl not in ATTESTATION_LEVELS or ATTESTATION_LEVELS.index(lvl) < ATTESTATION_LEVELS.index(rule["attestation"]):
                reasons.append(f"{arm.role}: attestation level {lvl!r} is below the protocol's {rule['attestation']!r}")
    for arm in (va, an):
        if arm.record.get("smoke"):
            reasons.append(f"{arm.role}: a smoke run")
    if any(only.values()):
        doc["cells_in_one_arm_only"] = only

    try:  # metrics over subsets of units; a metric undefined on one (all references empty) is invalid
        pr = Paired(va, an, [real], text)
        all_rows = np.ones(pr.n, dtype=bool)
        log(f"{doc['n_units']} units x {len(va.seeds)} seeds; swap tests with {rule['n']} draws")
        coins = len(set(pr.coin.tolist()))
        # the smallest two-sided p of so many coins, times Holm's factor for the smallest of the primary metrics
        if 2 * len(rule["primary"]) * 0.5 ** coins >= rule["alpha"]:
            reasons.append(f"{coins} {SWAP_UNITS[rule['unit']]}{'' if coins == 1 else 's'}: their arms can be swapped in "
                           f"only {2 ** coins} ways, so no p value of the headline below {rule['alpha']:g} is possible")

        # raw difference per metric
        metrics = {}
        for k, name in enumerate(rule["primary"] + rule["report"]):
            m = pr.metric(name)
            vv, av = pr.per_seed(m, "variant"), pr.per_seed(m, "against")
            obs, p, p_b, p_w = _two_sided(m, pr, all_rows, rule["n"], rule["rng_seed"], (1, k))
            per_seed, p_per_seed = [], {}
            for j, s in enumerate(va.seeds):
                _, ps, _, _ = _two_sided(m, pr, pr.seed == s, rule["n"], rule["rng_seed"], (2, k, j))
                per_seed.append({"seed": s, "variant": vv[j], "against": av[j], "diff": vv[j] - av[j]})
                p_per_seed[str(s)] = ps
            sd_v, sd_a = _sd(vv), _sd(av)
            diff = float(np.mean(vv) - np.mean(av))
            metrics[name] = {
                "primary": name in rule["primary"], "headline": name == rule["headline"],
                "higher_is_better": not m.lower_is_better, "cell": real,
                "variant": float(np.mean(vv)), "against": float(np.mean(av)), "diff": diff, "diff_better": obs,
                "diff_seed_sd": {"variant": sd_v, "against": sd_a},
                # undefined (None) with fewer than two seeds: that case is inconclusive, never "within the seed spread"
                "exceeds_seed_sd": None if sd_v is None or sd_a is None else bool(abs(diff) > max(sd_v, sd_a)),
                "p_raw": p, "p_one_sided": {"better": p_b, "worse": p_w}, "per_seed": per_seed, "p_per_seed": p_per_seed}
            log(f"{name}: diff {diff:+.4f}, p {p:.4g}")
        adj = holm([metrics[n]["p_raw"] for n in rule["primary"]])
        for name, a in zip(rule["primary"], adj):
            metrics[name]["p_holm"] = float(a)
        doc["metrics"] = metrics
        head = metrics[rule["headline"]]
        if head["exceeds_seed_sd"] is None:
            reasons.append("seed SD undefined with fewer than 2 seeds")

        # difference-in-differences against each brain-specific control, on the headline
        did = {}
        for k, c in enumerate(rule["brain_specific"]):
            ctrl = f"{rule['prefix']}_{c}"
            if ctrl not in shared:
                did[c] = {"cell": ctrl, "missing": True}
                if c not in rule["required"]:
                    reasons.append(f"brain-specific control {c}: no {ctrl} cell in both runs")
                continue
            pair = Paired(va, an, [real, ctrl], text)
            m = pair.metric(rule["headline"], did=(real, ctrl))
            obs, p = swap_test(m, pair.iv, pair.iv, pair.ia, pair.seed, rule["n"], _rng(rule["rng_seed"], 3, k),
                               pair=pair.coin)
            pv, pa = pair.per_seed(m, "variant"), pair.per_seed(m, "against")
            gv, ga = float(np.mean(pv)), float(np.mean(pa))
            # The swap test holds each seed's model fixed, so it does not count the spread between trainings: a DiD
            # passes only when it also exceeds both arms' seed SDs of (real - control), as the headline must.
            sd_v, sd_a = _sd(pv), _sd(pa)
            exceeds = None if sd_v is None or sd_a is None else bool(abs(gv - ga) > max(sd_v, sd_a))
            did[c] = {"cell": ctrl, "variant_real_minus_ctrl": gv, "against_real_minus_ctrl": ga, "diff": gv - ga,
                      "diff_better": obs, "p": p, "diff_seed_sd": {"variant": sd_v, "against": sd_a},
                      "exceeds_seed_sd": exceeds,
                      "passes": bool(obs > 0 and p < rule["alpha"] and exceeds is True)}
            spread = "; within the seed spread" if p < rule["alpha"] and exceeds is False else ""
            log(f"DiD vs {c}: {gv - ga:+.4f}, p {p:.4g}{spread}")
        doc["did"] = did

        # per participant, headline
        parts = sorted({va.participant[i] for _, i in va.keys(real)})
        m = pr.metric(rule["headline"])
        part_unit = np.array([va.participant[i] for i in pr.unit], dtype=object)
        prow = []
        for k, who in enumerate(parts):
            mask = part_unit == who
            obs, p, _, _ = _two_sided(m, pr, mask, rule["n"], rule["rng_seed"], (4, k))
            vv, av = pr.per_seed(m, "variant", mask), pr.per_seed(m, "against", mask)
            prow.append({"participant": who, "n_units": len(set(pr.unit[mask])), "variant": float(np.mean(vv)),
                         "against": float(np.mean(av)), "diff": float(np.mean(vv) - np.mean(av)), "diff_better": obs,
                         "p": p})
        for row, q in zip(prow, bh([r["p"] for r in prow])):
            row["q_bh"] = float(q)
            row["significant"] = bool(q < rule["alpha"])
        doc["per_participant"] = {"k": sum(r["significant"] for r in prow), "n": len(prow),
                                  "k_better": sum(r["significant"] and r["diff_better"] > 0 for r in prow),
                                  "k_worse": sum(r["significant"] and r["diff_better"] < 0 for r in prow), "rows": prow}

        # every shared cell, shown. The real cell decides the verdict; the brain-specific controls enter it only through
        # the DiD; the teacher-forced cells (their own table) never enter it.
        doc["cells"], doc["teacher_forced"] = {}, {}
        did_cells = {f"{rule['prefix']}_{c}" for c in rule["brain_specific"]}
        for c in shared:
            pc = Paired(va, an, [c])
            row = {}
            for name in rule["primary"] + rule["report"]:
                mc = pc.metric(name)
                vv, av = pc.per_seed(mc, "variant"), pc.per_seed(mc, "against")
                row[name] = {"variant": float(np.mean(vv)), "variant_sd": _sd(vv), "against": float(np.mean(av)),
                             "against_sd": _sd(av), "diff": float(np.mean(vv) - np.mean(av))}
            table = doc["teacher_forced"] if c.startswith(TEACHER_FORCED_PREFIX) else doc["cells"]
            table[c] = {"in_verdict": c == real, "in_did": c in did_cells, "metrics": row}
        doc["nulls"] = {arm.role: _get(arm.record, ("summary", real, rule["headline"], "null")) for arm in (va, an)}
    except (ValueError, ZeroDivisionError, OverflowError) as e:  # unit_stats.StatsError is a ValueError
        return _invalid_statistics(doc, f"a metric is undefined on a subset of the units: {e}"
                                   if isinstance(e, unit_stats.StatsError)
                                   else f"a statistic cannot be computed ({type(e).__name__}: {e})")
    # a backstop: the checks on the statistics leave no way to a value that is not finite
    bad = _non_finite({k: doc[k] for k in STATISTICS_KEYS if k in doc})
    if bad is not None:
        return _invalid_statistics(doc, f"a computed statistic is not finite: {'.'.join(bad)}")

    if reasons:
        return _finish(doc, "inconclusive", reasons)
    alpha = rule["alpha"]
    sig = head["p_holm"] < alpha and head["exceeds_seed_sd"] is True
    why = (f"{rule['headline']} {head['variant']:.4f} vs {head['against']:.4f} (diff {head['diff']:+.4f}); "
           f"Holm p {head['p_holm']:.4g}; seed SDs {_fmt(head['diff_seed_sd']['variant'])} (variant) / "
           f"{_fmt(head['diff_seed_sd']['against'])} (against)")
    if sig and head["diff_better"] > 0:
        failing = [c for c in rule["brain_specific"] if not did[c].get("passes")]
        if failing:
            return _finish(doc, "better_not_brain_specific",
                           [why, f"the gain is not specific to the brain input: DiD vs {', '.join(failing)} "
                                 f"does not pass"])
        return _finish(doc, "better", [why, f"every DiD passes ({', '.join(rule['brain_specific'])})"])
    if sig and head["diff_better"] < 0:
        return _finish(doc, "worse", [why])
    if head["p_holm"] < alpha and head["exceeds_seed_sd"] is False:
        why += "; significant, but within the seed spread"
    return _finish(doc, "no_detectable_difference", [why])


def _fmt(x):
    return "n/a" if x is None else f"{x:.4f}"


def _invalid_statistics(doc, reason):
    """Invalid, with no partial statistics left in the result."""
    for k in STATISTICS_KEYS:
        doc.pop(k, None)
    return _finish(doc, "invalid", [reason])


def _finish(doc, verdict, reasons):
    doc["verdict"] = verdict
    doc["exit_code"] = VERDICT_EXIT[verdict]
    doc["reasons"] = list(reasons)
    return doc


def _rule_doc(rule):
    return {"headline": rule["headline"], "primary": rule["primary"], "report": rule["report"],
            "decoding": rule["decoding"], "input": rule["input"], "unit": rule["unit"], "test": "swap",
            "n": rule["n"], "alpha": rule["alpha"],
            "correction": "holm", "per_participant": "bh", "seeds_min": rule["seeds_min"],
            "required_controls": rule["required"], "brain_specific": rule["brain_specific"],
            "attestation": rule["attestation"],
            "description": (f"seed-averaged difference, seeds paired; swap test, one coin per {SWAP_UNITS[rule['unit']]}, "
                            "two-sided; Holm across the primary metrics; verdict on the headline only, |diff| above both "
                            "arms' seed SDs; DiD per brain-specific control, one-sided, |DiD| above both arms' seed SDs, "
                            "every one needed for better; BH across participants")}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m synaptext.compare", description=__doc__.split("\n\n")[0])
    ap.add_argument("--request", default="-", help="the request as `synaptext compare` writes it (default: stdin)")
    args = ap.parse_args(argv)
    out = sys.stdout
    try:
        req = json.load(sys.stdin if args.request == "-" else open(args.request))
        with contextlib.redirect_stdout(sys.stderr):
            doc = compare(req)
        code = doc["exit_code"]
    except CompareError as e:
        doc, code = {"ok": False, "error": str(e)}, 1
    except Exception as e:
        traceback.print_exc()
        doc, code = {"ok": False, "error": f"{type(e).__name__}: {e}"}, 1
    try:  # strict JSON: Rust's serde rejects NaN and Infinity, so a non-finite value is an error, never printed
        text = json.dumps(doc, ensure_ascii=False, default=str, allow_nan=False)
    except ValueError as e:
        doc, code = {"ok": False, "error": f"the result holds a non-finite number ({e})"}, 1
        text = json.dumps(doc)
    try:  # a lone surrogate (from a path, say) has no UTF-8 encoding: an error, never half a line
        data = (text + "\n").encode("utf-8")
    except UnicodeEncodeError:
        doc, code = {"ok": False, "error": "the result holds a string that is not valid Unicode (a lone surrogate)"}, 1
        data = (json.dumps(doc) + "\n").encode("utf-8")
    out.flush()  # UTF-8 bytes whatever the locale's encoding: Rust reads UTF-8
    if hasattr(out, "buffer"):
        out.buffer.write(data)
        out.buffer.flush()
    else:
        out.write(data.decode("utf-8"))
        out.flush()
    return code


if __name__ == "__main__":
    sys.exit(main())
