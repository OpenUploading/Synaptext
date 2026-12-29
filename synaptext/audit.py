"""`synaptext audit`: this bench's leakage and shortcut controls applied to a decoder that is not ours (docs/experiments.md T7.3).

File mode: the user gives prediction files, nothing of theirs runs here. One row per test item: id, y_true, y_pred
(retrieval: rank), optional fold and seed, and grouping columns (trial, session, participant, sentence, ...). A split file
(id, fold, role, grouping columns, train rows included) lets the leakage check see the train side; control files (same
schema as the predictions: noise, zero, shuffled_input, shuffled_train, lm_only, peripheral_only, any name) are compared with the real
predictions. Model mode (synaptext/audit_models.py) runs the user's fit_predict, writes the same files and audits them
here, so there is a single scoring path.

The checks implement the evaluation rules of docs/protocol.md §3:
  split_leakage      rule 3 (and rule 5's sentence/story-disjoint splits): no held-out group in train and test of a fold
  permutation_null   rule 2: observed score against re-pairing y_true with y_pred, whole units at a time (class Units)
  per_group          rule 2: score and pairing-null p per participant
  control_<name>     rules 4, 5, 7: the real predictions beat each control (paired swap test)
  distinct_outputs   generation: a decoder that emits a handful of sentences (E2.3) is warned about
  retrieval_chance   rule 6: top-k hits against top_k / candidate-set size
  missing_predictions  classification: rows without a prediction count as wrong, and are counted here
  decoding           rule 5: generation scored with teacher forcing fails (the reference text is an input)
  same_output        generation: the share of items whose text is the same with the real input and with an input
                     control (noise, zero, shuffled_input) is at most same_output_max
  input_controls     rule 5: a generation audit without a noise or zero control is incomplete

Every score (real, null, per group, controls, model mode's refit null) is computed the same way: by default one score
over all predictions of a seed (pooled); with [aggregate] per_fold and/or by, the score of each fold (within each `by`
group), the mean over folds, then the mean over groups, which is how most papers and our own records average.

Invoked by `synaptext audit` (crates/bench-cli/src/audit) as `python -m synaptext.audit --out-root DIR` with the validated,
normalised spec as JSON on stdin; prints one JSON document on stdout ({"ok", "record_path", "record"} or {"ok": false,
"error"}). Everything else, including anything the user's code prints, goes to stderr. Python callers can use
run_spec(spec, out_root) directly; audit() and audit_files() at the end of this module are the notebook entry, which
runs `synaptext audit` itself (synaptext/audit_api.py).
"""
import argparse
import contextlib
import csv
import hashlib
import json
import math
import os
import sys
import traceback
from collections import Counter
from pathlib import Path

import numpy as np

from . import unit_stats as U
from .datacard.keys import loose2

SCHEMA = 1
TASK_METRICS = {
    "classification": ("accuracy", "balanced_accuracy"),
    "generation": ("wer", "cer", "bleu1", "bleu2", "bleu3", "bleu4", "rouge1_f"),
    "retrieval": ("top_k",),
}
LOWER_IS_BETTER = {"wer", "cer"}
DEFAULT_COLUMNS = {"id": "id", "y_true": "y_true", "y_pred": "y_pred", "fold": "fold", "seed": "seed", "rank": "rank",
                   "role": "role"}
DISTINCT_WARN = 0.10           # generation default: fewer distinct predictions than this share of items is warned about
NULL_VS_CHANCE_POINTS = 2.0    # a pairing-null mean this far from nominal chance is noted (leakage audit H1.1)
INPUT_CONTROLS = ("noise", "zero")
# Controls that replace the neural input of the same decoder: the same_output check compares their text with the real
SIGNAL_CONTROLS = ("noise", "zero", "shuffled_input")
SAME_OUTPUT_MAX = 0.5          # generation default: a larger share of items with the same text with and without the signal fails
# Every generation record reports these for the real input and each control (summary.text_metrics)
TEXT_METRICS = ("bleu1", "bleu2", "bleu3", "bleu4", "rouge1_f", "wer")
TEACHER_FORCING = ("teacher_forcing", "teacher_forced")
CONTROL_INPUT = {"noise": "noise input", "zero": "all-zero input", "shuffled_input": "another item's input",
                 "shuffled_train": "a model trained on shuffled pairs", "lm_only": "the language model alone",
                 "peripheral_only": "peripheral (EOG/EMG) channels alone"}
# Controls whose input holds no recording: one that scores above its own pairing null needs no signal to do so
NO_SIGNAL_CONTROLS = ("noise", "zero", "lm_only")
MISSING = ("", "nan", "NaN", "None")  # a label or prediction that is not there, as text


class AuditError(Exception):
    """Bad input: reported to the user as an error (exit 1), never as a verdict."""


# ----------------------------------------------------------------------------- reading files
QUOTING = "a value that starts with a double quote must itself be quoted, with the quotes in it doubled"


def _whole_rows(cells, path, where):
    """Refuse a cell of a tab-separated file that holds a tab and a line break: from a value that starts with a double
    quote and is not quoted itself, the reader runs on to the next quote, over the rows between."""
    if any(c and "\t" in c and ("\n" in c or "\r" in c) for c in cells):
        raise AuditError(f"{path}: {where} has a cell with a tab and a line break, so it may hold other rows: {QUOTING}")


def read_table(path) -> list[dict]:
    """Rows of a CSV, TSV (.tsv/.tab) or JSON Lines (.jsonl/.ndjson) file, as dicts."""
    p = Path(path)
    rows = []
    try:
        if p.suffix.lower() in (".jsonl", ".ndjson"):
            # not splitlines(): JSON strings may hold U+2028, U+2029 and U+0085, where that splits too
            for i, line in enumerate(p.read_text(encoding="utf-8-sig").split("\n"), 1):
                if line.strip():
                    try:
                        rows.append(json.loads(line))
                    except ValueError as e:
                        raise AuditError(f"{p}:{i}: not JSON: {e}") from None
                    if not isinstance(rows[-1], dict):
                        raise AuditError(f"{p}:{i}: not a JSON object")
        else:
            with open(p, newline="", encoding="utf-8-sig") as f:  # -sig: Excel's UTF-8 files start with a byte-order mark
                tabs = p.suffix.lower() in (".tsv", ".tab")
                rd = csv.DictReader(f, delimiter="\t" if tabs else ",")
                if tabs:
                    _whole_rows(rd.fieldnames or (), p, "the header")
                for r in rd:
                    extra = r.pop(None, [])  # cells beyond the header
                    if tabs:
                        _whole_rows([*r.values(), *extra], p, f"row {len(rows) + 1}")
                    if any(extra) or None in r.values():  # None: a cell the row does not have
                        have = len(rd.fieldnames) + len(extra) - sum(v is None for v in r.values())
                        raise AuditError(f"{p}:{rd.line_num}: {have} cells, but the header has {len(rd.fieldnames)}: "
                                         "quote a value that holds the separator")
                    rows.append(r)
    except UnicodeDecodeError as e:
        raise AuditError(f"{p}: not UTF-8 text ({e.reason} at byte {e.start}): save the file as UTF-8") from None
    except csv.Error as e:  # a quote that is never closed makes one cell of the rest of the file
        raise AuditError(f"{p}: row {len(rows) + 1} cannot be read: {e} ({QUOTING})") from None
    if not rows:
        raise AuditError(f"{p}: no rows")
    return rows


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _text(v) -> str:
    """Labels, ids and group values are compared as text: 1 and "1" are the same label, 1 and 1.0 are not."""
    return "" if v is None else str(v)


def _column(rows, col, path, required=True):
    missing = [i for i, r in enumerate(rows) if col not in r]
    if missing and required:
        raise AuditError(f"{path}: column {col!r} missing (first at row {missing[0] + 1})")
    if missing:
        return None
    return np.array([_text(r[col]) for r in rows], dtype=object)


def _some(values, k=3):
    """Up to k distinct values, for a message."""
    vs = sorted(set(values), key=_natural)
    return ", ".join(repr(v) for v in vs[:k]) + (", ..." if len(vs) > k else "")


def _number(v):
    try:
        x = float(v)
    except ValueError:
        return None
    return x if math.isfinite(x) else None


def check_labels(true, pred, path, real=None):
    """Predicted labels must be written as the true ones are: with no label in common every item would count as wrong.
    real: the real predictions, when pred is a control's: its labels may be known from them, and a control that always
    gives one label may give one this test set lacks."""
    t, p = set(true), set(pred) - set(MISSING)
    if t & p:
        return
    if not p:
        if real is None:
            raise AuditError(f"{path}: every prediction is empty")
        return
    if {_number(v) for v in t} & ({_number(v) for v in p} - {None}):
        raise AuditError(f"{path}: the same labels are written in two ways, {_some(p)} as predictions and {_some(t)} as "
                         "y_true: labels are compared as text, so write both alike")
    if real is None or (len(p) > 1 and not p & set(real)):
        raise AuditError(f"{path}: no predicted label ({_some(p)}) is among the labels of y_true ({_some(t)})")


def unit_roles(spec):
    """The grouping roles units_of takes its default units from: `trial` (not for generated text) and, for
    classification, the held-out unit. Empty when `perm_unit` names the unit."""
    if spec.get("perm_unit") or spec["task"] == "generation":
        return []
    roles = ["trial"] + ([spec.get("held_out_unit")] if spec["task"] == "classification" else [])
    return [r for r in dict.fromkeys(roles) if r in spec["groups"]]


class Table:
    """One prediction file: arrays id, seed, y_true, y_pred (or rank), fold, and one array per group role."""

    def __init__(self, path, spec, name, need_true=True):
        cols, task = spec["columns"], spec["task"]
        rows = read_table(path)
        self.name, self.path = name, str(path)
        self.id = _column(rows, cols["id"], path)
        self.seed = _column(rows, cols["seed"], path, required=False)
        if self.seed is None:
            self.seed = np.full(len(rows), "0", dtype=object)
        self.fold = _column(rows, cols["fold"], path, required=False)
        if task == "retrieval":
            ranks = [_number(v) for v in _column(rows, cols["rank"], path)]
            bad = [i for i, x in enumerate(ranks) if x is None or x != int(x)]
            if bad:
                raise AuditError(f"{path}: column {cols['rank']!r} must hold integer ranks (1 = best); row {bad[0] + 1} has "
                                 f"{_text(rows[bad[0]][cols['rank']])!r}. Break ties before ranking: a candidate tied "
                                 "with others has no whole rank")
            self.rank = np.array(ranks, dtype=int)
            if (self.rank < 1).any():
                raise AuditError(f"{path}: ranks start at 1")
            n_cand = (spec.get("retrieval") or {}).get("candidates")
            if n_cand and (self.rank > n_cand).any():
                raise AuditError(f"{path}: rank {self.rank.max()} is beyond the {n_cand} candidates of [retrieval]")
            # the true candidate of each row, optional: rows with the same one are not independent (class Units)
            self.y_true, self.y_pred = _column(rows, cols["y_true"], path, required=False), None
        else:
            self.y_true = _column(rows, cols["y_true"], path, required=need_true)
            self.y_pred = _column(rows, cols["y_pred"], path)
            self.rank = None
            if task == "classification" and self.y_true is not None:
                bad = np.flatnonzero(np.isin(self.y_true, MISSING))
                if len(bad) and need_true:
                    raise AuditError(f"{path}: {len(bad)} rows have no y_true (first at row {bad[0] + 1})")
        self.groups, whole = {}, unit_roles(spec) if need_true else []
        for role, col in spec["groups"].items():
            # a role the nulls move whole is in every row or in none (then units_from_split looks for it in the split)
            g = _column(rows, col, path, required=role in whole and any(col in r for r in rows))
            if g is not None:
                self.groups[role] = g
        used = {spec.get("held_out_unit"), spec.get("perm_unit"), spec.get("perm_within"), spec.get("per_group"),
                (spec.get("aggregate") or {}).get("by"), "trial"} if need_true else set()
        for role in sorted(r for r in used if r in self.groups):
            bad = np.flatnonzero(np.isin(self.groups[role], MISSING))
            if len(bad):
                raise AuditError(f"{path}: {len(bad)} rows have no {role} (first at row {bad[0] + 1})")
        twice = [k for k, c in Counter(zip(self.seed, self.id)).items() if c > 1]
        if twice:
            raise AuditError(f"{path}: (seed, id) pairs are not unique: {len(twice)} occur more than once (first: seed "
                             f"{twice[0][0]}, id {twice[0][1]})")
        if self.y_true is not None and need_true and len(set(self.seed)) > 1:
            first = {}
            for i, y in zip(self.id, self.y_true):
                if first.setdefault(i, y) != y:
                    raise AuditError(f"{path}: id {i} has a different y_true in another seed: seeds are runs on the same "
                                     "test items")
        self.n = len(rows)

    def seeds(self):
        return sorted(set(self.seed), key=_natural)

    def group(self, role):
        if role == "item":
            return self.id
        return self.groups.get(role)


def _natural(s):
    try:
        return (0, float(s), s)
    except ValueError:
        return (1, 0.0, s)


# ----------------------------------------------------------------------------- metrics
def _levenshtein(a, b) -> int:
    return U.edit_distance(a, b)


def _same_text(a, b) -> bool:
    """Two generated texts are the same once case and runs of whitespace are ignored."""
    return " ".join(str(a).lower().split()) == " ".join(str(b).lower().split())


def _text_decl(name):
    """The unit_stats declaration of a generation metric."""
    if name.startswith("bleu"):
        return {"agg": "corpus_bleu", "order": int(name[4:])}
    return {"agg": "mean"} if name == "rouge1_f" else {"agg": "ratio"}


def _text_unit(name, ref, hyp):
    """One item's unit_stats statistics under a generation metric."""
    if name.startswith("bleu"):
        return U.bleu_unit(hyp, ref, int(name[4:]))
    if name == "rouge1_f":
        return U.rouge1_unit(hyp, ref)
    if name == "wer":
        return U.wer_unit(hyp, ref)
    r = ref.strip()
    return [U.edit_distance(list(hyp.strip()), list(r)), len(r)]  # cer: characters, spaces included


class Metric:
    """A corpus-level metric over aligned arrays (y_true, y_pred), or over ranks for retrieval.

    accuracy, balanced_accuracy (mean recall over the classes present in y_true, as scikit-learn's
    balanced_accuracy_score); top_k (share of items whose true candidate ranks within top_k). Generated text is scored
    with synaptext/unit_stats.py, the definition the reading-EEG scorers and `synaptext compare` use: per-item statistics,
    summed over the scored set. bleu1-bleu4: corpus BLEU on whitespace tokens, uniform weights, no smoothing
    (torchmetrics BLEUScore); wer: total word edit distance / total reference words (jiwer); cer: the same on
    characters, spaces included; rouge1_f: mean ROUGE-1 F per item (torchmetrics rouge_score). Item statistics are
    memoised per (reference, prediction) pair, so permutation nulls stay fast.
    """

    def __init__(self, name, top_k=None):
        self.name = name
        self.lower_is_better = name in LOWER_IS_BETTER
        self.top_k = top_k
        self._cache = {}
        self._decl = _text_decl(name) if name in TASK_METRICS["generation"] else None

    def __call__(self, t, p) -> float:
        n = self.name
        if n == "accuracy":
            return float(np.mean(t == p))
        if n == "balanced_accuracy":
            return float(np.mean([np.mean(p[t == c] == c) for c in np.unique(t)]))
        if n == "top_k":
            return float(np.mean(p <= self.top_k))  # p holds ranks; t is unused
        rows = []
        for a, b in zip(t, p):
            v = self._cache.get((a, b))
            if v is None:
                v = self._cache[(a, b)] = _text_unit(n, a, b)
            rows.append(v)
        try:
            return float(U.value(self._decl, rows))
        except U.StatsError as e:
            raise AuditError(f"{n}: {e}") from None

    def better(self, a, b) -> float:
        """a - b, signed so that a positive value means a is better."""
        return (b - a) if self.lower_is_better else (a - b)


def _value(metric, t, p, seed, cells=None):
    """Metric per seed, then the mean over seeds. cells (Aggregation.cells): per seed, the index sets scored on their
    own, [[fold indices] per group]; the seed's score is then the mean over groups of the mean over their folds."""
    if cells is None:
        vals = [metric(t[m], p[m]) for m in _seed_masks(seed)]
    else:
        vals = [float(np.mean([np.mean([metric(t[i], p[i]) for i in folds]) for folds in groups])) for groups in cells]
    return float(np.mean(vals)), vals


class Aggregation:
    """How the items of a seed are turned into one score: [aggregate] per_fold (score each fold, then the mean over
    folds) and by (do that within each group of this role, then take the mean over groups). Neither: pooled."""

    def __init__(self, spec):
        a = spec.get("aggregate") or {}
        self.per_fold, self.by = bool(a.get("per_fold")), a.get("by")
        unknown = set(a) - {"per_fold", "by"}
        if unknown:
            raise AuditError(f"aggregate: unknown key(s) {sorted(unknown)}")

    @property
    def pooled(self):
        return not self.per_fold and not self.by

    def cells(self, seed, fold=None, by=None):
        """Index sets per seed for _value, or None when pooled. fold, by: arrays aligned with seed."""
        if self.pooled:
            return None
        if self.per_fold and fold is None:
            raise AuditError("aggregate.per_fold needs a fold column in the predictions")
        if self.by and by is None:
            raise AuditError(f"aggregate.by = {self.by!r}, but the predictions have no such column")
        out = []
        for s in sorted(set(seed), key=_natural):
            ms = seed == s
            groups = []
            for g in (sorted(set(by[ms]), key=_natural) if self.by else [None]):
                mg = ms & (by == g) if self.by else ms
                if self.per_fold:
                    groups.append([np.where(mg & (fold == f))[0] for f in sorted(set(fold[mg]), key=_natural)])
                else:
                    groups.append([np.where(mg)[0]])
            out.append(groups)
        return out

    def describe(self, metric_name):
        if self.pooled:
            return f"{metric_name} over all predictions of a seed (pooled)"
        d = f"{metric_name} per fold, mean over folds" if self.per_fold else f"{metric_name} over all predictions"
        if self.by:
            d += f", within each {self.by}; then the mean over {self.by} groups"
        return d + "; then the mean over seeds"

    def record(self, metric_name):
        return {"per_fold": self.per_fold, "by": self.by, "pooled": self.pooled, "description": self.describe(metric_name)}


def _seed_masks(seed):
    return [seed == s for s in sorted(set(seed), key=_natural)]


def _pvalue(null, obs, metric):
    null = np.asarray(null)
    # 1e-12: a draw that ties with the observed score counts as at least as good, whatever the rounding of its sum
    hits = (null <= obs + 1e-12) if metric.lower_is_better else (null >= obs - 1e-12)
    return float((1 + hits.sum()) / (1 + len(null)))


def _rng(seed, *salt):
    return np.random.default_rng([int(seed), *salt])


# ----------------------------------------------------------------------------- nulls and paired tests
def _codes(values):
    """Integer codes of the values in order of first appearance, and their number."""
    seen = {}
    return np.array([seen.setdefault(v, len(seen)) for v in values], dtype=int), len(seen)


UNIT_WORDS = {"item": "items", "text": "reference texts", "candidate": "true candidates"}
SHUFFLES = 5  # chance_corrected: how many shuffles of the outputs its chance level is the mean of


class Units:
    """What the nulls and the paired tests move as one. Windows of one trial, readers of one sentence and seeds of one
    test set are not independent: a decoder that is right on one of them by luck is often right on all. So the rows of a
    unit, in every seed, take their new label together (nulls) and swap their predictions together (swap_test).

    keys: each row's unit. labels: each row's y_true (None: only swaps). within: labels are exchanged between units of one
    group of it, e.g. a participant. Groups that share units (participants who read the same sentences) and seeds that
    share them take one exchange together. seed: each row's seed.
    parts: None when each unit has one label; else each row's part of its unit, one label each. A unit then takes all its
    labels from one other unit with as many, and they change places in it by one step around their order: a decoder that
    is right or wrong on whole units is right or wrong on whole units in every draw too.
    steady: every group in every seed keeps the number of rows of each label in every draw. Not so when units differ in
    rows, or when a group lacks some units of its block (see settled)."""

    def __init__(self, role, keys, labels=None, within=None, seed=None, parts=None):
        self.role, self.labels = role, labels
        self.code, self.n = _codes(keys)
        self.part, k = (self.code, self.n) if parts is None else _codes(zip(self.code, parts))
        rows = np.arange(len(self.code))
        self.row = np.empty(k, dtype=int)  # the first row of each part
        self.row[self.part[::-1]] = rows[::-1]
        who = list(within) if within is not None else [""] * len(rows)
        self.w, nw = _codes(zip(who, seed)) if seed is not None else _codes(who)  # one group in one seed
        parent = list(range(nw))

        def root(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a
        owner, reader = np.full(self.n, -1), {}
        self.joint = False  # units shared by several groups
        for u, g, v in zip(self.code, self.w, who):
            self.joint |= reader.setdefault(u, v) != v
            if owner[u] < 0:
                owner[u] = g
            elif root(owner[u]) != root(g):
                parent[root(g)] = root(owner[u])
        unit_of = self.code[self.row]  # each part's unit
        roots = np.array([root(owner[u]) for u in unit_of])
        name = {}
        for g, v in zip(self.w, who):
            name[root(g)] = min(name.get(root(g), v), v)
        self.blocks = []  # arrays (units, parts): the units of one array exchange labels
        for r in sorted(set(roots.tolist()), key=lambda r: name[r]):
            of = {}
            for q in np.flatnonzero(roots == r).tolist():
                of.setdefault(int(unit_of[q]), []).append(q)
            if parts is not None:
                of = {u: sorted(v, key=lambda q: labels[self.row[q]]) for u, v in of.items()}
            for n_parts in sorted({len(v) for v in of.values()}):
                block = np.array([v for v in of.values() if len(v) == n_parts])
                if block.size > 1:
                    self.blocks.append(block)
        # The rows by (group and seed, part). own: a group that writes a text its own way keeps its spelling
        at, first, count = np.unique(self.w * k + self.part, return_index=True, return_counts=True)
        self.own = (at, first) if labels is not None and self.joint and np.any(labels[self.row[self.part]] != labels) else None
        self.steady = True
        for b in self.blocks:
            i = np.flatnonzero(np.isin(at % k, b))
            g, rows_of = at[i] // k, np.zeros(nw, dtype=int)
            rows_of[g] = count[i]
            self.steady &= bool(np.all(np.bincount(g)[g] == b.size) and np.all(rows_of[g] == count[i]))

    def draw(self, rng):
        """For each row, the row whose label it takes in one random exchange."""
        to = np.arange(len(self.row))
        for b in self.blocks:
            n, k = b.shape
            if k == 1:
                to[b[:, 0]] = rng.permutation(b[:, 0])
            else:
                step = (np.arange(k) + rng.integers(k, size=(n, 1))) % k
                to[b] = np.take_along_axis(b[rng.permutation(n)], step, axis=1)
        q = to[self.part]
        new = self.row[q]
        if self.own is not None:
            at, first = self.own
            key = self.w * len(self.row) + q
            i = np.minimum(np.searchsorted(at, key), len(at) - 1)
            new = np.where(at[i] == key, first[i], new)
        return np.where(q == self.part, np.arange(len(q)), new)

    def settled(self, cells=None):
        """Whether every draw leaves each set of rows that is scored on its own as many rows of each label. cells: these
        sets (Aggregation.cells: folds, participants), None when each seed is one. Labels move between folds, so with a
        score per fold the answer is no."""
        if cells is None or not self.steady:
            return self.steady
        of = np.zeros(len(self.w), dtype=int)
        for j, i in enumerate(i for groups in cells for folds in groups for i in folds):
            of[i] = j
        return len(set(zip(self.w.tolist(), of.tolist()))) == self.w.max() + 1

    def shuffles(self, rng):
        """SHUFFLES random orders of the rows, each within one group and seed."""
        order = np.argsort(self.w, kind="stable")
        out = np.empty((SHUFFLES, len(order)), dtype=int)
        for s in out:
            s[order] = np.lexsort((rng.random(len(order)), self.w))
        return out

    def arrangements(self):
        """How many different assignments of labels the exchanges can give, at most (inf: too many to write)."""
        log = 0.0
        for b in self.blocks:
            sets = Counter(tuple(sorted(self.labels[self.row[v]])) for v in b)
            log += math.lgamma(len(b) + 1) - sum(math.lgamma(c + 1) for c in sets.values()) + len(b) * math.log(b.shape[1])
        return round(math.exp(log)) if log < 40 else math.inf

    def words(self, within=None):
        s = f"{self.n} {UNIT_WORDS.get(self.role, self.role + 's')}"
        if within:
            s += f", the same for every {within}" if self.joint else f" within {within}"
        return s


def _same_reference(s):
    """A reference text as a unit: readers' labels of one sentence differ in case, spacing and punctuation at most. The
    vowel and tone marks of a script such as Devanagari or Thai count: they tell words apart."""
    return loose2(s) or s


def units_of(spec, groups, labels, ids, within, need_labels=True, seed=None):
    """The Units of an audit, a list with the fewest units first (docs/audit.md, "What is permuted"). `perm_unit` names
    them; else, for generated text, the reference text; for retrieval, the true candidate, when the predictions give it
    (y_true), and the trial; for classification, the held-out unit, when each has one label, and the trial; else the item.
    Of two such units the one inside the other is left out (a trial of one candidate). When they cross (every trial has
    the same words), both stay, and each test takes the larger p."""
    task, held, role = spec["task"], spec["held_out_unit"], spec.get("perm_unit")
    key = labels if need_labels else None  # retrieval moves no labels
    if task == "generation":
        key = np.array([_same_reference(v) for v in labels], dtype=object)

    def one_label(keys):
        first = {}
        return key is None or all(first.setdefault(k, y) == y for k, y in zip(keys, key))

    def pairs(*cols):
        return list(zip(*[c for c in cols if c is not None]))

    def unit(r, *options):
        for keys in options:
            if one_label(keys):
                return Units(r, keys, labels if need_labels else None, within, seed)
        return None

    def trial():
        # trials are often numbered anew in each participant or session: the same number is then another trial
        keys = pairs(groups.get("participant"), groups.get("session"), within, groups["trial"])
        return unit("trial", keys) or Units("trial", keys, labels, within, seed, parts=key)
    if role and role != "item" and role not in groups:
        raise AuditError(f"perm_unit = {role!r}, but the predictions have no such column")
    if role == "trial":
        return [trial()]
    if role:
        g = ids if role == "item" else groups[role]
        u = unit(role, list(g), pairs(within, g))
        if u is None:
            raise AuditError(f"perm_unit = {role!r}: some {role}s hold several labels. The null moves whole units, so each "
                             "must have one y_true")
        return [u]
    if task == "generation":
        return [unit("text", list(key))]
    units = [trial()] if "trial" in groups else []
    if task == "retrieval" and labels is not None:
        units.append(unit("candidate", list(labels)))
    elif task == "classification" and held not in ("item", "trial") and held in groups:
        units.append(unit(held, list(groups[held]), pairs(within, groups[held])))
    units = sorted([u for u in units if u is not None], key=lambda u: u.n) or [unit("item", list(ids))]
    if len(units) == 2 and len(set(zip(units[0].code.tolist(), units[1].code.tolist()))) == units[1].n:
        units.pop()  # each of the more numerous units lies in one of the others
    return units


def chance_corrected(score, unit, rng, t, p, cells=None):
    """score(labels, outputs) for the draws of a null that change how common a label is in a set of rows that is scored
    (Units.settled): that alone changes the score of a decoder which only knows how common the labels are. So each draw's
    score is taken relative to its chance level, the mean score of its labels against the outputs shuffled within each
    group and seed, and y_true's own chance level is added back. The same shuffles serve y_true and every draw, so a
    constant output ties with every draw."""
    if unit.settled(cells):
        return score
    orders = unit.shuffles(rng)

    def chance(t, p):
        return np.mean([score(t, p[o]) for o in orders], axis=0)
    base = chance(t, p)
    return lambda new, out: score(new, out) - chance(new, out) + base


def each_unit_once(metric, unit, seed):
    """The metric with every unit given the same weight in its seed, whatever its rows; None for generated text and when
    units have as many rows anyway. When a few long trials carry one label, the score rests on these few, and most draws
    spread that weight over more trials: the null is then too narrow for a decoder that guesses once per trial."""
    of = np.unique(unit.w * unit.n + unit.code, return_inverse=True)[1].ravel()
    size = np.bincount(of)[of]  # the rows of each row's unit in its group and seed
    if metric.name not in TASK_METRICS["classification"] or len(set(zip(unit.w.tolist(), size.tolist()))) == unit.w.max() + 1:
        return None
    masks = _seed_masks(seed)

    def score(t, p):
        vals = []
        for m in masks:
            parts = [m] if metric.name == "accuracy" else [m & (t == c) for c in np.unique(t[m])]
            vals.append(np.mean([np.average(t[i] == p[i], weights=1 / size[i]) for i in parts]))
        return float(np.mean(vals))
    return score


def pairing_null(metric, t, p, seed, n_perm, rng, within=None, cells=None, unit=None, score=None):
    """Scores with y_true re-paired at random to y_pred: labels move between the units of `unit` (Units; default: every
    row is one, within its seed and its `within` group). score: another score(labels, outputs) than the metric's own."""
    if unit is None:
        keys = seed if within is None else np.array([f"{s}\x00{g}" for s, g in zip(seed, within)], dtype=object)
        unit = Units("item", range(len(t)), t, keys)
    if score is None:
        score = chance_corrected(lambda a, b: _value(metric, a, b, seed, cells)[0], unit, rng, t, p, cells)
    else:
        score = chance_corrected(score, unit, rng, t, p)
    return np.array([score(unit.labels[unit.draw(rng)], p) for _ in range(n_perm)])


def null_test(metric, t, p, seed, n_perm, rng, value, cells, units):
    """The score `value` against pairing_null, and, when units differ in rows, the same with each unit counted once: the
    unit with the largest p, as {null, p, unit, p_once}; p is the larger one of the two."""
    tests = []
    for u in units:
        null = pairing_null(metric, t, p, seed, n_perm, rng, cells=cells, unit=u)
        pv, once, p_once = _pvalue(null, value, metric), each_unit_once(metric, u, seed), None
        if once:
            p_once = _pvalue(pairing_null(metric, t, p, seed, n_perm, rng, unit=u, score=once), once(t, p), metric)
        tests.append({"null": null, "p": max(pv, p_once or 0), "unit": u, "p_once": p_once})
    return max(tests, key=lambda x: x["p"])


def swap_test(metric, t, p_real, p_ctrl, seed, n_perm, rng, cells=None, pair=None):
    """Paired test of real vs control predictions on the same items: each draw swaps every item's two predictions
    with probability 1/2 and recomputes the difference. Under 'the control is as good as the real input' the
    difference is symmetric about 0. Returns (difference, p), the difference signed so that > 0 = real better.
    pair (optional, aligned with p_real): rows with the same label swap together, one coin per label (synaptext compare:
    a unit's rows across seeds and cells; the audit: Units.code); None = one coin per row."""
    obs = metric.better(_value(metric, t, p_real, seed, cells)[0], _value(metric, t, p_ctrl, seed, cells)[0])
    unit = None if pair is None else np.unique(np.asarray(pair), return_inverse=True)[1].ravel()
    hits = 0
    for _ in range(n_perm):
        m = rng.random(len(p_real)) < 0.5 if unit is None else (rng.random(unit.max() + 1) < 0.5)[unit]
        a, b = np.where(m, p_ctrl, p_real), np.where(m, p_real, p_ctrl)
        hits += metric.better(_value(metric, t, a, seed, cells)[0], _value(metric, t, b, seed, cells)[0]) >= obs - 1e-12
    return obs, float((1 + hits) / (1 + n_perm))


def _summary(null):
    null = np.asarray(null, dtype=float)
    return {"mean": float(null.mean()), "sd": float(null.std(ddof=1)) if len(null) > 1 else None,
            "q05": float(np.quantile(null, 0.05)), "q95": float(np.quantile(null, 0.95))}


def _binom_sf(k, n, p):
    """P(X >= k) for X ~ Binomial(n, p)."""
    from scipy.stats import binom
    return float(binom.sf(k - 1, n, p))


def _whole_units_sf(k, sizes, c):
    """P(at least k hits) when every unit is a hit or a miss as a whole, with probability c."""
    dist = np.ones(1)
    for m in sizes:
        new = np.zeros(len(dist) + m)
        new[:len(dist)] += dist * (1 - c)
        new[m:] += dist * c
        dist = new
    return float(min(1.0, dist[k:].sum()))


def _unit_sf(hits, unit, c):
    """One-sided p of a hit rate above c when the rows of a unit are not independent: a t-test on the units' excess
    hits (their sum over its cluster-robust standard error, n_units - 1 degrees of freedom), and never below c ** n_units,
    the p of n_units units that are a hit or a miss as a whole and all hits. For c <= 1/2 about alpha of the
    decoders at chance get p < alpha, or fewer; for c > 1/2 more can (whole units missed are rare then), so
    retrieval_chance also looks at _whole_units_sf."""
    from scipy.stats import t as student
    hits = np.asarray(hits, dtype=float)
    code, n = _codes(unit)
    if n < 2:
        return 1.0
    e = np.bincount(code, weights=hits - c, minlength=n)
    se = math.sqrt(float((e ** 2).sum()) * n / (n - 1))
    return max(c ** n, 1.0 if se == 0 else float(student.sf(e.sum() / se, n - 1)))


# ----------------------------------------------------------------------------- split leakage
def split_from_folds(real: Table):
    """Split rows implied by k-fold CV over exactly the predicted items: train of fold f = the items of other folds.
    Seeds with the same folds give them once; a seed with folds of its own adds them as "<seed>/<fold>"."""
    if real.fold is None:
        raise AuditError("split_from_folds needs a fold column in the predictions")
    by_seed = {s: np.where(real.seed == s)[0] for s in real.seeds()}
    folds_of = {s: tuple(sorted(zip(real.id[idx], real.fold[idx]))) for s, idx in by_seed.items()}
    same = len(set(folds_of.values())) == 1
    rows = []
    for s, idx in list(by_seed.items())[:1 if same else None]:
        for f in sorted(set(real.fold[idx]), key=_natural):
            for i in idx:
                rows.append((f if same else f"{s}/{f}", "test" if real.fold[i] == f else "train", i))
    split = {"fold": np.array([r[0] for r in rows], dtype=object), "role": np.array([r[1] for r in rows], dtype=object),
             "id": real.id[[r[2] for r in rows]], "derived": True,
             "groups": {g: v[[r[2] for r in rows]] for g, v in real.groups.items()},
             "y_true": None if real.y_true is None else real.y_true[[r[2] for r in rows]]}
    return split


def read_split(path, spec):
    cols = spec["columns"]
    rows = read_table(path)
    role = _column(rows, cols["role"], path)
    bad = sorted(set(role) - {"train", "test"})
    if bad:
        raise AuditError(f"{path}: column {cols['role']!r} must be train or test, found {bad[:5]}")
    groups = {}
    for g, col in spec["groups"].items():
        v = _column(rows, col, path, required=False)
        if v is not None:
            groups[g] = v
    ids, held = _column(rows, cols["id"], path), spec["held_out_unit"]
    for name, v in (("id", ids), (held, groups.get(held))):
        bad = np.flatnonzero(np.isin(v, MISSING)) if v is not None else []
        if len(bad):  # an empty value would be compared as a unit of its own, which no test row shares
            raise AuditError(f"{path}: {len(bad)} rows have no {name} (first at row {bad[0] + 1})")
    return {"fold": _column(rows, cols["fold"], path), "role": role, "id": ids,
            "groups": groups, "y_true": _column(rows, cols["y_true"], path, required=False)}


def units_from_split(spec, real: Table, split=None):
    """The unit_roles that the predictions lack, taken by id from the split file into real.groups; with a trial, also
    the participant and session that tell it apart, when the split has them. A unit role that neither file gives for
    every predicted row is an AuditError: the nulls would move single rows, which are not independent."""
    need = unit_roles(spec)
    along = [r for r in ("participant", "session") if "trial" in need and r in spec["groups"] and r not in need]
    for role in need + along:
        if role in real.groups:
            continue
        col, of = spec["groups"][role], {}
        given = None if split is None else split["groups"].get(role)
        if given is not None:
            for i, v in zip(split["id"], given):
                of.setdefault(i, set()).add(v)
        got = [of.get(i, set()) for i in real.id]
        bad = sum(len(v) != 1 or not v.isdisjoint(MISSING) for v in got)
        if not bad:
            real.groups[role] = np.array([next(iter(v)) for v in got], dtype=object)
        elif role in need:
            why = ("there is no split file to take it from" if split is None else
                   "the split file does not have it in every row either" if given is None else
                   f"the split file does not give one value of it for {bad} of {real.n} predicted rows")
            raise AuditError(f"{real.path}: no column {col!r} for {role}, and {why}. The null moves whole {role}s, so "
                             f"every predicted row needs its {role}")


def split_leakage(split, held_out_unit, task, real: Table | None = None):
    """Per fold and per grouping column: test rows whose group value also occurs among that fold's train rows."""
    units = {"item": split["id"], **split["groups"]}
    if held_out_unit not in units:
        raise AuditError(f"the split has no column for the held-out unit {held_out_unit!r}")
    if task == "generation" and split["y_true"] is not None:
        units["text"] = np.array([" ".join(s.split()).lower() for s in split["y_true"]], dtype=object)
    folds = sorted(set(split["fold"]), key=_natural)
    empty = []  # folds with test rows and no training rows: nothing to compare them with
    per = {u: {"folds_with_overlap": 0, "test_rows_affected": 0, "shared_values": 0, "examples": []} for u in units}
    n_test = 0
    for f in folds:
        mf = split["fold"] == f
        tr, te = mf & (split["role"] == "train"), mf & (split["role"] == "test")
        n_test += int(te.sum())
        if te.any() and not tr.any():
            empty.append(f)
        for u, v in units.items():
            shared = set(v[tr]) & set(v[te])
            if shared:
                d = per[u]
                d["folds_with_overlap"] += 1
                d["test_rows_affected"] += int(np.isin(v[te], list(shared)).sum())
                d["shared_values"] += len(shared)
                # up to 3 distinct values over all folds: a value shared in several folds is listed once
                d["examples"] = list(dict.fromkeys(d["examples"] + sorted(shared, key=_natural)))[:3]
    out = {"n_folds": len(folds), "n_test_rows": n_test, "held_out_unit": held_out_unit, "per_unit": per,
           "folds_without_train_rows": len(empty)}
    if real is not None:  # predictions should be the test rows of the split
        ids, test = set(real.id), split["role"] == "test"
        test_ids, split_ids = set(split["id"][test]), set(split["id"])
        out["predicted_ids_not_in_any_test_fold"] = len(ids - test_ids)
        out["predicted_ids_not_in_split"] = len(ids - split_ids)
        trained = {i for i in ids - test_ids if i in split_ids}
        if real.fold is not None and not split.get("derived"):
            # Only for fold labels both files use: the predictions may number the folds within each participant
            train_rows = set(zip(split["fold"][~test], split["id"][~test]))
            trained |= {i for f, i in zip(real.fold, real.id) if (f, i) in train_rows}
        out["predicted_ids_trained_on"] = len(trained)
    return out


def leakage_check(leak, held):
    """The split_leakage check of a split_leakage() result. A leak that is found fails; a split that leaves a prediction
    or a fold unchecked is not a clean one, so the check is then skipped and the outcome incomplete."""
    lk = leak["per_unit"][held]
    others = {u: d["test_rows_affected"] for u, d in leak["per_unit"].items()
              if u not in (held, "text") and d["test_rows_affected"]}
    n = {k: leak.get(k, 0) for k in ("predicted_ids_trained_on", "predicted_ids_not_in_split", "folds_without_train_rows")}
    if lk["test_rows_affected"]:
        return _check("split_leakage", "fail",
                      f"{lk['test_rows_affected']} of {leak['n_test_rows']} test rows share their {held} with "
                      f"the training set of the same fold ({lk['folds_with_overlap']} of {leak['n_folds']} folds)",
                      examples=lk["examples"], other_units=others)
    if n["predicted_ids_trained_on"]:
        return _check("split_leakage", "fail", f"{n['predicted_ids_trained_on']} predicted items are training items of "
                                               "the split, not test items of the fold they are predicted in", other_units=others)
    if n["predicted_ids_not_in_split"]:
        return _check("split_leakage", "skipped", f"{n['predicted_ids_not_in_split']} predicted items are not in the split "
                                                  "file: list every item of every fold")
    if n["folds_without_train_rows"]:
        return _check("split_leakage", "skipped", f"{n['folds_without_train_rows']} of {leak['n_folds']} folds have no "
                                                  "training rows in the split: list every item of every fold, train rows included")
    return _check("split_leakage", "pass", f"no {held} is in both train and test of a fold ({leak['n_folds']} folds)",
                  other_units=others)


# ----------------------------------------------------------------------------- the audit
def too_few(ways, alpha):
    """Whether a permutation test over so many arrangements cannot give p < alpha: the best one is 1 / ways."""
    return ways * alpha <= 1


def few_ways(unit, within_role, ways, alpha):
    return (f"{unit.words(within_role)}: their labels can be arranged in only {ways} way{'s' if ways != 1 else ''}, so no "
            f"p-value below {alpha:g} is possible (perm_unit and perm_within choose what is permuted)")


def _check(cid, status, reason, required=True, **detail):
    c = {"id": cid, "status": status, "required": required, "reason": reason}
    if detail:
        c["detail"] = detail
    return c


def _pts(x):
    return None if x is None else round(100 * x, 2)


def _one_run(real: Table, ctrl: Table):
    """One control run stands for every seed of the real predictions."""
    return set(ctrl.seed) == {"0"} and set(real.seed) != {"0"}


def _align(real: Table, ctrl: Table):
    """Index of each real row's (seed, id) in the control table; the control must cover every real row."""
    pos = {(s, i): k for k, (s, i) in enumerate(zip(ctrl.seed, ctrl.id))}
    if _one_run(real, ctrl):
        real_seeds = set(real.seed)
        pos = {(s, i): pos[("0", i)] for s in real_seeds for i in real.id if ("0", i) in pos}
    idx = [pos.get(k) for k in zip(real.seed, real.id)]
    missing = sum(v is None for v in idx)
    if missing:
        raise AuditError(f"control {ctrl.name}: {missing} of {real.n} predicted items (seed, id) are missing in {ctrl.path}")
    return np.array(idx)


def audit_tables(spec, real: Table, controls: dict, split, extra_checks=(), extra=None):
    """The checks and summary of one audit, from loaded tables. Returns the record payload (without the envelope)."""
    task, held = spec["task"], spec["held_out_unit"]
    retrieval = task == "retrieval"
    metric = Metric(spec["metric"], top_k=(spec.get("retrieval") or {}).get("top_k"))
    alpha, n_perm, seed = float(spec["alpha"]), int(spec["n_perm"]), int(spec["seed"])
    distinct_warn = float(spec.get("distinct_warn", DISTINCT_WARN))
    same_max = float(spec.get("same_output_max", SAME_OUTPUT_MAX))
    t = real.y_true if not retrieval else np.zeros(real.n)
    p = real.y_pred if not retrieval else real.rank
    if not retrieval and real.y_true is None:
        raise AuditError(f"{real.path}: no y_true column")
    if task == "classification":
        check_labels(t, p, real.path)
    if metric.name == "rouge1_f":
        bare = sum(not U.rouge_tokens(r) for r in t)
        if bare > len(t) / 2:
            raise AuditError(f"rouge1_f reads only the letters a-z and digits (torchmetrics' tokenizer), and {bare} of "
                             f"{len(t)} reference texts have none: use cer, or wer or bleu on text split into words")
    within_role = spec.get("perm_within")
    within = real.group(within_role) if within_role else None
    if within_role and within is None:
        raise AuditError(f"perm_within = {within_role!r}, but the predictions have no such column")
    units = units_of(spec, real.groups, real.y_true, real.id, within, need_labels=not retrieval, seed=real.seed)
    unit = units[0]
    agg = Aggregation(spec)
    if retrieval and not agg.pooled:
        raise AuditError("aggregate applies to classification and generation; retrieval is scored pooled")
    agg_by = real.group(agg.by) if agg.by else None

    def cells_of(m=None):
        """The aggregation's index sets for all items, or for the items of mask m."""
        if agg.pooled:
            return None
        if m is None:
            return agg.cells(real.seed, real.fold, agg_by)
        return agg.cells(real.seed[m], None if real.fold is None else real.fold[m], None if agg_by is None else agg_by[m])

    cells = cells_of()
    checks = []
    value, per_seed = _value(metric, t, p, real.seed, cells)
    summary = {"real": {"value": value, "per_seed": dict(zip(real.seeds(), per_seed))}}
    if real.fold is not None:
        summary["real"]["per_fold"] = {}
        for f in sorted(set(real.fold), key=_natural):
            mf = real.fold == f
            summary["real"]["per_fold"][f] = _value(metric, t[mf], p[mf], real.seed[mf], cells_of(mf))[0]
    chance = {}

    # split leakage
    leak = None
    if split is None:
        checks.append(_check("split_leakage", "skipped", "no split given: pass files.split, or files.split_from_folds "
                                                         "when the folds cover every item"))
    else:
        leak = split_leakage(split, held, task, real)
        checks.append(leakage_check(leak, held))
        txt = leak["per_unit"].get("text")
        if task == "generation" and txt is None:
            checks.append(_check("sentence_overlap", "skipped", "the split has no y_true column, so target texts shared "
                                                                "between train and test were not looked for", required=False))
        if txt and txt["test_rows_affected"]:
            checks.append(_check("sentence_overlap", "warn",
                                 f"{txt['test_rows_affected']} test rows have a target text that also occurs in that "
                                 f"fold's training set: the split is not sentence-disjoint (evaluation rule 5, docs/protocol.md §3)",
                                 required=False, examples=txt["examples"]))

    # permutation null (pairing) or analytic chance for retrieval
    null = None
    if retrieval:
        r = spec["retrieval"]
        c = r["top_k"] / r["candidates"]
        chance = {"nominal": c, "candidate_set_size": r["candidates"], "top_k": r["top_k"]}
        masks = _seed_masks(real.seed)
        ps = [_binom_sf(int((real.rank[m] <= r["top_k"]).sum()), int(m.sum()), c) for m in masks]
        summary["binomial_p_per_seed"] = dict(zip(real.seeds(), ps))
        how = "one-sided binomial p"
        least = [(max(c ** int(m.sum()) for m in masks), unit)]  # p when every rank is a hit
        # rows of one unit are not independent draws
        several = [u for u in units if any(len(set(u.code[m])) < m.sum() for m in masks)]
        if several:
            ts = [max(_unit_sf(real.rank[m] <= r["top_k"], u.code[m], c) for u in several) for m in masks]
            summary["unit_p_per_seed"] = dict(zip(real.seeds(), ts))
            ps = [max(a, b) for a, b in zip(ps, ts)]
            how = f"one-sided p, the larger of the binomial and a t-test over {' and over '.join(u.words() for u in several)},"
            least += [(max(_unit_sf(np.ones(int(m.sum())), u.code[m], c) for m in masks), u) for u in several]
        pmax = max(ps)
        worst, few = max(least, key=lambda x: x[0])
        # chance above 1/2: the t-test is not enough when units are a hit or a miss as a whole, and that test is too
        # strict when they are not. When only the first gives p < alpha, the check cannot tell
        apart = [(_whole_units_sf(int((real.rank[m] <= r["top_k"]).sum()), np.bincount(u.code[m]), c), u)
                 for u in several for m in masks] if c > 0.5 else []
        whole_p, wide = max(apart, key=lambda x: x[0], default=(0.0, None))
        if pmax >= alpha and worst >= alpha:
            checks.append(_check("retrieval_chance", "skipped",
                                 f"{few.words()} cannot give p < {alpha:g}: with a hit in every row, p is {worst:.3g}"))
        elif pmax < alpha <= whole_p:
            checks.append(_check("retrieval_chance", "skipped",
                                 f"{how} = {pmax:.3g}, but chance is above 1/2 ({c:.4f}), where that p can be too small: if "
                                 f"each of the {wide.words()} is a hit or a miss as a whole, p is {whole_p:.3g}"))
        else:
            checks.append(_check("retrieval_chance", "pass" if pmax < alpha else "fail",
                                 f"top-{r['top_k']} accuracy {value:.4f} vs chance {c:.4f} (top_k / {r['candidates']} "
                                 f"candidates); {how} = {pmax:.3g}" + (" (largest over seeds)" if len(ps) > 1 else "")))
        checks.append(_check("permutation_null", "skipped", "ranks alone cannot be re-paired: retrieval is tested "
                                                            "against top_k / candidate-set size", required=False))
    else:
        test = null_test(metric, t, p, real.seed, n_perm, _rng(seed, 1), value, cells, units)
        null, pv, unit = test["null"], test["p"], test["unit"]
        few = min(units, key=lambda u: u.arrangements())
        ways = few.arrangements()
        summary["null"] = {"kind": "pairing", "unit": unit.role, "n_units": unit.n, "within": within_role,
                           "joint": unit.joint, "arrangements": None if math.isinf(ways) else ways, "n_perm": n_perm,
                           "chance_corrected": not unit.settled(cells), **_summary(null), "p": pv,
                           "p_each_unit_once": test["p_once"]}
        if task == "classification":
            classes = sorted(set(t))
            chance = {"nominal": 1 / len(classes), "n_classes": len(classes), "null_mean": float(np.mean(null))}
        else:
            chance = {"null_mean": float(np.mean(null))}
        note = ""
        if "nominal" in chance and abs(chance["null_mean"] - chance["nominal"]) * 100 > NULL_VS_CHANCE_POINTS:
            note = (f"; the null mean is {_pts(chance['null_mean'] - chance['nominal'])} points from nominal chance "
                    f"{chance['nominal']:.4f}, so compare with the null, not nominal chance (leakage audit H1.1)")
        if test["p_once"] is not None:
            note = f" (with each {unit.role} counted once: {test['p_once']:.3g}; the larger p counts)" + note
        if too_few(ways, alpha):
            checks.append(_check("permutation_null", "skipped", few_ways(few, within_role, ways, alpha)))
        else:
            checks.append(_check("permutation_null", "pass" if pv < alpha else "fail",
                                 f"{metric.name} {value:.4f} vs pairing null mean {np.mean(null):.4f} "
                                 f"(q{'05' if metric.lower_is_better else '95'} "
                                 f"{summary['null']['q05' if metric.lower_is_better else 'q95']:.4f}, {n_perm} permutations "
                                 f"of {unit.words(within_role)}); p = {pv:.3g}" + note))

    # per participant (or the spec's per_group role)
    per_group = None
    pg_role = spec.get("per_group")
    if pg_role and not retrieval:
        g = real.group(pg_role)
        if g is None:
            raise AuditError(f"per_group = {pg_role!r}, but the predictions have no such column")
        per_group, n_few = {}, 0
        for k, gv in enumerate(sorted(set(g), key=_natural)):
            m = g == gv
            v = _value(metric, t[m], p[m], real.seed[m], cells_of(m))[0]
            mine = [Units(u.role, u.code[m], t[m], seed=real.seed[m], parts=u.part[m]) for u in units]
            test = null_test(metric, t[m], p[m], real.seed[m], n_perm, _rng(seed, 2, k), v, cells_of(m), mine)
            per_group[gv] = {"value": v, "n": int(m.sum()), "n_units": test["unit"].n,
                             "null_mean": float(test["null"].mean()), "p": test["p"]}
            n_few += too_few(min(u.arrangements() for u in mine), alpha)
        n_sig = sum(d["p"] < alpha for d in per_group.values())
        checks.append(_check("per_group", "pass" if n_sig else "warn",
                             f"{n_sig} of {len(per_group)} {pg_role} groups have p < {alpha} on their own"
                             + (f"; {n_few} have too few labels to reach it" if n_few else ""), required=False,
                             n_sig=n_sig, n_groups=len(per_group), n_too_few=n_few))

    # controls
    summary["controls"] = {}
    for name, ctrl in controls.items():
        idx = _align(real, ctrl)
        pc = ctrl.rank[idx] if retrieval else ctrl.y_pred[idx]
        if task == "classification":
            check_labels(t, pc, ctrl.path, real=p)
            if ctrl.y_true is not None and np.any(ctrl.y_true[idx] != t):
                raise AuditError(f"control {name}: {int(np.sum(ctrl.y_true[idx] != t))} items have another y_true in "
                                 f"{ctrl.path} than in the predictions")
        cv, cseeds = _value(metric, t, pc, real.seed, cells)
        k = len(summary["controls"])
        swaps = [swap_test(metric, t, p, pc, real.seed, n_perm, _rng(seed, 3, k), cells, pair=u.code)
                 for u in units]
        diff, pv = max(swaps, key=lambda x: x[1])
        d = {"value": cv, "per_seed": dict(zip(real.seeds(), cseeds)), "real_minus_control": diff, "swap_p": pv,
             "file": ctrl.path, "one_run_for_every_seed": _one_run(real, ctrl)}
        gaps = [metric.better(a, b) for a, b in zip(per_seed, cseeds)]
        if len(gaps) > 1:
            d["gap_per_seed"] = gaps
            d["gap_seed_sd"] = float(np.std(gaps, ddof=1))
        if null is not None:
            q = summary["null"]["q05"] if metric.lower_is_better else summary["null"]["q95"]
            d["beyond_null"] = bool(metric.better(cv, q) > 0)
            if d["beyond_null"]:  # beyond the real predictions' null: is it beyond its own?
                own = null_test(metric, t, pc, real.seed, n_perm, _rng(seed, 4, k), cv, cells, units)
                d["own_null_mean"], d["own_null_p"] = float(own["null"].mean()), own["p"]
                d["beyond_null"] = d["own_null_p"] < alpha
        summary["controls"][name] = d
        why = CONTROL_INPUT.get(name, name)
        txt = (f"real {value:.4f} vs {why} {cv:.4f}: real {'beats' if pv < alpha else 'does not beat'} it "
               f"(paired swap test p = {pv:.3g})")
        if d["one_run_for_every_seed"]:
            txt += "; one control run stands for every seed"
        if d.get("beyond_null"):
            txt += f"; the control itself is beyond its own pairing null (p = {d['own_null_p']:.3g})"
            if name in NO_SIGNAL_CONTROLS:
                txt += ": the decoder scores without neural signal"
        if too_few(2.0 ** min(units[0].n, 60), alpha):
            checks.append(_check(f"control_{name}", "skipped",
                                 f"real {value:.4f} vs {why} {cv:.4f}: {units[0].words()} can be swapped in only "
                                 f"{2 ** units[0].n} ways, so no p-value below {alpha} is possible"))
        else:
            checks.append(_check(f"control_{name}", "pass" if pv < alpha else "fail", txt))
    if task == "classification":
        gone = int(np.isin(p, MISSING).sum())
        if gone:
            checks.append(_check("missing_predictions", "warn", f"{gone} of {real.n} rows have no prediction and count as "
                                                                "wrong", required=False))
    if task == "generation" and not any(c in controls for c in INPUT_CONTROLS):
        checks.append(_check("input_controls", "skipped", "a generation audit needs a noise or zero input control "
                                                          "(evaluation rule 5, docs/protocol.md §3)"))

    # generation-only checks
    if task == "generation":
        signal = [c for c in SIGNAL_CONTROLS if c in controls]
        if signal:
            per = {}
            for name in signal:
                pc = controls[name].y_pred[_align(real, controls[name])]
                k = int(sum(_same_text(a, b) for a, b in zip(p, pc)))
                per[name] = {"same": k, "n": int(real.n), "share": k / real.n}
            worst = max(d["share"] for d in per.values())
            checks.append(_check(
                "same_output", "fail" if worst > same_max else "pass",
                "; ".join(f"{d['same']} of {d['n']} items get the same text from {CONTROL_INPUT[c]} as from the real "
                          f"input" for c, d in per.items())
                + f" (case and spacing ignored; at most {same_max:.0%} allowed)", per_control=per, max_share=same_max))
        # ROUGE-1's tokenizer drops every letter outside a-z: with no reference left it has nothing to score
        rouge = any(U.rouge_tokens(r) for r in t)

        def text_scores(pp):
            return {m: _value(Metric(m), t, pp, real.seed, cells)[0] if rouge or m != "rouge1_f" else None
                    for m in TEXT_METRICS}
        tm = {"real": text_scores(p)}
        for name, ctrl in controls.items():
            pc = ctrl.y_pred[_align(real, ctrl)]
            tm[name] = text_scores(pc)
        summary["text_metrics"] = tm
        shares = {s: len(set(p[m])) / int(m.sum()) for s, m in zip(real.seeds(), _seed_masks(real.seed))}
        distinct = {s: len(set(p[m])) for s, m in zip(real.seeds(), _seed_masks(real.seed))}
        low = min(shares.values())
        checks.append(_check("distinct_outputs", "warn" if low < distinct_warn else "pass",
                             f"{min(distinct.values())} to {max(distinct.values())} distinct predictions for "
                             f"{int(_seed_masks(real.seed)[0].sum())} test items per seed"
                             + (" (a decoder that emits a few fixed sentences, as in E2.3)" if low < distinct_warn else ""),
                             required=False, distinct_per_seed=distinct))
        dec = spec.get("decoding") or "unknown"
        if dec in TEACHER_FORCING:
            checks.append(_check("decoding", "fail", "scored with teacher forcing; the reference text is an input"))
        elif dec == "autoregressive":
            checks.append(_check("decoding", "pass", "autoregressive decoding declared", required=False))
        else:
            checks.append(_check("decoding", "warn", "decoding not declared: set decoding = \"autoregressive\" or "
                                                     "\"teacher_forcing\"", required=False))
    checks.extend(extra_checks)

    req = [c for c in checks if c["required"]]
    verdict = ("flagged" if any(c["status"] == "fail" for c in req)
               else "incomplete" if any(c["status"] == "skipped" for c in req) else "pass")
    n = {"test_items": len(set(real.id)), "rows": real.n, "seeds": len(real.seeds()),
         "groups": {g: len(set(v)) for g, v in real.groups.items()}}
    if real.fold is not None:
        n["folds"] = len(set(real.fold))
    payload = {
        "kind": "audit", "audit_schema": SCHEMA, "mode": spec.get("mode", "files"), "task": task, "metric": metric.name,
        "higher_is_better": not metric.lower_is_better, "dataset": spec.get("dataset"),
        "alpha": alpha, "n_perm": n_perm, "seed": seed, "aggregate": agg.record(metric.name),
        # every threshold this verdict depends on, so the record describes itself
        "thresholds": {"alpha": alpha, "n_perm": n_perm, "seed": seed, "perm_within": within_role,
                       "perm_unit": "+".join(u.role for u in units), "n_perm_units": units[0].n,
                       "per_group": pg_role, "distinct_warn": distinct_warn if task == "generation" else None,
                       "same_output_max": same_max if task == "generation" else None,
                       "null_vs_chance_points": NULL_VS_CHANCE_POINTS,
                       "n_refit": (spec.get("model") or {}).get("n_refit") if spec.get("mode") == "model" else None,
                       "split_comparison_points": 2.0 if spec.get("mode") == "model" else None},
        "held_out_unit": held, "split_units": {"audited": held if split is not None else f"{held} (declared; no split given)"},
        "n": n, "chance": chance, "summary": summary, "per_group": per_group, "split_leakage": leak,
        "checks": checks, "verdict": verdict,
    }
    if task == "generation":
        payload["decoding"] = spec.get("decoding") or "unknown"
    payload.update(extra or {})
    return payload


def _inputs(spec):
    files = spec.get("files") or {}
    out = {}
    for k in ("predictions", "split"):
        if files.get(k):
            out[k] = {"path": files[k], "sha256": sha256(files[k])}
    if spec.get("controls"):
        out["controls"] = {k: {"path": v, "sha256": sha256(v)} for k, v in spec["controls"].items()}
    if files.get("split_from_folds"):
        out["split"] = "derived from the predictions' fold column (k-fold CV over exactly the predicted items)"
    return out


def audit_spec_files(spec, extra_checks=(), extra=None):
    """Load the files a spec names and audit them. Returns the record payload."""
    files = spec["files"]
    real = Table(files["predictions"], spec, "real")
    controls = {k: Table(v, spec, k, need_true=False) for k, v in (spec.get("controls") or {}).items()}
    split = read_split(files["split"], spec) if files.get("split") else None
    units_from_split(spec, real, split)
    if split is None and files.get("split_from_folds"):
        split = split_from_folds(real)
    payload = audit_tables(spec, real, controls, split, extra_checks, extra)
    payload["inputs"] = {**_inputs(spec), **payload.get("inputs", {})}
    return payload


def with_defaults(spec: dict) -> dict:
    """The spec with every default filled in (the same defaults `synaptext audit` applies)."""
    s = dict(spec)
    s["columns"] = {**DEFAULT_COLUMNS, **(spec.get("columns") or {})}
    s["groups"] = dict(spec.get("groups") or {})
    s.setdefault("mode", "model" if spec.get("model") else "files")
    s.setdefault("alpha", 0.05)
    s.setdefault("n_perm", 1000)
    s.setdefault("seed", 0)
    s.setdefault("distinct_warn", DISTINCT_WARN)
    s["aggregate"] = {"per_fold": False, "by": None, **(spec.get("aggregate") or {})}
    # Labels are re-paired within participant by default (keeps each participant's class balance); never within the
    # held-out unit itself, which for trial-level units would leave every label in place.
    s.setdefault("perm_within", "participant" if "participant" in s["groups"] else None)
    if s["perm_within"] == "none" and "none" not in s["groups"]:
        s["perm_within"] = None
    s.setdefault("per_group", "participant" if "participant" in s["groups"] else None)
    if s["task"] not in TASK_METRICS:
        raise AuditError(f"task must be one of {sorted(TASK_METRICS)}")
    if s["metric"] not in TASK_METRICS[s["task"]]:
        raise AuditError(f"metric {s['metric']!r} does not fit task {s['task']!r}: use one of {TASK_METRICS[s['task']]}")
    alpha, draws = float(s["alpha"]), {"n_perm": int(s["n_perm"])}
    if s["mode"] == "model" and int((s.get("model") or {}).get("n_refit", 100)):  # 0: no refit null
        draws["model.n_refit"] = int((s.get("model") or {}).get("n_refit", 100))
    for k, n in draws.items():
        if (n + 1) * alpha <= 1:  # the smallest p that n random draws can give is 1 / (n + 1)
            raise AuditError(f"{k} = {n}: the smallest p it can give is 1/{n + 1}, not below alpha = {alpha:g}")
    return s


def load_spec(path) -> dict:
    """A SPEC.toml read for Python callers (the `synaptext audit` CLI does the same and checks more): relative paths are
    made relative to the spec's folder."""
    try:
        import tomllib
    except ModuleNotFoundError:  # Python 3.10
        import tomli as tomllib
    path = Path(path).resolve()
    with open(path, "rb") as f:
        spec = tomllib.load(f)

    def rel(p):
        return str(p if Path(p).is_absolute() else (path.parent / p).resolve())
    files = spec.get("files") or {}
    for k in ("predictions", "split"):
        if files.get(k):
            files[k] = rel(files[k])
    spec["controls"] = {k: rel(v) for k, v in (spec.get("controls") or {}).items()}
    m = spec.get("model")
    if m:
        m["data"] = rel(m["data"])
        mod, _, func = m["entry"].rpartition(":")
        if mod.endswith(".py"):
            m["entry"] = f"{rel(mod)}:{func}"
    return spec


def metrics_only(payload):
    """The record of a `no_text` audit: every `examples` list (the group values or target texts a check found shared
    between train and test) is left out, the counts stay, and `text_free` is set. Group ids that key `per_group`
    stay: they are ids (participant, session), not text."""
    def strip(x):
        if isinstance(x, dict):
            return {k: strip(v) for k, v in x.items() if k != "examples"}
        if isinstance(x, list):
            return [strip(v) for v in x]
        return x
    out = strip(payload)
    out["text_free"] = True
    return out


def run_spec(spec: dict, out_root, run_id=None):
    """Run the audit a spec describes and write its record under out_root/audit/<label>/<run_id>.json.

    The record uses synaptext/records.py's envelope (family "audit", method = the spec's label). Returns (path, record).
    """
    from .records import new_run_id, write_record
    spec = with_defaults(spec)
    folder = Path(out_root) / "audit" / spec["label"]
    claimed = None if run_id else claim_run_id(folder, new_run_id("audit"))
    try:
        if spec["mode"] == "model":
            from .audit_models import audit_model_spec
            payload = audit_model_spec(spec, folder / (run_id or claimed))
        else:
            payload = audit_spec_files(spec)
        if spec.get("no_text"):
            payload = metrics_only(payload)
        if spec.get("synaptext_version"):
            payload["synaptext_version"] = spec["synaptext_version"]  # the CLI that ran it, named by `synaptext audit --export`
        path = write_record("audit", spec["label"], run_id or claimed, payload, root=Path(out_root))
    except BaseException:
        if claimed:  # no record: leave no empty file behind
            (folder / f"{claimed}.json").unlink(missing_ok=True)
        raise
    return path, json.loads(path.read_text(encoding="utf-8"))


def claim_run_id(folder, run_id):
    """run_id, or run_id-2, -3, ...: the first with no record in the folder. Its record file is created here, empty, so
    two audits started in the same second write two records."""
    folder.mkdir(parents=True, exist_ok=True)
    k = 1
    while True:
        name = run_id if k == 1 else f"{run_id}-{k}"
        try:
            os.close(os.open(folder / f"{name}.json", os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644))
            return name
        except FileExistsError:
            k += 1


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m synaptext.audit", description=__doc__.split("\n\n")[0])
    ap.add_argument("--out-root", required=True, help="records go to OUT_ROOT/audit/<label>/<run_id>.json")
    ap.add_argument("--spec-json", default="-", help="normalised spec as `synaptext audit` writes it (default: stdin)")
    ap.add_argument("--spec", help="a SPEC.toml instead (fewer checks than `synaptext audit`)")
    args = ap.parse_args(argv)
    out = sys.stdout
    try:
        if args.spec:
            spec = load_spec(args.spec)
        else:
            spec = json.load(sys.stdin if args.spec_json == "-" else open(args.spec_json, encoding="utf-8"))
        with contextlib.redirect_stdout(sys.stderr):  # anything else printed (user code included) goes to stderr
            path, rec = run_spec(spec, args.out_root)
        doc, code = {"ok": True, "record_path": str(path), "record": rec}, 0
    except AuditError as e:
        doc, code = {"ok": False, "error": str(e)}, 1
    except Exception as e:  # a bug or the user's code: keep the traceback on stderr
        traceback.print_exc()
        doc, code = {"ok": False, "error": f"{type(e).__name__}: {e}"}, 1
    out.write(json.dumps(doc, ensure_ascii=False, default=str) + "\n")
    out.flush()
    return code


if __name__ == "__main__":
    # The module synaptext.audit, not this copy of it named __main__: audit_models raises that module's AuditError.
    from synaptext.audit import main as _main
    sys.exit(_main())


# The notebook entry: audit(fit_predict, X, y, ...) and audit_files(predictions, ...) run `synaptext audit` on a
# spec they write, so the checks stay in one place. Imported last: audit_api reaches AuditError through this module.
from .audit_api import AuditResult, audit, audit_files  # noqa: E402,F401
