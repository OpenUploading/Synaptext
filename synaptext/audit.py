"""`synaptext audit`: this bench's leakage and shortcut controls applied to a decoder that is not ours (docs/experiments.md T7.3).

File mode: the user gives prediction files, nothing of theirs runs here. One row per test item: id, y_true, y_pred
(retrieval: rank), optional fold and seed, and grouping columns (trial, session, participant, sentence, ...). A split file
(id, fold, role, grouping columns, train rows included) lets the leakage check see the train side; control files (same
schema as the predictions: noise, zero, shuffled_input, shuffled_train, lm_only, peripheral_only, any name) are compared with the real
predictions. Model mode (synaptext/audit_models.py) runs the user's fit_predict, writes the same files and audits them
here, so there is a single scoring path.

The checks implement the evaluation rules of docs/protocol.md §3:
  split_leakage      rule 3 (and rule 5's sentence/story-disjoint splits): no held-out group in train and test of a fold
  permutation_null   rule 2: observed score against re-pairing y_true with y_pred, within the held-out unit by default
  per_group          rule 2: score and pairing-null p per participant
  control_<name>     rules 4, 5, 7: the real predictions beat each control (paired swap test)
  distinct_outputs   generation: a decoder that emits a handful of sentences (E2.3) is warned about
  retrieval_chance   rule 6: top-k hits against top_k / candidate-set size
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
import sys
import traceback
from pathlib import Path

import numpy as np

from . import unit_stats as U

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


class AuditError(Exception):
    """Bad input: reported to the user as an error (exit 1), never as a verdict."""


# ----------------------------------------------------------------------------- reading files
def read_table(path) -> list[dict]:
    """Rows of a CSV, TSV (.tsv/.tab) or JSON Lines (.jsonl/.ndjson) file, as dicts."""
    p = Path(path)
    if p.suffix.lower() in (".jsonl", ".ndjson"):
        rows = []
        for i, line in enumerate(p.read_text().splitlines(), 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except ValueError as e:
                    raise AuditError(f"{p}:{i}: not JSON: {e}") from None
    else:
        with open(p, newline="") as f:
            rows = list(csv.DictReader(f, delimiter="\t" if p.suffix.lower() in (".tsv", ".tab") else ","))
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
            r = _column(rows, cols["rank"], path)
            try:
                self.rank = np.array([int(float(v)) for v in r])
            except ValueError:
                raise AuditError(f"{path}: column {cols['rank']!r} must hold integer ranks (1 = best)") from None
            if (self.rank < 1).any():
                raise AuditError(f"{path}: ranks start at 1")
            self.y_true = self.y_pred = None
        else:
            self.y_true = _column(rows, cols["y_true"], path, required=need_true)
            self.y_pred = _column(rows, cols["y_pred"], path)
            self.rank = None
        self.groups = {}
        for role, col in spec["groups"].items():
            g = _column(rows, col, path, required=False)
            if g is not None:
                self.groups[role] = g
        keys = list(zip(self.seed, self.id))
        if len(set(keys)) != len(keys):
            raise AuditError(f"{path}: (seed, id) pairs are not unique")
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
    hits = (null <= obs) if metric.lower_is_better else (null >= obs)
    return float((1 + hits.sum()) / (1 + len(null)))


def _rng(seed, *salt):
    return np.random.default_rng([int(seed), *salt])


# ----------------------------------------------------------------------------- nulls and paired tests
def _blocks(seed, within):
    """Index blocks inside which labels are permuted: per seed, and per value of the `within` group if given."""
    keys = seed if within is None else np.array([f"{s}\x00{g}" for s, g in zip(seed, within)], dtype=object)
    order = np.argsort(keys, kind="stable")
    _, starts = np.unique(keys[order], return_index=True)
    return [b for b in np.split(order, starts[1:]) if len(b) > 1]


def pairing_null(metric, t, p, seed, n_perm, rng, within=None, cells=None):
    """Scores with y_true re-paired at random to y_pred (within seed, and within the `within` groups)."""
    blocks = _blocks(seed, within)
    null = np.empty(n_perm)
    for i in range(n_perm):
        tp = t.copy()
        for b in blocks:
            tp[b] = t[rng.permutation(b)]
        null[i] = _value(metric, tp, p, seed, cells)[0]
    return null


def swap_test(metric, t, p_real, p_ctrl, seed, n_perm, rng, cells=None, pair=None):
    """Paired test of real vs control predictions on the same items: each draw swaps every item's two predictions
    with probability 1/2 and recomputes the difference. Under 'the control is as good as the real input' the
    difference is symmetric about 0. Returns (difference, p), the difference signed so that > 0 = real better.
    pair (optional, aligned with p_real): rows with the same label swap together, one coin per label (synaptext compare:
    a unit's rows across seeds and cells); None = one coin per row."""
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


# ----------------------------------------------------------------------------- split leakage
def split_from_folds(real: Table):
    """Split rows implied by k-fold CV over exactly the predicted items: train of fold f = the items of other folds."""
    if real.fold is None:
        raise AuditError("split_from_folds needs a fold column in the predictions")
    first = real.seed == real.seeds()[0]
    idx = np.where(first)[0]
    rows = []
    for f in sorted(set(real.fold[idx]), key=_natural):
        for i in idx:
            rows.append((f, "test" if real.fold[i] == f else "train", i))
    split = {"fold": np.array([r[0] for r in rows], dtype=object), "role": np.array([r[1] for r in rows], dtype=object),
             "id": real.id[[r[2] for r in rows]],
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
    return {"fold": _column(rows, cols["fold"], path), "role": role, "id": _column(rows, cols["id"], path),
            "groups": groups, "y_true": _column(rows, cols["y_true"], path, required=False)}


def split_leakage(split, held_out_unit, task, real: Table | None = None):
    """Per fold and per grouping column: test rows whose group value also occurs among that fold's train rows."""
    units = {"item": split["id"], **split["groups"]}
    if held_out_unit not in units:
        raise AuditError(f"the split has no column for the held-out unit {held_out_unit!r}")
    if task == "generation" and split["y_true"] is not None:
        units["text"] = np.array([" ".join(s.split()).lower() for s in split["y_true"]], dtype=object)
    folds = sorted(set(split["fold"]), key=_natural)
    per = {u: {"folds_with_overlap": 0, "test_rows_affected": 0, "shared_values": 0, "examples": []} for u in units}
    n_test = 0
    for f in folds:
        mf = split["fold"] == f
        tr, te = mf & (split["role"] == "train"), mf & (split["role"] == "test")
        n_test += int(te.sum())
        for u, v in units.items():
            shared = set(v[tr]) & set(v[te])
            if shared:
                d = per[u]
                d["folds_with_overlap"] += 1
                d["test_rows_affected"] += int(np.isin(v[te], list(shared)).sum())
                d["shared_values"] += len(shared)
                # up to 3 distinct values over all folds: a value shared in several folds is listed once
                d["examples"] = list(dict.fromkeys(d["examples"] + sorted(shared, key=_natural)))[:3]
    out = {"n_folds": len(folds), "n_test_rows": n_test, "held_out_unit": held_out_unit, "per_unit": per}
    if real is not None:  # predictions should be the test rows of the split
        test_ids = set(split["id"][split["role"] == "test"])
        out["predicted_ids_not_in_any_test_fold"] = int(sum(i not in test_ids for i in set(real.id)))
    return out


# ----------------------------------------------------------------------------- the audit
def _check(cid, status, reason, required=True, **detail):
    c = {"id": cid, "status": status, "required": required, "reason": reason}
    if detail:
        c["detail"] = detail
    return c


def _pts(x):
    return None if x is None else round(100 * x, 2)


def _align(real: Table, ctrl: Table):
    """Index of each real row's (seed, id) in the control table; the control must cover every real row."""
    pos = {(s, i): k for k, (s, i) in enumerate(zip(ctrl.seed, ctrl.id))}
    real_seeds, ctrl_seeds = set(real.seed), set(ctrl.seed)
    if ctrl_seeds == {"0"} and real_seeds != {"0"}:  # one control run for every seed of the real predictions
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
    within_role = spec.get("perm_within")
    within = real.group(within_role) if within_role else None
    if within_role and within is None:
        raise AuditError(f"perm_within = {within_role!r}, but the predictions have no such column")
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
        lk = leak["per_unit"][held]
        others = {u: d["test_rows_affected"] for u, d in leak["per_unit"].items() if u not in (held, "text") and d["test_rows_affected"]}
        if lk["test_rows_affected"]:
            checks.append(_check("split_leakage", "fail",
                                 f"{lk['test_rows_affected']} of {leak['n_test_rows']} test rows share their {held} with "
                                 f"the training set of the same fold ({lk['folds_with_overlap']} of {leak['n_folds']} folds)",
                                 examples=lk["examples"], other_units=others))
        else:
            checks.append(_check("split_leakage", "pass", f"no {held} is in both train and test of a fold "
                                                          f"({leak['n_folds']} folds)", other_units=others))
        txt = leak["per_unit"].get("text")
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
        ps = [_binom_sf(int((real.rank[m] <= r["top_k"]).sum()), int(m.sum()), c) for m in _seed_masks(real.seed)]
        pmax = max(ps)
        summary["binomial_p_per_seed"] = dict(zip(real.seeds(), ps))
        checks.append(_check("retrieval_chance", "pass" if pmax < alpha else "fail",
                             f"top-{r['top_k']} accuracy {value:.4f} vs chance {c:.4f} (top_k / {r['candidates']} "
                             f"candidates); one-sided binomial p = {pmax:.3g}" + (" (largest over seeds)" if len(ps) > 1 else "")))
        checks.append(_check("permutation_null", "skipped", "ranks alone cannot be re-paired: retrieval is tested "
                                                            "against top_k / candidate-set size", required=False))
    else:
        null = pairing_null(metric, t, p, real.seed, n_perm, _rng(seed, 1), within, cells)
        pv = _pvalue(null, value, metric)
        summary["null"] = {"kind": "pairing", "within": within_role, "n_perm": n_perm, **_summary(null), "p": pv}
        if task == "classification":
            classes = sorted(set(t))
            chance = {"nominal": 1 / len(classes), "n_classes": len(classes), "null_mean": float(np.mean(null))}
        else:
            chance = {"null_mean": float(np.mean(null))}
        note = ""
        if "nominal" in chance and abs(chance["null_mean"] - chance["nominal"]) * 100 > NULL_VS_CHANCE_POINTS:
            note = (f"; the null mean is {_pts(chance['null_mean'] - chance['nominal'])} points from nominal chance "
                    f"{chance['nominal']:.4f}, so compare with the null, not nominal chance (leakage audit H1.1)")
        checks.append(_check("permutation_null", "pass" if pv < alpha else "fail",
                             f"{metric.name} {value:.4f} vs pairing null mean {np.mean(null):.4f} "
                             f"(q{'05' if metric.lower_is_better else '95'} "
                             f"{summary['null']['q05' if metric.lower_is_better else 'q95']:.4f}, {n_perm} permutations"
                             + (f" within {within_role}" if within_role else "") + f"); p = {pv:.3g}" + note))

    # per participant (or the spec's per_group role)
    per_group = None
    pg_role = spec.get("per_group")
    if pg_role and not retrieval:
        g = real.group(pg_role)
        if g is None:
            raise AuditError(f"per_group = {pg_role!r}, but the predictions have no such column")
        per_group = {}
        for k, gv in enumerate(sorted(set(g), key=_natural)):
            m = g == gv
            v = _value(metric, t[m], p[m], real.seed[m], cells_of(m))[0]
            nl = pairing_null(metric, t[m], p[m], real.seed[m], n_perm, _rng(seed, 2, k), cells=cells_of(m))
            per_group[gv] = {"value": v, "n": int(m.sum()), "null_mean": float(nl.mean()), "p": _pvalue(nl, v, metric)}
        n_sig = sum(d["p"] < alpha for d in per_group.values())
        checks.append(_check("per_group", "pass" if n_sig else "warn",
                             f"{n_sig} of {len(per_group)} {pg_role} groups have p < {alpha} on their own", required=False,
                             n_sig=n_sig, n_groups=len(per_group)))

    # controls
    summary["controls"] = {}
    for name, ctrl in controls.items():
        idx = _align(real, ctrl)
        pc = ctrl.rank[idx] if retrieval else ctrl.y_pred[idx]
        cv, cseeds = _value(metric, t, pc, real.seed, cells)
        diff, pv = swap_test(metric, t, p, pc, real.seed, n_perm, _rng(seed, 3, len(summary["controls"])), cells)
        d = {"value": cv, "per_seed": dict(zip(real.seeds(), cseeds)), "real_minus_control": diff, "swap_p": pv,
             "file": ctrl.path}
        gaps = [metric.better(a, b) for a, b in zip(per_seed, cseeds)]
        if len(gaps) > 1:
            d["gap_per_seed"] = gaps
            d["gap_seed_sd"] = float(np.std(gaps, ddof=1))
        if null is not None:
            q = summary["null"]["q05"] if metric.lower_is_better else summary["null"]["q95"]
            d["beyond_null"] = bool(metric.better(cv, q) > 0)
        summary["controls"][name] = d
        why = CONTROL_INPUT.get(name, name)
        txt = (f"real {value:.4f} vs {why} {cv:.4f}: real {'beats' if pv < alpha else 'does not beat'} it "
               f"(paired swap test p = {pv:.3g})")
        if d.get("beyond_null"):
            txt += "; the control itself is beyond the null's 95% range: the decoder scores without neural signal"
        checks.append(_check(f"control_{name}", "pass" if pv < alpha else "fail", txt))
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
        tm = {"real": {m: _value(Metric(m), t, p, real.seed, cells)[0] for m in TEXT_METRICS}}
        for name, ctrl in controls.items():
            pc = ctrl.y_pred[_align(real, ctrl)]
            tm[name] = {m: _value(Metric(m), t, pc, real.seed, cells)[0] for m in TEXT_METRICS}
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
    n = {"test_items": int(_seed_masks(real.seed)[0].sum()), "rows": real.n, "seeds": len(real.seeds()),
         "groups": {g: len(set(v)) for g, v in real.groups.items()}}
    if real.fold is not None:
        n["folds"] = len(set(real.fold))
    payload = {
        "kind": "audit", "audit_schema": SCHEMA, "mode": spec.get("mode", "files"), "task": task, "metric": metric.name,
        "higher_is_better": not metric.lower_is_better, "dataset": spec.get("dataset"),
        "alpha": alpha, "n_perm": n_perm, "seed": seed, "aggregate": agg.record(metric.name),
        # every threshold this verdict depends on, so the record describes itself
        "thresholds": {"alpha": alpha, "n_perm": n_perm, "seed": seed, "perm_within": within_role,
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
    split = None
    if files.get("split"):
        split = read_split(files["split"], spec)
    elif files.get("split_from_folds"):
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
    s.setdefault("per_group", "participant" if "participant" in s["groups"] else None)
    if s["task"] not in TASK_METRICS:
        raise AuditError(f"task must be one of {sorted(TASK_METRICS)}")
    if s["metric"] not in TASK_METRICS[s["task"]]:
        raise AuditError(f"metric {s['metric']!r} does not fit task {s['task']!r}: use one of {TASK_METRICS[s['task']]}")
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
    run_id = run_id or new_run_id("audit")
    if spec["mode"] == "model":
        from .audit_models import audit_model_spec
        payload = audit_model_spec(spec, Path(out_root) / "audit" / spec["label"] / run_id)
    else:
        payload = audit_spec_files(spec)
    if spec.get("no_text"):
        payload = metrics_only(payload)
    if spec.get("synaptext_version"):
        payload["synaptext_version"] = spec["synaptext_version"]  # the CLI that ran it, named by `synaptext audit --export`
    path = write_record("audit", spec["label"], run_id, payload, root=Path(out_root))
    return path, json.loads(path.read_text())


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
            spec = json.load(sys.stdin if args.spec_json == "-" else open(args.spec_json))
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
    sys.exit(main())


# The notebook entry: audit(fit_predict, X, y, ...) and audit_files(predictions, ...) run `synaptext audit` on a
# spec they write, so the checks stay in one place. Imported last: audit_api reaches AuditError through this module.
from .audit_api import AuditResult, audit, audit_files  # noqa: E402,F401
