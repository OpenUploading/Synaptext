"""Model mode of `synaptext audit`: run a user's fit_predict under the bench's controls, then audit the predictions.

Contract: fit_predict(X_train, y_train, X_test, *, seed) -> one prediction per test row (the seed keyword is passed only
if the function accepts it). It never sees test labels, so teacher forcing cannot happen through this interface.

What runs, all on the same folds:
  real             the data as given
  noise            trained on real data, tested on Gaussian noise with the training rows' per-feature mean and SD
  zero             trained on real data, tested on zeros of the same shape
  peripheral_only  trained and tested on the given peripheral (EOG/EMG) channels alone (axis 1), if any are named
  shuffled_input   trained on real data; each test item is given another test item's input from the same fold (a
                   derangement: no item keeps its own). Opt-in ([model] controls); a fold with one test item cannot
                   be shuffled, and the control is then skipped
  refit null       labels permuted between whole units (audit.units_of: a trial's windows keep one label) within the
                   perm_within groups, then the whole CV refitted and scored on the permuted labels: the null of the
                   leakage audit's H1.1 (synaptext/protocols.py evaluate)
  grouped          when the user gives their own folds: the real data again on folds grouped by the held-out unit, so
                   the record shows how much the user's split inflates the score (H2)

Folds: the user's own (`user_folds`, one fold label per item) if given, else folds grouped by the held-out unit:
StratifiedGroupKFoldFixed for classification, stratified trial folds (folds_trial_cv) when the unit is the item, and
groups dealt at random into folds for generation; one fold per group when there are fewer groups than folds.
With `fit_within` (a group role, e.g. participant), the folds are made within each group and every fit sees one group
only, as subject-specific decoders are trained; fold labels are then "<group>/<fold>".
Every score, the refit null's included, follows the spec's [aggregate] (synaptext/audit.py Aggregation).
The predictions, the split and each control are written as files in the file-mode schema and audited by
synaptext/audit.py, so model mode adds no second scoring path.

Built-in reference decoders, to audit a dataset that is not ours: `synaptext.audit_models:logreg` (standardised flattened
features, logistic regression) and `synaptext.audit_models:riemann_lr` (the inner-speech pipeline of synaptext/protocols.py:
OAS covariance, tangent space, logistic regression; X shaped (n, channels, time)). A covariance that is not positive
definite (all-zero input, as the zero control gives, or a flat channel) has its eigenvalues raised to a floor set from
the training covariances, so the tangent space and the prediction are defined; positive-definite covariances, which
real recordings give, are left exactly as they are, so on them riemann_lr predicts what protocols.evaluate predicts.
riemann_lr keeps its label-free
features per (training set, test set) in a memory cache, so the refit null refits only the classifier, as
protocols.evaluate does; the cache key is a hash of the arrays' bytes, so a hit is the same data.
"""
import csv
import hashlib
import importlib
import importlib.util
import inspect
import time
from pathlib import Path

import numpy as np

from .audit import (AuditError, Aggregation, Metric, _natural, _pvalue, _rng, _summary, _text, _value, audit_spec_files,
                    chance_corrected, each_unit_once, few_ways, sha256, too_few, units_of)

CONTROLS = ("noise", "zero", "peripheral_only")  # the default set; shuffled_input is opt-in
SPLIT_POINTS = 2.0  # the user's split scoring this many points above grouped folds is warned about


# ----------------------------------------------------------------------------- built-in reference decoders
def logreg(X_train, y_train, X_test, *, seed=0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000, random_state=seed))
    clf.fit(X_train.reshape(len(X_train), -1), y_train)
    return clf.predict(X_test.reshape(len(X_test), -1))


_FEATURES = {}                  # riemann_lr: (key of X_train, key of X_test) -> (F_train, F_test), oldest first
FEATURE_CACHE_BYTES = 4 << 30   # evict the oldest entries beyond this many bytes of features


def _key(a):
    a = np.ascontiguousarray(a)
    return a.shape, a.dtype.str, hashlib.blake2b(a, digest_size=20).hexdigest()


FLOOR = 1e-6  # eigenvalue floor, as a fraction of the mean eigenvalue of the training covariances' Riemannian mean


def floor_spd(C, floor):
    """Covariances (n, c, c) with every matrix that is not positive definite above `floor` replaced: a matrix with
    non-finite entries becomes floor x I, any other has its eigenvalues raised to `floor`. The others are returned
    untouched (the same values, bit for bit)."""
    C = np.asarray(C)  # its own dtype: the untouched matrices must reach the tangent space exactly as before
    finite = np.isfinite(C).all(axis=(1, 2))
    low = np.full(len(C), -np.inf)
    if finite.any():
        low[finite] = np.linalg.eigvalsh(C[finite])[:, 0]
    bad = ~(low > floor)
    if not bad.any():
        return C
    C = C.copy()
    eye = np.eye(C.shape[-1])
    for i in np.flatnonzero(bad):
        if not finite[i]:
            C[i] = floor * eye
            continue
        w, V = np.linalg.eigh(0.5 * (C[i] + C[i].T))
        C[i] = (V * np.maximum(w, floor)) @ V.T
    return C


def _riemann_transform(f, X, floor):
    return f.ts.transform(floor_spd(f.cov.transform(X), floor))


def riemann_lr(X_train, y_train, X_test, *, seed=0, cache=True):
    """OAS covariance -> tangent space at the training mean -> logistic regression (C = 1): the pipeline of
    protocols.evaluate, with covariances that are not positive definite floored (floor_spd) so that all-zero or flat
    input still gets a prediction. The features do not depend on the labels, so with cache=True they are computed once
    per (training set, test set) and reused: refitting on permuted labels then refits only the classifier."""
    from .protocols import RiemannFeatures, make_clf
    k = (_key(X_train), _key(X_test)) if cache else None
    feats = _FEATURES.get(k) if cache else None
    if feats is None:
        f = RiemannFeatures().fit(X_train)
        ref = np.asarray(f.ts.reference_)
        floor = FLOOR * float(np.trace(ref)) / len(ref)
        feats = (_riemann_transform(f, X_train, floor), _riemann_transform(f, X_test, floor))
        if cache:
            _FEATURES[k] = feats
            while len(_FEATURES) > 1 and sum(a.nbytes + b.nbytes for a, b in _FEATURES.values()) > FEATURE_CACHE_BYTES:
                _FEATURES.pop(next(iter(_FEATURES)))
    return make_clf().fit(feats[0], y_train).predict(feats[1])


# ----------------------------------------------------------------------------- loading
def load_entry(entry: str):
    """'path/to/file.py:func' or 'package.module:func'."""
    if ":" not in entry:
        raise AuditError(f"model.entry {entry!r}: expected 'file.py:function' or 'module:function'")
    mod, func = entry.rsplit(":", 1)
    if mod.endswith(".py"):
        p = Path(mod)
        if not p.is_file():
            raise AuditError(f"model.entry: no such file {p}")
        spec = importlib.util.spec_from_file_location(f"_audit_entry_{p.stem}", p)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    else:
        module = importlib.import_module(mod)
    fn = getattr(module, func, None)
    if not callable(fn):
        raise AuditError(f"model.entry: {mod} has no function {func!r}")
    return fn


def _caller(fn):
    try:
        takes_seed = "seed" in inspect.signature(fn).parameters or any(
            p.kind == p.VAR_KEYWORD for p in inspect.signature(fn).parameters.values())
    except (TypeError, ValueError):
        takes_seed = False
    return (lambda a, b, c, seed: fn(a, b, c, seed=seed)) if takes_seed else (lambda a, b, c, seed: fn(a, b, c))


# ----------------------------------------------------------------------------- folds
def grouped_folds(y, held, task, n_folds, seed):
    """Folds whose test sets never share a held-out group with their training sets. held=None: the unit is the item."""
    n = len(y)
    if held is None:
        if task == "classification":
            from .protocols import folds_trial_cv
            return list(folds_trial_cv(y, n_folds, seed)), f"stratified {n_folds}-fold over items"
        order = _rng(seed, 7).permutation(n)
        return [(np.setdiff1d(np.arange(n), te), np.sort(te)) for te in np.array_split(order, n_folds)], \
            f"{n_folds}-fold over items"
    ug = np.unique(held)
    if len(ug) < n_folds:
        return [(np.where(held != g)[0], np.where(held == g)[0]) for g in ug], f"leave one group out ({len(ug)} groups)"
    if task == "classification":
        from .protocols import StratifiedGroupKFoldFixed
        try:
            sgk = StratifiedGroupKFoldFixed(n_folds, shuffle=True, random_state=seed)
            return list(sgk.split(np.zeros(n), y, held)), f"StratifiedGroupKFold, {n_folds} folds (corrected shuffle)"
        except ValueError:
            pass  # e.g. a class with fewer members than folds: fall back to unstratified grouped folds
    perm = _rng(seed, 8).permutation(ug)
    out = []
    for chunk in np.array_split(perm, n_folds):
        te = np.where(np.isin(held, chunk))[0]
        out.append((np.where(~np.isin(held, chunk))[0], te))
    return out, f"groups dealt at random into {n_folds} folds"


def user_folds(f):
    return [(np.where(f != v)[0], np.where(f == v)[0]) for v in np.unique(f)]


def within_folds(within, make):
    """Folds made separately inside each group of `within`, with training sets from that group only. make(idx) gives
    (folds over positions 0..len(idx)-1, kind). Returns (folds, labels "<group>/<k>", kind)."""
    folds, labels, kind = [], [], None
    for g in sorted(set(within), key=_natural):
        idx = np.where(within == g)[0]
        fg, kind = make(idx)
        for k, (tr, te) in enumerate(fg):
            folds.append((idx[tr], idx[te]))
            labels.append(f"{g}/{k}")
    return folds, labels, kind


# ----------------------------------------------------------------------------- running
def run_cv(call, X, y, folds, seed, control=None, peripheral=None, labels=None):
    """Predictions for every item over the folds; control is None, 'noise', 'zero', 'peripheral_only' or
    'shuffled_input'."""
    pred = np.empty(len(y), dtype=object)
    fold_of = np.full(len(y), "", dtype=object)
    for k, (tr, te) in enumerate(folds):
        Xtr, Xte = X[tr], X[te]
        if control == "peripheral_only":
            Xtr, Xte = Xtr[:, peripheral], Xte[:, peripheral]
        elif control == "noise":
            mu, sd = Xtr.mean(0), Xtr.std(0)
            Xte = (_rng(seed, 11, k).standard_normal(Xte.shape) * sd + mu).astype(Xtr.dtype)
        elif control == "zero":
            Xte = np.zeros_like(Xte)
        elif control == "shuffled_input":
            Xte = Xte[derangement(len(te), _rng(seed, 13, k))]
        out = np.asarray(call(Xtr, y[tr], Xte, seed))
        if out.shape != (len(te),):
            raise AuditError(f"fit_predict returned an array of shape {out.shape} for {len(te)} test rows (fold {k}): it must "
                             "return one label per row, not probabilities or one-hot rows")
        if out.dtype.kind == "f" and y.dtype.kind in "iu" and np.isfinite(out).all() and (out == np.rint(out)).all():
            out = out.astype(np.int64)  # 1.0 is the label 1: labels are compared as text
        pred[te] = [_text(v) for v in out]
        fold_of[te] = labels[k] if labels else str(k)
    return pred, fold_of


def derangement(n, rng):
    """Indices that give each of n items another item's position: a random cycle through all n, so no item maps to
    itself."""
    if n < 2:
        raise AuditError(f"a fold with {n} test item has no other item's input to give it")
    order = rng.permutation(n)
    out = np.empty(n, dtype=int)
    out[order] = np.roll(order, -1)
    return out


def _write(path, header, cols):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(zip(*cols))
    return str(path)


def audit_model(fit_predict, X, y, groups, spec, raw_dir, folds_given=None, entry="<callable>", data_info=None):
    """Run fit_predict under every control and audit the predictions. spec: a with_defaults()'d spec; groups: role ->
    array (one value per item). Returns the record payload."""
    m = spec.get("model") or {}
    task, held_role = spec["task"], spec["held_out_unit"]
    seed, n_refit, n_folds = int(spec["seed"]), int(m.get("n_refit", 100)), int(m.get("n_folds", 5))
    controls = [c for c in m.get("controls", list(CONTROLS)) if c != "peripheral_only" or m.get("peripheral")]
    peripheral, fit_within = m.get("peripheral"), m.get("fit_within")
    X, y = np.asarray(X), np.asarray(y)
    ys = np.array([_text(v) for v in y], dtype=object)
    groups = {r: np.array([_text(v) for v in np.asarray(g)], dtype=object) for r, g in groups.items()}
    for r, g in groups.items():
        if len(g) != len(y):
            raise AuditError(f"group {r!r} has {len(g)} values for {len(y)} items")
    if held_role != "item" and held_role not in groups:
        raise AuditError(f"held_out_unit {held_role!r} is not among the group arrays {sorted(groups)}")
    if fit_within and fit_within not in groups:
        raise AuditError(f"model.fit_within {fit_within!r} is not among the group arrays {sorted(groups)}")
    held = None if held_role == "item" else groups[held_role]
    if peripheral and (X.ndim < 2 or max(peripheral) >= X.shape[1]):
        raise AuditError(f"model.peripheral {peripheral}: X has shape {X.shape}; channels are axis 1")
    call = _caller(fit_predict)
    raw = Path(raw_dir)
    t0, fits = time.time(), 0

    given = None if folds_given is None else np.array([_text(v) for v in folds_given], dtype=object)
    if fit_within:
        w = groups[fit_within]
        ours, ours_labels, ours_kind = within_folds(
            w, lambda idx: grouped_folds(y[idx], None if held is None else held[idx], task, n_folds, seed))
        ours_kind = f"{ours_kind}, within each {fit_within}"
        if given is not None:
            folds, labels, _ = within_folds(w, lambda idx: (user_folds(given[idx]), None))
            kind = f"the user's folds, within each {fit_within}"
        else:
            folds, labels, kind = ours, ours_labels, ours_kind
    else:
        ours, ours_kind = grouped_folds(y, held, task, n_folds, seed)
        ours_labels = None
        if given is not None:
            folds, kind = user_folds(given), "the user's folds"
            labels = [str(v) for v in np.unique(given)]
        else:
            folds, labels, kind = ours, None, ours_kind
    print(f"[audit] {len(y)} items, {len(folds)} folds ({kind}); real", flush=True)
    pred, fold_of = run_cv(call, X, y, folds, seed, labels=labels)
    fits += len(folds)
    ids = np.array([str(i) for i in range(len(y))], dtype=object)
    gcols = sorted(groups)
    base = [ids, ys, pred, fold_of] + [groups[g] for g in gcols]
    header = ["id", "y_true", "y_pred", "fold"] + gcols
    files = {"predictions": _write(raw / "predictions.csv", header, base)}
    srows = [[], [], [], [], *[[] for _ in gcols]]
    for k, (tr, te) in enumerate(folds):
        for role, idx in (("train", tr), ("test", te)):
            srows[0] += ids[idx].tolist(); srows[1] += [labels[k] if labels else str(k)] * len(idx)
            srows[2] += [role] * len(idx)
            srows[3] += ys[idx].tolist()
            for j, g in enumerate(gcols):
                srows[4 + j] += groups[g][idx].tolist()
    files["split"] = _write(raw / "split.csv", ["id", "fold", "role", "y_true"] + gcols, srows)

    ctrl_files, extra_checks = {}, []
    for c in controls:
        print(f"[audit] control {c}", flush=True)
        try:
            cp, _ = run_cv(call, X, y, folds, seed, control=c, peripheral=peripheral, labels=labels)
        except Exception as e:  # e.g. a covariance decoder cannot take all-zero input
            extra_checks.append({"id": f"control_{c}", "status": "skipped", "required": True,
                                 "reason": f"fit_predict raised on this control: {type(e).__name__}: {e}. If the decoder "
                                           f"cannot take such input, leave {c} out of [model] controls"})
            continue
        fits += len(folds)
        ctrl_files[c] = _write(raw / "controls" / f"{c}.csv", ["id", "y_pred"], [ids, cp])

    metric, agg = Metric(spec["metric"]), Aggregation(spec)
    one_seed = np.full(len(y), "0", dtype=object)
    if agg.by and agg.by not in groups:
        raise AuditError(f"aggregate.by {agg.by!r} is not among the group arrays {sorted(groups)}")

    def scorer(fold_labels):
        """Score of predictions on these folds, per the spec's aggregation, for all items and per `per_group` group."""
        by = groups[agg.by] if agg.by else None
        cells = agg.cells(one_seed, fold_labels, by)
        pg = spec.get("per_group")
        parts = {}
        if pg and pg in groups:
            for gv in sorted(set(groups[pg]), key=_natural):
                mk = groups[pg] == gv
                parts[gv] = (mk, agg.cells(one_seed[mk], fold_labels[mk], None if by is None else by[mk]))

        def score(t, pp):
            return _value(metric, t, pp, one_seed, cells)[0]

        def per_group(t, pp):
            return {gv: _value(metric, t[mk], pp[mk], one_seed[mk], c)[0] for gv, (mk, c) in parts.items()}
        return score, per_group, cells

    score, per_group_score, cells = scorer(fold_of)
    real_value = score(ys, pred)
    refit = None
    within = groups.get(spec.get("perm_within")) if spec.get("perm_within") else None
    units = units_of(spec, groups, ys, ids, within)
    unit = min(units, key=lambda u: u.arrangements())
    ways = unit.arrangements()
    if n_refit and too_few(ways, float(spec["alpha"])):
        extra_checks.append({"id": "refit_null", "status": "skipped", "required": True,
                             "reason": few_ways(unit, spec.get("perm_within"), ways, float(spec["alpha"]))})
    elif n_refit:
        rng, nulls = _rng(seed, 12), []
        for u in units:
            print(f"[audit] refit null, {n_refit} permutations of {u.words()} x {len(folds)} folds", flush=True)
            vals, gvals = [], []
            once = each_unit_once(metric, u, one_seed)
            # the overall score, the one with each unit counted once (else the same), then the score of each group
            both = chance_corrected(lambda a, b: np.array([score(a, b), (once or score)(a, b),
                                                           *per_group_score(a, b).values()]), u, rng, ys, pred, cells)
            vals_once = []
            for i in range(n_refit):
                yp = y[u.draw(rng)]
                pp, _ = run_cv(call, X, yp, folds, seed + 1 + i, labels=labels)
                ypt = np.array([_text(v) for v in yp], dtype=object)
                v, v_once, *g = both(ypt, pp).tolist()
                vals.append(v)
                vals_once.append(v_once)
                gvals.append(g)
            p_once = _pvalue(vals_once, once(ys, pred), metric) if once else None
            nulls.append((max(_pvalue(vals, real_value, metric), p_once or 0), vals, gvals, u, p_once))
        fits += len(units) * n_refit * len(folds)
        pv, vals, gvals, unit, p_once = max(nulls, key=lambda x: x[0])
        note = "" if p_once is None else f" (with each {unit.role} counted once: {p_once:.3g}; the larger p counts)"
        refit = {"kind": "refit", "unit": unit.role, "n_units": unit.n, "within": spec.get("perm_within"),
                 "n_perm": n_refit, "chance_corrected": not unit.settled(cells), **_summary(vals), "p": pv,
                 "p_each_unit_once": p_once, "values": vals}
        if gvals and gvals[0]:
            real_g = per_group_score(ys, pred)
            refit["per_group"] = {g: {"value": v, "mean": float(np.mean(null)), "p": _pvalue(null, v, metric)}
                                  for (g, v), null in zip(real_g.items(), zip(*gvals))}
        extra_checks.append({"id": "refit_null", "status": "pass" if pv < float(spec["alpha"]) else "fail",
                             "required": True,
                             "reason": f"{metric.name} {real_value:.4f} vs refit null mean {np.mean(vals):.4f} "
                                       f"({n_refit} refits on permuted labels); p = {pv:.3g}{note}"})

    comparison = None
    if given is not None:
        print("[audit] grouped folds, for comparison", flush=True)
        gp, gfold = run_cv(call, X, y, ours, seed, labels=ours_labels)
        fits += len(ours)
        gv = scorer(gfold)[0](ys, gp)
        comparison = {"user_split": real_value, "grouped_split": gv, "grouped_folds": ours_kind,
                      "inflation": metric.better(real_value, gv)}
        extra_checks.append({"id": "split_comparison", "status": "warn" if comparison["inflation"] * 100 > SPLIT_POINTS else "pass",
                             "required": False,
                             "reason": f"the user's split gives {real_value:.4f}, folds grouped by {held_role} give "
                                       f"{gv:.4f} ({100 * comparison['inflation']:+.2f} points)"})

    fspec = dict(spec)
    fspec["model"] = {**m, "n_refit": n_refit, "n_folds": n_folds, "controls": controls,
                      "fit_within": fit_within}  # the values used, echoed
    fspec["files"] = files
    fspec["controls"] = ctrl_files
    fspec["columns"] = {**spec["columns"], "id": "id", "y_true": "y_true", "y_pred": "y_pred", "fold": "fold",
                        "seed": "seed", "role": "role"}
    fspec["groups"] = {g: g for g in gcols}
    model_info = {"entry": entry, "folds": kind, "n_folds": len(folds), "fit_within": fit_within,
                  "controls_run": sorted(ctrl_files), "peripheral_channels": peripheral, "fits": fits,
                  "wall_secs": round(time.time() - t0, 1), "refit_null": refit, "split_comparison": comparison,
                  "data": data_info}
    payload = audit_spec_files(fspec, extra_checks=extra_checks, extra={"model": model_info, "raw_dir": str(raw)})
    payload["mode"] = "model"
    if refit:
        payload["chance"]["refit_null_mean"] = refit["mean"]
    return payload


def audit_model_spec(spec, raw_dir):
    """Model mode from a spec: model.data (.npz with X, y, one array per [groups] entry) and model.entry."""
    m = spec["model"]
    try:
        data = np.load(m["data"], allow_pickle=False)
    except (OSError, ValueError) as e:
        raise AuditError(f"model.data {m['data']}: {e}") from None
    xk, yk = m.get("x", "X"), m.get("y", "y")
    for k in (xk, yk, *spec["groups"].values(), *([m["user_folds"]] if m.get("user_folds") else [])):
        if k not in data.files:
            raise AuditError(f"model.data {m['data']} has no array {k!r} (it has {sorted(data.files)})")
    groups = {role: data[key] for role, key in spec["groups"].items()}
    info = {"path": m["data"], "sha256": sha256(m["data"]), "X_shape": list(data[xk].shape)}
    return audit_model(load_entry(m["entry"]), data[xk], data[yk], groups, spec, raw_dir,
                       folds_given=data[m["user_folds"]] if m.get("user_folds") else None, entry=m["entry"],
                       data_info=info)
