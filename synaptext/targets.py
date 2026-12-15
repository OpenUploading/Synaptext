"""Compare a run summary with its rows in pipeline/published/targets.csv (docs/protocol.md §4).

A target row is looked up as summary[condition] followed by the dot-separated parts of metric_key, e.g.
condition "inner", metric_key "trial_cv_C1.null_mean" -> summary["inner"]["trial_cv_C1"]["null_mean"]. A key
present as is at the condition level wins, so flat keys with dots in them (H2's "leaky_step0.25") also work.
Accuracy-like values are compared in percentage points; counts (a metric_key whose last part starts with "n_",
e.g. "n_sig", the number of participants with p < 0.05) are compared as integers.

meets_criterion uses the same criterion as `synaptext report` (`crates/bench-cli/src/report/verdict.rs`,
effective_criterion), so a run record and the report agree. The experiment is the one that writes
results/<family>/<method>/ (pipeline/experiments.toml; if several list the method, the first that declares its
criterion's parameter, as owning_experiment does). Its `criterion` (docs/protocol.md §4) is one of:
  - abs_gap (the default): |gap| <= the row's own tolerance_points in targets.csv if it has one, else the
    experiment's tolerance_points. A row's value only replaces the experiment's: with no experiment tolerance there is
    none, and meets_criterion is None (the report's "no tolerance");
  - relative: the measured value has the published value's sign, and |gap| <= relative_fraction x |published|, in
    points (E2.5: same sign, within half of 33.81);
  - range: low <= measured <= high, with [low, high] the target's entry in the experiment's `ranges`, in the unit of
    the published value. A target without an entry has no criterion.
Counts are always abs_gap with the experiment's tolerance_count (default 0, exact). The gap compared is the rounded
gap_points the record stores, and the measured value the rounded one, as the report reads them. A row checked with
relative or range also carries `criterion` (its kind) and the criterion's parameters; an abs_gap row is unchanged.
"""
import csv
from pathlib import Path

try:
    import tomllib  # Python >= 3.11
except ModuleNotFoundError:  # Python 3.10 envs (pyproject.toml lists tomli). At module level on purpose: an env
    import tomli as tomllib  # without either fails when a runner imports this module, not when it writes its record.

from .paths import REPO

TARGETS = REPO / "pipeline" / "published" / "targets.csv"
EXPERIMENTS = REPO / "pipeline" / "experiments.toml"
EPS = 1e-9  # absorbs floating-point noise in |gap| <= tolerance, as in synaptext report


def is_count(metric_key: str) -> bool:
    """A count target: the last dotted part of metric_key starts with "n_" (synaptext report's rule)."""
    return metric_key.split(".")[-1].startswith("n_")


def lookup(summary: dict, condition: str, metric_key: str):
    v = summary[condition]
    if metric_key in v:  # a flat key may itself contain dots, e.g. H2's "leaky_step0.25"
        return v[metric_key]
    for part in metric_key.split("."):
        v = v[part]
    return v


def _load_toml(path: Path) -> dict:
    with open(path, "rb") as f:
        return tomllib.load(f)


CRITERIA = ("abs_gap", "relative", "range")


def _has_criterion(e: dict) -> bool:
    """The experiment declares its criterion's parameter (Experiment::has_criterion in crates/bench-cli/src/config.rs)."""
    kind = e.get("criterion", "abs_gap")
    if kind == "relative":
        return e.get("relative_fraction") is not None
    if kind == "range":
        return bool(e.get("ranges"))
    return e.get("tolerance_points") is not None


def owning_experiment(family: str, method: str, path: Path | None = None) -> dict | None:
    """The experiment that writes results/<family>/<method>/: its family matches and its methods list the method; if
    several do, the first that declares its criterion's parameter (synaptext report's owning_experiment). None when no
    experiment lists the method."""
    matching = [e for e in _load_toml(path or EXPERIMENTS).get("experiment", [])
                if e.get("family") == family and method in e.get("methods", [])]
    if not matching:
        return None
    e = next((e for e in matching if _has_criterion(e)), matching[0])
    kind = e.get("criterion", "abs_gap")
    if kind not in CRITERIA:
        raise ValueError(f"experiment {e.get('id')}: criterion {kind!r} is not one of {', '.join(CRITERIA)}")
    return e


def experiment_tolerance(family: str, method: str, path: Path | None = None) -> tuple:
    """(tolerance_points, tolerance_count) of the experiment that writes results/<family>/<method>/ (owning_experiment);
    (None, None) when no experiment lists the method."""
    e = owning_experiment(family, method, path)
    if e is None:
        return None, None
    return e.get("tolerance_points"), int(e.get("tolerance_count", 0))


def effective_tolerance(cell: str, experiment_points):
    """The tolerance in points for one targets.csv row: its own tolerance_points cell if set, else the experiment's;
    a row's value never creates a tolerance the experiment lacks (`synaptext check` rejects such a row)."""
    if experiment_points is None:
        return None
    cell = (cell or "").strip()
    return float(cell) if cell else float(experiment_points)


def points_criterion(exp: dict | None, target_id: str, published: float, cell: str = "") -> dict | None:
    """The criterion of one points target (`verdict.rs` `effective_criterion`): {"kind", "tolerance_points"} plus
    "fraction" (relative) or "low" and "high" (range); None when the experiment gives none."""
    if exp is None:
        return None
    kind = exp.get("criterion", "abs_gap")
    if kind == "relative":
        f = exp.get("relative_fraction")
        return None if f is None else {"kind": kind, "fraction": float(f),
                                       "tolerance_points": float(f) * 100 * abs(published)}
    if kind == "range":
        r = (exp.get("ranges") or {}).get(target_id)
        return None if r is None else {"kind": kind, "low": float(r[0]), "high": float(r[1]), "tolerance_points": None}
    tol = effective_tolerance(cell, exp.get("tolerance_points"))
    return None if tol is None else {"kind": kind, "tolerance_points": tol}


def holds(c: dict, gap_points: float, measured: float, published: float) -> bool:
    """Whether criterion c holds for this comparison (`verdict.rs` `Criterion::holds`)."""
    if c["kind"] == "range":
        return c["low"] - EPS <= measured <= c["high"] + EPS
    ok = abs(gap_points) <= c["tolerance_points"] + EPS
    return ok and measured * published > 0 if c["kind"] == "relative" else ok


def compare(family: str, method: str, summary: dict, path: Path = TARGETS, experiments: Path | None = None) -> list[dict]:
    """Rows of targets.csv for (family, method) whose condition is in the summary, with measured value, gap, the
    criterion applied and whether it holds. experiments defaults to pipeline/experiments.toml."""
    exp = owning_experiment(family, method, experiments or EXPERIMENTS)
    exp_count = None if exp is None else int(exp.get("tolerance_count", 0))
    rows = []
    with open(path) as f:
        for t in csv.DictReader(f):
            if t["family"] != family or t["method"] != method or t["condition"] not in summary:
                continue
            key, published = t["metric_key"], float(t["value"])
            m = lookup(summary, t["condition"], key)
            row = {"target_id": t["target_id"], "condition": t["condition"], "metric": key, "split_unit": t["split_unit"],
                   "published": published}
            if is_count(key):
                gap = int(m) - int(published)
                met = None if exp_count is None else abs(gap) <= exp_count
                row.update(measured=int(m), gap=gap, tolerance_count=exp_count, meets_criterion=met)
            else:
                gap, measured = round(100 * (m - published), 2), round(m, 4)
                c = points_criterion(exp, t["target_id"], published, t.get("tolerance_points", ""))
                met = None if c is None else holds(c, gap, measured, published)
                row.update(measured=measured, gap_points=gap, tolerance_points=None if c is None else c["tolerance_points"],
                           meets_criterion=met)
                if c is not None and c["kind"] != "abs_gap":
                    row["criterion"] = c["kind"]
                    row.update({k: v for k, v in c.items() if k in ("fraction", "low", "high")})
            row["source"] = t["source"]
            rows.append(row)
    return rows
