"""The contract test of each kind: what `synaptext plugins check` runs on a contribution (docs/plugins.md).

Each test returns a list of problems; an empty list means the contribution keeps its kind's contract. The tests run
the contribution's own code on synthetic inputs: they check its interface, not whether it is a good method.

  metric     the declaration is one of unit_stats' (stats are sums of per-unit vectors); every example's stats pass
             unit_stats.check_unit; scoring is deterministic; a perfect hypothesis (hyp = ref) scores at least as well
             as the examples; the value over all examples is the aggregate of the summed stats of any two halves, so
             the swap and block tests of `synaptext compare` are valid on it.
  splitter   on synthetic values, with fractions and with explicit test and val values: each value gets exactly one
             role of train, val and test, every role has a value, no other value appears, and the same seed gives
             the same roles.
  control    on a float32 array and a float64 array: the output has the input's shape and dtype, is finite, differs
             from the input, leaves the input as it was, and is the same for the same seed.
  template   the file parses; its id is its file name; tasks, held-out units, disjoint_on and decoding are known;
             the headline is a primary metric; every metric name is <metric>.<implementation>@<n>; the
             brain-specific controls are required ones; the comparison block is the bench's.
  card       method.toml parses, its id is its directory's name, and it names a family and a title. `synaptext zoo`
             checks a card in full.
"""
import copy
import math

from .. import unit_stats as U
from . import api
from .registry import METRIC_NAME, tomllib

SPLIT_VALUES = [f"v{i:02d}" for i in range(20)]
TEMPLATE_KEYS = {"id", "tasks", "held_out", "disjoint_on", "decoding", "attestation", "metrics", "controls",
                 "compare"}
DISJOINT_ON = ("text", "story", "none")
DECODINGS = ("autoregressive", "classify")


def check(c, reg=None):
    """The problems of one Contribution under its kind's contract."""
    try:
        return {"metric": metric, "splitter": splitter, "control": control, "template": template,
                "card": card}[c.kind](c.obj, reg)
    except Exception as e:  # noqa: BLE001 - the plugin's own code raised: that is the finding
        return [f"raised {type(e).__name__}: {e}"]


def metric(m: api.Metric, reg=None):
    p = []
    try:
        U.stats_len(m.decl)
    except U.StatsError as e:
        return [f"decl: {e}"]
    if not isinstance(m.higher_is_better, bool):
        p.append("higher_is_better is not a boolean")
    if len(m.examples) < 2:
        return p + ["give at least two examples, some with hyp unlike ref"]
    rows, best = [], []
    for ref, hyp in m.examples:
        a, b = m.unit(copy.deepcopy(ref), copy.deepcopy(hyp)), m.unit(copy.deepcopy(ref), copy.deepcopy(hyp))
        for stats in (a, m.unit(copy.deepcopy(ref), copy.deepcopy(ref))):
            try:
                U.check_unit(m.decl, stats)
            except U.StatsError as e:
                return p + [f"unit({ref!r:.40}, ...): {e}"]
        if a != b:
            p.append(f"unit({ref!r:.40}, ...) gave two different stats for the same pair")
        rows.append(a)
        best.append(m.unit(copy.deepcopy(ref), copy.deepcopy(ref)))
    v, v_best = U.value(m.decl, rows), U.value(m.decl, best)
    if not (math.isfinite(v) and math.isfinite(v_best)):
        p.append(f"the value over the examples is not finite ({v}, {v_best})")
    elif (v_best < v) if m.higher_is_better else (v_best > v):
        p.append(f"hyp = ref scores {v_best:.4g}, worse than the examples' {v:.4g}: is higher_is_better right?")
    half = len(rows) // 2
    sums = [x + y for x, y in zip(*(map(sum, zip(*part)) for part in (rows[:half], rows[half:])))]
    if not math.isclose(U.aggregate(m.decl, sums, len(rows)), v, rel_tol=1e-12, abs_tol=1e-12):
        p.append("the value over all units is not the aggregate of the halves' summed stats")
    return p


def splitter(s: api.Splitter, reg=None):
    p = []
    if not (isinstance(s.unit, str) and s.unit and s.unit.replace("_", "").isalnum() and s.unit.islower()):
        p.append(f"unit {s.unit!r} is not a lower-case column name")
    specs = ({"fractions": [60, 20, 20]}, {"test": SPLIT_VALUES[:3], "val": SPLIT_VALUES[3:6]})
    for spec in specs:
        roles = s.split(list(SPLIT_VALUES), copy.deepcopy(spec), 7)
        again = s.split(list(SPLIT_VALUES), copy.deepcopy(spec), 7)
        what = "fractions" if "fractions" in spec else "explicit values"
        if not isinstance(roles, dict):
            return p + [f"split(..., {what}) returned {type(roles).__name__}, not a dict of value -> role"]
        if set(roles) != set(SPLIT_VALUES):
            p.append(f"split(..., {what}) gave roles to {len(set(roles) - set(SPLIT_VALUES))} unknown values and "
                     f"none to {len(set(SPLIT_VALUES) - set(roles))} of the {len(SPLIT_VALUES)} values")
        bad = sorted({r for r in roles.values() if r not in api.ROLES}, key=str)
        if bad:
            p.append(f"split(..., {what}) gave roles {bad}, not train, val or test")
        empty = [r for r in api.ROLES if r not in roles.values()]
        if empty:
            p.append(f"split(..., {what}) left {', '.join(empty)} empty")
        if roles != again:
            p.append(f"split(..., {what}) gave different roles for the same seed")
    return p


def control(c: api.Control, reg=None):
    if c.native:  # a built-in control on its method's own inputs: its family's tests hold it to its definition
        return []
    import numpy as np
    p = []
    for dtype in (np.float32, np.float64):
        x = np.random.default_rng(0).standard_normal((6, 4, 32)).astype(dtype)
        keep = x.copy()
        meta = {"seed": 3, "index": list(range(len(x)))}
        y = c.apply(x, dict(meta), np.random.default_rng(3))
        y2 = c.apply(keep.copy(), dict(meta), np.random.default_rng(3))
        if not isinstance(y, np.ndarray):
            return p + [f"apply returned {type(y).__name__}, not a numpy array"]
        if y.shape != x.shape or y.dtype != x.dtype:
            p.append(f"apply changed {x.shape} {x.dtype} into {y.shape} {y.dtype}")
            continue
        if not np.array_equal(x, keep):
            p.append(f"apply changed its input ({dtype.__name__})")
        if not np.isfinite(y).all():
            p.append(f"apply gave values that are not finite ({dtype.__name__})")
        if np.array_equal(y, keep):
            p.append(f"apply returned its input unchanged ({dtype.__name__})")
        if not np.array_equal(y, y2):
            p.append(f"apply gave different outputs for the same seed ({dtype.__name__})")
    return p


def template(path, reg=None):
    from ..datacard import TASKS
    from ..datacard.protocols import SPLITTERS
    t = tomllib.loads(path.read_text(encoding="utf-8"))
    p = []
    missing = sorted(TEMPLATE_KEYS - set(t))
    if missing:
        return [f"missing keys: {', '.join(missing)}"]
    if t["id"] != path.stem:
        p.append(f"id {t['id']!r} is not the file name ({path.stem})")
    if not t["tasks"] or set(t["tasks"]) - set(TASKS):
        p.append(f"tasks {t['tasks']} are not among {', '.join(TASKS)}")
    units = set(SPLITTERS) | {s.obj.unit for s in (reg.of_kind("splitter") if reg else [])}
    if not t["held_out"] or set(t["held_out"]) - units:
        p.append(f"held_out {t['held_out']} names units no splitter holds out")
    if t["disjoint_on"] not in DISJOINT_ON:
        p.append(f"disjoint_on {t['disjoint_on']!r} is not one of {', '.join(DISJOINT_ON)}")
    if t["decoding"] not in DECODINGS:
        p.append(f"decoding {t['decoding']!r} is not one of {', '.join(DECODINGS)}")
    m = t["metrics"]
    names = list(m.get("primary", [])) + list(m.get("report", []))
    if m.get("headline") not in m.get("primary", []):
        p.append("the headline metric is not one of the primary ones")
    p += [f"metric {n!r} is not <metric>.<implementation>@<n>" for n in names
          if not METRIC_NAME.match(n.split(":", 1)[-1])]
    c, cmp = t["controls"], t["compare"]
    if not c.get("required"):
        p.append("controls.required is empty")
    if not cmp.get("brain_specific") or set(cmp["brain_specific"]) - set(c.get("required", [])):
        p.append("compare.brain_specific must be a non-empty subset of controls.required")
    rule = {"unit": ("sample", "text"), "test": ("swap",), "correction": ("holm",), "per_participant": ("bh",)}
    p += [f"compare.{k} is {cmp.get(k)!r}, not {' or '.join(map(repr, v))}" for k, v in rule.items() if cmp.get(k) not in v]
    if not (cmp.get("n", 0) >= 1000 and 0 < cmp.get("alpha", 0) < 1 and cmp.get("seeds_min", 0) >= 2):
        p.append("compare needs n >= 1000, 0 < alpha < 1 and seeds_min >= 2")
    return p


def card(path, reg=None):
    t = tomllib.loads((path / "method.toml").read_text(encoding="utf-8"))
    p = []
    if t.get("id") != path.name:
        p.append(f"id {t.get('id')!r} is not the directory's name ({path.name})")
    p += [f"no {k}" for k in ("family", "title") if not t.get(k)]
    return p
