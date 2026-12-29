"""Discovery: the built-in contributions, the plugins of installed packages and the TOML registries, by full name.

Sources, in this order (an earlier one keeps a name; a later one that claims it is refused, never shadowing it):
  1. built in: the bench's metrics (synaptext.unit_stats), the six splitters of `synaptext protocol new`, the
     templates in pipeline/protocols/templates/ and the cards in pipeline/zoo/;
  2. entry points of the group `synaptext.plugins`;
  3. TOML registries for parts without a package: `synaptext-plugins.toml` in the project directory, then
     `<workspace>/plugins.d/*.toml`, each with a `name` and `[[card]]` / `[[template]]` paths relative to it.

Every contribution carries its provenance: where it came from, the distribution and version, and the sha256 of its
files (a Python contribution: the module file that defines it; a template: the file; a card: every file of its
directory). A dev record that used one keeps that provenance (synaptext.records.write_dev_record, `plugins=`).
"""
import hashlib
import importlib.metadata as md
import inspect
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import api

GROUPS = ("synaptext.plugins",)
SDK_GROUPS = ("synaptext_sdk.plugins",)  # controls for method envs (synaptext_sdk.controls)
REGISTRY_FILE = "synaptext-plugins.toml"
REGISTRY_DIR = "plugins.d"
PLUGIN_NAME = re.compile(r"^[a-z][a-z0-9_-]*$")
LOCAL_NAME = re.compile(r"^[a-z0-9][a-z0-9_.-]*@[1-9][0-9]*$")
METRIC_NAME = re.compile(r"^[a-z0-9_]+\.[a-z0-9_]+@[1-9][0-9]*$")
REPO = Path(__file__).resolve().parents[2]

try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11
    try:
        import tomli as tomllib
    except ModuleNotFoundError:  # a method env without tomli: TOML registries are reported, not read
        tomllib = None


@dataclass
class Contribution:
    kind: str
    name: str  # full: `<plugin>:<local>` for outside contributions, the local name for built-in ones
    plugin: str  # "" for built-in
    obj: Any  # api.Metric / api.Splitter / api.Control, or the Path of a template file or card directory
    source: str  # builtin | entry_point | toml
    dist: str
    version: str
    origin: str  # the entry point's value, or the registry file
    files: List[Path] = field(default_factory=list)

    def sha256(self):
        """The sha256 of its files: of the one file, or of `<relative path> <sha256>` lines for several."""
        files = sorted({Path(f) for f in self.files if Path(f).is_file()})
        if len(files) == 1 and not (isinstance(self.obj, Path) and self.obj.is_dir()):
            return _sha(files[0])
        base = self.obj if isinstance(self.obj, Path) and self.obj.is_dir() else Path("/")
        lines = "".join(f"{_rel(f, base)} {_sha(f)}\n" for f in files)
        return hashlib.sha256(lines.encode()).hexdigest()

    def provenance(self):
        return {"name": self.name, "kind": self.kind, "source": self.source, "dist": self.dist,
                "version": self.version, "sha256": self.sha256()}

    def summary(self):
        d = self.provenance()
        d.update(origin=self.origin, description=_description(self))
        if self.kind == "metric":
            d.update(decl=self.obj.decl, higher_is_better=self.obj.higher_is_better)
        if self.kind == "splitter":
            d.update(unit=self.obj.unit)
        if isinstance(self.obj, Path):
            d.update(path=str(self.obj))
        return d


@dataclass
class Registry:
    contributions: Dict[str, Contribution] = field(default_factory=dict)
    problems: List[str] = field(default_factory=list)  # refused plugins and names, each with its reason
    refused_of: Dict[str, List[str]] = field(default_factory=dict)  # plugin name -> its entries in `problems`

    def refuse(self, plugin, msg):
        self.problems.append(msg)
        self.refused_of.setdefault(plugin, []).append(msg)

    def get(self, name):
        if name not in self.contributions:
            raise KeyError(f"no plugin contribution {name!r} (synaptext plugins list)")
        return self.contributions[name]

    def of_kind(self, kind):
        return [c for c in self.contributions.values() if c.kind == kind]

    def add(self, c):
        if c.name in self.contributions:
            had = self.contributions[c.name]
            self.refuse(c.plugin, f"{c.kind} {c.name} of {c.origin} is refused: the name is taken by {had.origin}")
            return False
        self.contributions[c.name] = c
        return True


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _rel(f, base):
    try:
        return f.relative_to(base).as_posix()
    except ValueError:
        return f.as_posix()


def _description(c):
    if isinstance(c.obj, Path):
        return ""
    return getattr(c.obj, "description", "") or ""


def _source_file(fn):
    given = getattr(fn, "__synaptext_source__", None)  # a built-in wrapper names the module it calls
    if given:
        return [Path(given)]
    try:
        f = inspect.getsourcefile(inspect.unwrap(fn))
    except (TypeError, OSError):
        f = None
    return [Path(f)] if f else []


CODE = {"metric": "unit", "splitter": "split", "control": "apply"}


def _calls(module, fn):
    """`fn`, whose provenance is the file of `module` (a built-in wrapper around the bench's own code)."""
    fn.__synaptext_source__ = module.__file__
    return fn


def _card_files(d):
    return [p for p in sorted(Path(d).rglob("*")) if p.is_file() and "__pycache__" not in p.parts]


# ---------------------------------------------------------------------------------------------------- built in


def sdk_controls(repo=REPO):
    """The method-env control registry, `synaptext_sdk.controls` (packaging/sdk/python/, standard library only)."""
    try:
        from synaptext_sdk import controls
    except ImportError:
        import sys
        sys.path.append(str(Path(repo) / "packaging" / "sdk" / "python"))
        from synaptext_sdk import controls
    return controls


def _import(ref, repo=REPO):
    """`module:attr` of the checkout (a family module)."""
    import importlib
    import sys
    if str(repo) not in sys.path:
        sys.path.append(str(repo))
    module, _, attr = ref.partition(":")
    return getattr(importlib.import_module(module), attr)


def builtin_plugin(repo=REPO):
    """The bench's own contributions, as one Plugin."""
    from .. import unit_stats as U
    from ..datacard import protocols as P

    text = [("the cat sat on the mat", "the cat sat on a mat"), ("a b c d", "a b c d"), ("one two", "three")]
    metrics = {
        "bleu1.torchmetrics_word@1": api.Metric({"agg": "corpus_bleu", "order": 1},
                                                _calls(U, lambda ref, hyp: U.bleu_unit(hyp, ref, 1)), True, text,
                                                "BLEU-1 on whitespace words (torchmetrics BLEUScore)"),
        "bleu4.torchmetrics_word@1": api.Metric({"agg": "corpus_bleu", "order": 4},
                                                _calls(U, lambda ref, hyp: U.bleu_unit(hyp, ref, 4)), True, text,
                                                "BLEU-4 on whitespace words (torchmetrics BLEUScore)"),
        "rouge1_f.rouge@1": api.Metric({"agg": "mean"}, _calls(U, lambda ref, hyp: U.rouge1_unit(hyp, ref)), True, text,
                                       "ROUGE-1 F (torchmetrics rouge_score defaults)"),
        "wer.jiwer@1": api.Metric({"agg": "ratio"}, _calls(U, lambda ref, hyp: U.wer_unit(hyp, ref)), False, text,
                                  "word error rate (jiwer, torchmetrics WordErrorRate)"),
        "f1_speech.binary@1": api.Metric({"agg": "f1_binary"},
                                         _calls(U, lambda ref, hyp: U.f1_binary_unit(ref, hyp)), True,
                                         [([1, 0, 1, 1], [1, 1, 0, 1]), ([0, 0, 1], [0, 0, 1]), ([1, 1], [0, 0])],
                                         "speech-class F1 over a unit's windows (torchmetrics BinaryF1Score)"),
    }

    def splitter(unit):
        def split(values, spec, seed):
            f = spec.get("fractions")
            return P.assign(values, spec.get("test", ()), spec.get("val", ()), list(f) if f else None, seed)
        return api.Splitter(unit, _calls(P, split), f"by {unit} (synaptext protocol new --held-out {unit})")

    controls = {}
    for n, (ref, native, d) in sdk_controls(repo).BUILTIN.items():
        controls[n] = api.Control(_import(ref, repo), d, native)
    return api.Plugin(metrics=metrics, splitters={f"{u}@1": splitter(u) for u in P.SPLITTERS}, controls=controls,
                      templates=sorted((repo / "pipeline" / "protocols" / "templates").glob("*.toml")),
                      cards=sorted(d for d in (repo / "pipeline" / "zoo").glob("*") if (d / "method.toml").is_file()),
                      root=repo)


# ---------------------------------------------------------------------------------------------------- discovery


def _add_plugin(reg, plugin, prefix, source, dist, version, origin):
    """Adds every contribution of `plugin` under `prefix` ("" for the built-in plugin)."""
    if not isinstance(plugin, api.Plugin):
        reg.refuse(prefix, f"{origin}: does not give a synaptext.plugins.api.Plugin (got {type(plugin).__name__})")
        return
    full = (lambda n: f"{prefix}:{n}") if prefix else (lambda n: n)
    root = Path(plugin.root) if plugin.root else None
    groups = (("metric", plugin.metrics, api.Metric), ("splitter", plugin.splitters, api.Splitter),
              ("control", plugin.controls, api.Control))
    for kind, items, cls in groups:
        for n, obj in sorted(items.items()):
            pattern = METRIC_NAME if kind == "metric" else LOCAL_NAME
            if not pattern.match(n) or not isinstance(obj, cls):
                reg.refuse(prefix, f"{origin}: {kind} {n!r} is refused: its name is not "
                                    f"{'<metric>.<implementation>@<n>' if kind == 'metric' else '<name>@<n>'} "
                                    f"or it is not a {cls.__name__}")
                continue
            reg.add(Contribution(kind, full(n), prefix, obj, source, dist, version, origin,
                                 _source_file(getattr(obj, CODE[kind]))))
    for kind, paths in (("template", plugin.templates), ("card", plugin.cards)):
        for p in paths:
            p = Path(p) if Path(p).is_absolute() or root is None else root / p
            n = p.stem if kind == "template" else p.name
            exists = p.is_file() if kind == "template" else (p / "method.toml").is_file()
            if not exists or not (LOCAL_NAME.match(n) if kind == "template" else PLUGIN_NAME.match(n)):
                reg.refuse(prefix, f"{origin}: {kind} {p} is refused: "
                                    f"{'it is not there' if not exists else 'its name is not allowed'}")
                continue
            reg.add(Contribution(kind, full(n), prefix, p, source, dist, version, origin,
                                 [p] if kind == "template" else _card_files(p)))


def _entry_points(group):
    eps = md.entry_points()
    return list(eps.select(group=group)) if hasattr(eps, "select") else list(eps.get(group, []))


def _toml_paths(reg, name, path, kind, entries):
    """The paths of a registry's `[[<kind>]]` entries, relative to its file; an entry that gives none is refused."""
    if not isinstance(entries, list):
        reg.refuse(name, f"{path}: `{kind}` is not a list of tables (write [[{kind}]], then path = \"...\")")
        return []
    out = []
    for n, e in enumerate(entries, 1):
        if isinstance(e, dict) and isinstance(e.get("path"), str):
            out.append(Path(path).parent / e["path"])
        else:
            reg.refuse(name, f"{path}: {kind} {n} has no `path` string (write [[{kind}]], then path = \"...\")")
    return out


def _from_toml(reg, path):
    if tomllib is None:
        reg.refuse(Path(path).stem, f"{path}: not read (this Python has neither tomllib nor tomli)")
        return
    try:
        t = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as e:
        reg.refuse(Path(path).stem, f"{path}: {e}")
        return
    name = t.get("name", "")
    if not PLUGIN_NAME.match(str(name)):
        reg.refuse(Path(path).stem, f"{path}: `name` {name!r} is missing or not a lower-case plugin name")
        return
    unknown = sorted(set(t) - {"name", "version", "template", "card"})
    if unknown:
        reg.refuse(name, f"{path}: unknown keys {', '.join(unknown)} (a TOML registry holds `template` and "
                            "`card` entries; Python contributions need a package)")
    plugin = api.Plugin(templates=_toml_paths(reg, name, path, "template", t.get("template", [])),
                        cards=_toml_paths(reg, name, path, "card", t.get("card", [])))
    _add_plugin(reg, plugin, name, "toml", f"toml:{name}", str(t.get("version", "")), str(path))


def _from_sdk_groups(reg, seen_dist):
    """The controls plugins register for method envs (SDK_GROUPS): each is added as `<plugin>:<name>`, unless the
    plugin's `synaptext.plugins` entry point already gave the same function under that name. A plugin name its
    `synaptext.plugins` entry point holds for another distribution is refused."""
    found, problems = sdk_controls().plugin_controls()
    for plugin, p in problems:
        reg.refuse(plugin, p)
    for name, (e, fn) in found.items():
        plugin = name.split(":", 1)[0]
        if plugin in seen_dist and seen_dist[plugin] != e.dist:
            reg.refuse(plugin, f"{e.ref} ({e.dist}): plugin name {plugin} is taken by {seen_dist[plugin]}")
            continue
        had = reg.contributions.get(name)
        if had is not None and had.kind == "control" and inspect.unwrap(had.obj.apply) is inspect.unwrap(fn):
            continue  # the same control, given by both entry points
        reg.add(Contribution("control", name, plugin, api.Control(fn, e.description), "entry_point", e.dist,
                             e.version, f"{SDK_GROUPS[0]}: {e.ref} ({e.dist} {e.version})", _source_file(fn)))


def discover(repo=REPO, workspace=None, project=None, entry_points=True):
    """The registry: built-in, then entry points, then TOML registries; refusals in `problems`."""
    reg = Registry()
    _add_plugin(reg, builtin_plugin(Path(repo)), "", "builtin", "synaptext", "", "built in")
    seen, seen_dist = {}, {}
    if entry_points:
        for group in GROUPS:
            for ep in _entry_points(group):
                dist = getattr(ep, "dist", None)
                dname = dist.metadata["Name"] if dist is not None else "?"
                version = dist.version if dist is not None else ""
                origin = f"{group}:{ep.name} = {ep.value} ({dname} {version})"
                if not PLUGIN_NAME.match(ep.name):
                    reg.refuse(ep.name, f"{origin}: the entry point's name is not a lower-case plugin name")
                    continue
                if ep.name in seen:
                    if seen[ep.name] != ep.value:
                        reg.refuse(ep.name, f"{origin}: plugin name {ep.name} is taken by {seen[ep.name]}")
                    continue  # the same plugin listed under both groups
                seen[ep.name] = ep.value
                seen_dist[ep.name] = dname
                try:
                    obj = ep.load()
                    plugin = obj() if callable(obj) and not isinstance(obj, api.Plugin) else obj
                except Exception as e:  # noqa: BLE001 - a broken plugin is reported, never fatal
                    reg.refuse(ep.name, f"{origin}: loading it raised {type(e).__name__}: {e}")
                    continue
                _add_plugin(reg, plugin, ep.name, "entry_point", dname, version, origin)
        _from_sdk_groups(reg, seen_dist)
    files = []
    if project is not None and (Path(project) / REGISTRY_FILE).is_file():
        files.append(Path(project) / REGISTRY_FILE)
    if workspace is not None:
        files += sorted((Path(workspace) / REGISTRY_DIR).glob("*.toml"))
    for f in files:
        _from_toml(reg, f)
    return reg


def provenance(names, reg: Optional[Registry] = None, **kw):
    """The provenance of each named contribution, for a record. Raises KeyError for an unknown name."""
    reg = reg or discover(**kw)
    return [reg.get(n).provenance() for n in names]
