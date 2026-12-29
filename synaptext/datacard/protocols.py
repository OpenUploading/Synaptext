"""Local protocols (docs/protocols-local.md; design docs/design/extensibility.md §3, X2): a dataset's items split into
train, val and test by a held-out unit, kept apart on the template's key, checked for leaks by the audit's own
split_leakage, and locked with the template's metrics, controls and comparison rule.

A local protocol lives on the user's machine: <workspace>/protocols/local/<name>@<v>.toml and its split manifest
splits/<name>@<v>.json (schema synaptext.split_manifest/2: the item index's rows with a role, no text). It is never written
into the repository; sharing one is a later, reviewed step.
"""
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from . import LABELS
from . import keys as K
from . import store as S

SPLITTERS = ("participant", "session", "run", "story", "sentence", "trial")
DEFAULT_TEMPLATE = {"sentences": "sentences-generation@2", "words": "words-retrieval@2",
                    "speech": "speech-detection@1", "phonemes": "phonemes-classification@1", "classes": "classes@1"}
ROLES = ("train", "val", "test")
RANK = {"test": 0, "val": 1, "train": 2}  # a key shared between roles stays in the first of these, leaves the others
MANIFEST_SCHEMA = "synaptext.split_manifest/2"


class ProtocolError(Exception):
    pass


def protocols_dir(workspace):
    return Path(workspace) / "protocols" / "local"


def templates_dir(repo):
    return Path(repo) / "pipeline" / "protocols" / "templates"


def registry(repo, workspace=None, project=None):
    """The plugin registry (synaptext/plugins): built in, installed packages, the project directory's (default: the
    current one) and the workspace's TOML registries."""
    from ..plugins import registry as R
    return R.discover(Path(repo), workspace=Path(workspace) if workspace else None,
                      project=Path(project) if project else Path.cwd())


def plugin_part(reg, name, kind):
    """A plugin's contribution `<plugin>:<name>` of `kind`, or a ProtocolError naming what there is."""
    c = reg.contributions.get(name)
    if c is None or c.kind != kind:
        have = sorted(x.name for x in reg.of_kind(kind) if x.plugin)
        raise ProtocolError(f"no plugin {kind} {name} (synaptext plugins list --kind {kind}); the plugin {kind}s "
                            f"are: {', '.join(have) or 'none'}")
    return c


def load_template(repo, name, reg=None):
    """(template, its file's sha256). `<plugin>:<name>` is a plugin's template (docs/plugins.md)."""
    if ":" in name:
        c = plugin_part(reg if reg is not None else registry(repo), name, "template")
        t = S.tomllib.loads(c.obj.read_text(encoding="utf-8"))
        if t.get("id") != name.split(":", 1)[1]:
            raise ProtocolError(f"{c.obj}: id {t.get('id')!r} is not its file name")
        return t, S.sha256_file(c.obj)
    p = templates_dir(repo) / f"{name}.toml"
    if not p.is_file():
        have = sorted(q.stem for q in templates_dir(repo).glob("*.toml"))
        raise ProtocolError(f"no template {name}; the templates are: {', '.join(have) or 'none'}")
    t = S.tomllib.loads(p.read_text(encoding="utf-8"))
    if t.get("id") != name:
        raise ProtocolError(f"{p}: id {t.get('id')!r} is not its file name")
    return t, S.sha256_file(p)


def unit_values(items, held, task, has):
    """Each item's value of the held-out unit. Sessions are named by their code across participants (`ses-5` holds out
    every participant's ses-5); runs by `<session>/<run>`; a sentence by the `sentence` column, else, for a sentences
    dataset, by its text key; a trial by the `trial` column, else by the item itself."""
    if held == "participant":
        return [it["participant"] for it in items]
    if held == "session":
        return [it["session"] for it in items]
    if held == "run":
        return [f"{it['session']}/{it['run']}" for it in items]
    if held == "story":
        if "story" not in has:
            raise ProtocolError("--held-out story needs a story grouping column in the dataset's index")
        return [it["story"] for it in items]
    if held == "sentence":
        if "sentence" in has:
            return [it["sentence"] for it in items]
        if task == "sentences":
            return [it["text_key_sha256"] for it in items]
        raise ProtocolError("--held-out sentence needs a sentence grouping column (or a sentences dataset)")
    if held == "trial":
        return [it["trial"] for it in items] if "trial" in has else [it["id"] for it in items]
    if held in has:  # a plugin splitter's unit: a grouping column of the index
        return [it[held] for it in items]
    raise ProtocolError(f"--held-out {held!r} is not one of {', '.join(SPLITTERS)}")


def assign(values, test=(), val=(), fractions=None, seed=0):
    """value -> role. Explicit --test/--val values, the rest train; or fractions (train, val, test, in percent) of the
    items, reached by whole values in a seeded random order."""
    distinct = sorted(set(values))
    if fractions is None:
        unknown = [v for v in list(test) + list(val) if v not in set(distinct)]
        if unknown:
            raise ProtocolError(f"{len(unknown)} --test/--val values are not values of the held-out unit "
                                f"(the dataset has {len(distinct)}: {', '.join(distinct[:8])}{' ...' if len(distinct) > 8 else ''})")
        both = set(test) & set(val)
        if both:
            raise ProtocolError(f"{len(both)} values are given to both --test and --val")
        if not test:
            raise ProtocolError("give --test (and --val) values of the held-out unit, or --fractions")
        return {v: "test" if v in set(test) else "val" if v in set(val) else "train" for v in distinct}
    if len(fractions) != 3 or any(f < 0 for f in fractions) or abs(sum(fractions) - 100) > 1e-9:
        raise ProtocolError("--fractions is three percentages, train,val,test, that sum to 100")
    count = Counter(values)
    order = distinct[:]
    random.Random(seed).shuffle(order)
    total = len(values)
    out, filled = {}, {"test": 0, "val": 0}
    want = {"test": fractions[2] / 100 * total, "val": fractions[1] / 100 * total}
    for v in order:
        role = next((r for r in ("test", "val") if filled[r] < want[r]), "train")
        out[v] = role
        if role != "train":
            filled[role] += count[v]
    return out


def disjoint_key(template, has):
    """The key that must not cross roles, as the template sets it, and a note when the dataset cannot give it."""
    k = template["disjoint_on"]
    if k == "story" and "story" not in has:
        return None, "the template keeps stories apart, but the dataset has no story column: nothing dropped for it"
    if k == "none":
        return None, ""
    return k, ""


def key_values(items, key):
    return [it["text_key_sha256"] if key == "text" else it[key] for it in items]


def current_keys(ddir, card, items):
    """The index's items with the text key of a new protocol. A dataset added under an older key (its card's
    `text_key`) keeps its index; the protocol's keys are made again from its label store."""
    name = K.text_key_name(card["task"])
    if card.get("text_key") != name:
        if card.get("text_key") not in K.KEYS:
            raise ProtocolError(f"{card['id']}: its text_key {card.get('text_key')!r} is not one of "
                                f"{', '.join(K.KEYS)}")
        if S.sha256_file(ddir / LABELS) != card["labels"]["sha256"]:
            raise ProtocolError(f"{card['id']}: {LABELS} differs from its card; run synaptext data check "
                                f"{card['name']}")
        labels = S.read_labels(ddir)
        items = [{**it, "text_key_sha256": K.text_key(labels[it["id"]], name)} for it in items]
    empty = [it["id"] for it in items if it["text_key_sha256"] == K.EMPTY]
    if empty:
        raise ProtocolError(f"{len(empty)} items have a label without a letter or digit, so no text key: "
                            f"{', '.join(empty[:5])}{' ...' if len(empty) > 5 else ''}; leave them out of the events "
                            "files and add the dataset again (synaptext data add --replace)")
    return items


def make_disjoint(items, roles, key):
    """Items whose key value also occurs in a role ranked before theirs (test, then val, then train) are excluded."""
    if key is None:
        return roles, []
    kv = key_values(items, key)
    best = {}
    for v, r in zip(kv, roles):
        if r and (v not in best or RANK[r] < RANK[best[v]]):
            best[v] = r
    out, excluded = [], []
    for it, v, r in zip(items, kv, roles):
        if r and best[v] != r:
            excluded.append({"id": it["id"], "role": r, "reason": f"its {key} is in {best[v]}"})
            out.append(None)
        else:
            out.append(r)
    return out, excluded


def leakage(items, roles, held_values, key, groups):
    """synaptext.audit.split_leakage on each pair of roles: counts per grouping column, no example values."""
    import numpy as np

    from ..audit import split_leakage
    cols = {"participant": [it["participant"] for it in items], "session": [it["session"] for it in items],
            "run": [f"{it['session']}/{it['run']}" for it in items], "text": [it["text_key_sha256"] for it in items],
            "held_out": held_values}
    for g in groups:
        cols[g] = [it[g] for it in items]
    if key and key != "text":
        cols[key] = [it[key] for it in items]
    out = {}
    for a, b in (("train", "test"), ("val", "test"), ("train", "val")):
        idx = [i for i, r in enumerate(roles) if r in (a, b)]
        if not idx:
            continue
        split = {"fold": np.array(["0"] * len(idx), dtype=object),
                 "role": np.array(["train" if roles[i] == a else "test" for i in idx], dtype=object),
                 "id": np.array([items[i]["id"] for i in idx], dtype=object),
                 "groups": {g: np.array([v[i] for i in idx], dtype=object) for g, v in cols.items()},
                 "y_true": None}
        res = split_leakage(split, "held_out", "classification")
        out[f"{a}_{b}"] = {u: {"rows_affected": d["test_rows_affected"], "shared_values": d["shared_values"]}
                           for u, d in res["per_unit"].items()}
    return out


def _next_version(d, name):
    have = [int(p.stem.rsplit("@", 1)[1]) for p in d.glob(f"{name}@*.toml") if p.stem.rsplit("@", 1)[1].isdigit()]
    return max(have, default=0) + 1


def protocol_toml(p):
    """The protocol file: top-level keys, then its tables, in the bench's protocol order."""
    head = ("# A local protocol, written by `synaptext protocol new` (docs/protocols-local.md). Locked: a change is a new\n"
            "# version. It lives on this machine only; the dataset's recordings and labels never leave it.\n")
    out = [head]
    tables = ("split", "roles", "labels", "metrics", "controls", "compare")
    for k, v in p.items():
        if k not in tables:
            out.append(f"{S._toml_key(k)} = {S._toml_value(v)}\n")
    for t in tables:
        out.append(f"\n[{t}]\n")
        for k, v in p[t].items():
            out.append(f"{S._toml_key(k)} = {S._toml_value(v)}\n")
    return "".join(out)


def plugin_split(sp, values, test, val, fractions, seed):
    """A plugin splitter's roles for the distinct values, checked: each value gets exactly one of train, val and test."""
    distinct = sorted(set(values))
    spec = {"test": list(test), "val": list(val)} if test or val else {"fractions": list(fractions or (60, 20, 20))}
    got = sp.obj.split(list(distinct), spec, seed)
    if not isinstance(got, dict) or set(got) != set(distinct) or set(got.values()) - set(ROLES):
        raise ProtocolError(f"splitter {sp.name} did not give each of the {len(distinct)} values of {sp.obj.unit} "
                            "one role of train, val and test (synaptext plugins check shows its contract)")
    return got


def build(repo, workspace, dataset, held=None, test=(), val=(), fractions=None, seed=0, template=None, name=None,
          version=None, dry_run=False, splitter=None, project=None):
    """Builds, checks and (unless dry_run) writes a local protocol. Returns the result document's fields.
    `splitter` is a plugin splitter (`<plugin>:<name>`); it holds out its own unit, a grouping column."""
    dname = S.name_of(dataset)
    ddir = S.datasets_dir(workspace) / dname
    if not (ddir / "dataset.toml").is_file():
        raise ProtocolError(f"no dataset local:{dname} (synaptext data list shows them; synaptext data add makes one)")
    card = S.read_card(ddir)
    for key, fname in (("items", "items.tsv"),):
        if S.sha256_file(ddir / fname) != card[key]["sha256"]:
            raise ProtocolError(f"local:{dname}: {fname} differs from its card; run synaptext data check {dname}")
    task = card["task"]
    tname = template or DEFAULT_TEMPLATE.get(task)
    if not tname:
        raise ProtocolError(f"no default template for task {task}; pass --template")
    reg = registry(repo, workspace, project) if ":" in tname or splitter else None
    sp = plugin_part(reg, splitter, "splitter") if splitter else None
    if sp is not None:
        if held not in (None, sp.obj.unit):
            raise ProtocolError(f"splitter {splitter} holds out {sp.obj.unit}, not {held}")
        held = sp.obj.unit
    if not held:
        raise ProtocolError("give --held-out, or a plugin --splitter")
    tpl, tpl_sha = load_template(repo, tname, reg)
    plugin_metrics = [m for m in tpl["metrics"].get("primary", []) + tpl["metrics"].get("report", []) if ":" in m]
    if plugin_metrics:
        reg = reg or registry(repo, workspace, project)
        for m in plugin_metrics:
            plugin_part(reg, m, "metric")
    if task not in tpl["tasks"]:
        raise ProtocolError(f"template {tname} is for {', '.join(tpl['tasks'])} datasets; local:{dname} is {task}")
    if held not in tpl["held_out"]:
        raise ProtocolError(f"template {tname} allows --held-out {', '.join(tpl['held_out'])}, not {held}")
    from .readers import read_tsv
    cols, items = read_tsv(ddir / "items.tsv", quoted=False)
    items = current_keys(ddir, card, items)
    groups = [c for c in cols if c not in S.ITEM_COLUMNS]
    has = set(groups)
    if sp is not None and held not in has:
        raise ProtocolError(f"splitter {splitter} holds out {held}, which is not a column of local:{dname}'s index "
                            f"(its grouping columns: {', '.join(groups) or 'none'})")
    values = unit_values(items, held, task, has)
    by_value = plugin_split(sp, values, test, val, fractions, seed) if sp else assign(values, test, val, fractions, seed)
    roles = [by_value[v] for v in values]
    key, note = disjoint_key(tpl, has)
    roles, excluded = make_disjoint(items, roles, key)
    by_role = Counter(r for r in roles if r)
    empty = [r for r in ROLES if not by_role.get(r)]
    leak = leakage(items, roles, values, key, groups)
    problems = []
    if empty:
        problems.append(f"no items left in {', '.join(empty)}")
    for pair, per in leak.items():
        for unit in ("held_out",) + ((key,) if key else ()):
            d = per.get(unit)
            if d and d["shared_values"]:
                problems.append(f"{pair}: {d['shared_values']} values of {unit} are in both roles "
                                f"({d['rows_affected']} rows)")
    pname = name or f"{dname}-{held}"
    if not S.NAME.match(pname):
        raise ProtocolError(f"--name {pname!r}: 1-64 of a-z, 0-9, '_' or '-'")
    pdir = protocols_dir(workspace)
    units = []
    for it, r in zip(items, roles):
        if r:
            u = {k: it[k] for k in ("id", "participant", "session", "run")}
            u.update(role=r, label_sha256=it["label_sha256"], text_key_sha256=it["text_key_sha256"])
            u.update({g: it[g] for g in groups})
            units.append(u)
    participants = defaultdict(set)
    for u in units:
        participants[u["role"]].add(u["participant"])
    counts = {"units": len(units), "by_role": {r: by_role.get(r, 0) for r in ROLES},
              "excluded": dict(Counter(x["role"] for x in excluded)),
              "participants": {r: len(participants[r]) for r in ROLES},
              "held_out_values": {r: sum(1 for v in by_value.values() if v == r) for r in ROLES}}
    used = ([tname] if ":" in tname else []) + ([splitter] if splitter else []) + plugin_metrics
    plugins = [reg.get(n).provenance() for n in dict.fromkeys(used)] if used else []
    split_by = splitter or f"{held}@1"
    doc = {"dataset": f"local:{dname}", "dataset_sha256": card["content_sha256"], "template": tname, "plugins": plugins,
           "held_out_unit": held, "disjoint_on": key or "none", "note": note, "counts": counts, "leakage": leak,
           "problems": problems, "written": False}
    if problems:
        return doc
    ver = version or _next_version(pdir, pname)
    pid = f"local:{pname}@{ver}"
    manifest = {"schema": MANIFEST_SCHEMA, "protocol": pid, "dataset": f"local:{dname}",
                "dataset_sha256": card["content_sha256"], "text_key": K.text_key_name(task),
                "roles": {r: r for r in ROLES}, "splitter": split_by, "seed": seed if fractions or sp else None,
                "assignment": {"test": sorted(v for v, r in by_value.items() if r == "test"),
                               "val": sorted(v for v, r in by_value.items() if r == "val")} if held in
                ("participant", "session", "run", "story") or sp else None,
                "counts": counts, "leakage": leak, "excluded": excluded, "units": units}
    mbytes = (json.dumps(manifest, indent=1, sort_keys=True) + "\n").encode("utf-8")
    proto = {"id": pid, "scope": "local", "template": tname, "template_sha256": tpl_sha,
             "datasets": [f"local:{dname}"], "dataset_sha256": {f"local:{dname}": card["content_sha256"]},
             "view": "{method_view}", "held_out_unit": held, "disjoint_on": key or "none",
             "decoding": tpl["decoding"], "attestation": tpl.get("attestation", "ids"),
             "split": {"manifest": f"splits/{pname}@{ver}.json", "sha256": S.sha256_bytes(mbytes),
                       "splitter": split_by},
             "roles": {r: r for r in ROLES},
             "labels": {"source": "dataset", "key": "id", "text": f"the label store of local:{dname}"},
             "metrics": tpl["metrics"], "controls": tpl["controls"], "compare": tpl["compare"]}
    if plugins:  # the outside code the protocol depends on, with its provenance (docs/plugins.md §3)
        proto["plugins"] = plugins
    # The same split asked for again: point at the protocol that has it instead of writing a new version.
    for p in sorted(pdir.glob(f"{pname}@*.toml")) if version is None else []:
        old = S.tomllib.loads(p.read_text(encoding="utf-8"))
        om = p.parent / old.get("split", {}).get("manifest", "")
        if old.get("template") != tname or not om.is_file():
            continue
        om = json.loads(om.read_text(encoding="utf-8"))
        if all(om.get(k) == manifest[k] for k in ("dataset_sha256", "splitter", "units", "excluded")):
            doc.update(id=old["id"], path=str(p), existing=True)
            return doc
    path = pdir / f"{pname}@{ver}.toml"
    if path.exists():
        raise ProtocolError(f"local:{pname}@{ver} exists; a protocol is locked: leave --version out for the next one")
    doc.update(id=pid, path=str(path), manifest=str(pdir / "splits" / f"{pname}@{ver}.json"),
               split_sha256=proto["split"]["sha256"], existing=False)
    if dry_run:
        return doc
    (pdir / "splits").mkdir(parents=True, exist_ok=True)
    (pdir / "splits" / f"{pname}@{ver}.json").write_bytes(mbytes)
    path.write_text(protocol_toml(proto), encoding="utf-8")
    doc["written"] = True
    return doc


def read_local(workspace, pid):
    """(path, protocol, manifest or None, manifest sha256 matches)."""
    if not pid.startswith("local:"):
        raise ProtocolError(f"{pid} is not a local protocol id (local:<name>@<v>)")
    path = protocols_dir(workspace) / f"{pid[len('local:'):]}.toml"
    if not path.is_file():
        raise ProtocolError(f"no local protocol {pid} under {protocols_dir(workspace)}")
    p = S.tomllib.loads(path.read_text(encoding="utf-8"))
    m = path.parent / p["split"]["manifest"]
    if not m.is_file():
        return path, p, None, False
    b = m.read_bytes()
    return path, p, json.loads(b), S.sha256_bytes(b) == p["split"]["sha256"]
