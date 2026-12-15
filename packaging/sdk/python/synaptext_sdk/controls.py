"""The controls a method env can apply, by versioned name (docs/plugins.md, "Controls in method envs").

    from synaptext_sdk import controls
    entry, apply = controls.load("gauss_clip10@1")
    signal = apply(role_inputs, {"seed": seed, "index": list(range(len(role_inputs)))}, rng)

Two forms of control:

- **built in** (`native` names the family): the bench's measured definitions, in the family's own code. `apply` takes
  that method's inputs for a whole role as an indexable sequence (it may be lazy) and returns one.
- **a plugin's** (`native` is ""): `apply(inputs, meta, rng)` on a numpy array holding the whole role (items first),
  returning an array of the same shape and dtype; `synaptext plugins check` tests that contract in the core env. A
  plugin registers its controls for method envs under the entry point group `synaptext_sdk.plugins`, with the
  same name as its `synaptext.plugins` entry point. The entry point gives a
  mapping {name: apply}, or an object with such a mapping as `controls`; names are `<name>@<n>` and are prefixed with
  the plugin's name: `example:flip_time@1`.

`meta` holds the run's `seed` and `index`, the items' indices in the role, so a control can stay deterministic without
consuming an rng in loader order. Standard library only; Python 3.8.
"""
import importlib
import re
from collections import namedtuple

try:
    from importlib import metadata as _md
except ImportError:  # pragma: no cover - Python < 3.8
    _md = None

GROUPS = ("synaptext_sdk.plugins",)
LOCAL_NAME = re.compile(r"^[a-z0-9][a-z0-9_.-]*@[1-9][0-9]*$")
PLUGIN_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]*$")

# name -> (module:function, the family whose inputs it takes, what it does)
BUILTIN = {
    "gauss_clip10@1": ("families.listening_meg.dev.controls:gauss_clip10", "listening_meg",
                       "each window replaced by standard Gaussian noise of its shape, clipped at +-10, seeded by "
                       "(run seed, window index)"),
    "circshift_half@1": ("families.listening_meg.dev.controls:circshift_half", "listening_meg",
                         "the role's N windows rotated against their labels by N // 2"),
    # the example card linear_eeg_example (an example baseline, not a published method; synaptext/examples/)
    "example_gauss@1": ("synaptext.examples.linear_eeg:gauss_epochs", "example",
                        "each item replaced by Gaussian noise of its shape, each channel's SD pooled over the role, "
                        "seeded by (run seed, item index)"),
    "example_derange@1": ("synaptext.examples.linear_eeg:derange_epochs", "example",
                          "each item's input replaced by another item's of the same participant (a derangement), "
                          "labels untouched"),
}

Entry = namedtuple("Entry", "name ref native source dist version description")


class ControlError(LookupError):
    """An unknown control, or a plugin's that cannot be loaded."""


def _entry_points(group):
    if _md is None:
        return []
    eps = _md.entry_points()
    return list(eps.select(group=group)) if hasattr(eps, "select") else list(eps.get(group, []))


def _mapping(obj):
    got = getattr(obj, "controls", obj)
    return got if hasattr(got, "items") else None


def plugin_controls():
    """(entries {full name: (Entry, apply)}, problems [(plugin name, message)]) of the installed plugins' controls."""
    found, problems, seen = {}, [], {}
    for group in GROUPS:
        for ep in _entry_points(group):
            dist = getattr(ep, "dist", None)
            dname = dist.metadata["Name"] if dist is not None else "?"
            version = dist.version if dist is not None else ""
            origin = "{}:{} = {} ({} {})".format(group, ep.name, ep.value, dname, version)
            if not PLUGIN_NAME.match(ep.name):
                problems.append((ep.name, "{}: the entry point's name is not a lower-case plugin name"
                                 .format(origin)))
                continue
            if ep.name in seen:
                if seen[ep.name] != ep.value:
                    problems.append((ep.name, "{}: plugin name {} is taken by {}"
                                     .format(origin, ep.name, seen[ep.name])))
                continue
            seen[ep.name] = ep.value
            try:
                controls = _mapping(ep.load())
            except Exception as e:  # noqa: BLE001 - a broken plugin is reported, never fatal
                problems.append((ep.name, "{}: loading it raised {}: {}".format(origin, type(e).__name__, e)))
                continue
            if controls is None:
                problems.append((ep.name, "{}: gives neither a mapping of controls nor an object with `controls`"
                                 .format(origin)))
                continue
            for n, fn in sorted(controls.items()):
                if not (isinstance(n, str) and LOCAL_NAME.match(n)) or not callable(fn):
                    problems.append((ep.name, "{}: control {!r} is refused: its name is not <name>@<n> or it is not "
                                                "callable".format(origin, n)))
                    continue
                full = "{}:{}".format(ep.name, n)
                found[full] = (Entry(full, "{}:{}".format(ep.value, n), "", "entry_point", dname, version,
                                     (getattr(fn, "__doc__", None) or "").strip().split("\n")[0]), fn)
    return found, problems


def entries():
    """Every control this env can apply: {name: Entry}, the built-in ones first."""
    out = {n: Entry(n, ref, native, "builtin", "synaptext", "", d) for n, (ref, native, d) in BUILTIN.items()}
    for n, (e, _) in plugin_controls()[0].items():
        out.setdefault(n, e)
    return out


def _import(ref):
    module, _, attr = ref.partition(":")
    return getattr(importlib.import_module(module), attr)


def load(name):
    """(Entry, apply) of the control `name`; ControlError when there is none or it cannot be loaded."""
    if name in BUILTIN:
        ref, native, d = BUILTIN[name]
        try:
            return Entry(name, ref, native, "builtin", "synaptext", "", d), _import(ref)
        except (ImportError, AttributeError) as e:
            raise ControlError("control {}: {} cannot be imported here ({}: {}); a built-in control runs from the "
                               "bench's checkout".format(name, ref, type(e).__name__, e))
    found, problems = plugin_controls()
    if name in found:
        return found[name]
    have = sorted(BUILTIN) + sorted(found)
    raise ControlError("no control {} in this env (it has: {}){}".format(
        name, ", ".join(have), "".join("\n  refused: " + p for _, p in problems)))
