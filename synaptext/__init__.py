"""Shared harness for Synaptext (see docs/protocol.md).

The variables are SYNAPTEXT_* (the Synaptext rename). Their older name, BENCH_*, keeps working until a later change
removes it: when the package is imported, each SYNAPTEXT_<NAME> that is unset or empty is taken from BENCH_<NAME>,
with one note on stderr, as the CLI does (crates/bench-cli/src/env.rs).

`__version__` is the toolkit's version: in the copies the `synaptext` wheel installs (site-packages and the packaged
snapshot), the wheel's, from the synaptext/_version.py that scripts/wheel/build.sh writes; in a clone, the version of
crates/bench-cli/Cargo.toml; "unknown" otherwise. This module stays importable on every Python the wheel installs on
(3.8 and newer).
"""
import os as _os
import re as _re
import sys as _sys

PREFIX = "SYNAPTEXT_"
OLD_PREFIXES = ("BENCH_",)


def _checkout_version():
    """The [package] version of the clone's crates/bench-cli/Cargo.toml, or "unknown"."""
    cargo = _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "crates", "bench-cli",
                          "Cargo.toml")
    section = None
    try:
        with open(cargo, encoding="utf-8") as f:
            for line in f:
                m = _re.match(r"\s*\[([^\]]+)\]", line)
                if m:
                    section = m.group(1).strip()
                    continue
                m = _re.match(r'\s*version\s*=\s*"([^"]+)"', line)
                if section == "package" and m:
                    return m.group(1)
    except OSError:
        pass
    return "unknown"


try:
    from ._version import __version__
except ImportError:
    __version__ = _checkout_version()


def adopt_old_names(environ=None, err=None):
    """Sets each unset or empty SYNAPTEXT_<NAME> from BENCH_<NAME>; returns the older names read."""
    environ = _os.environ if environ is None else environ
    rests = sorted({k[len(p):] for k in environ for p in OLD_PREFIXES if k.startswith(p) and len(k) > len(p)})
    used = []
    for rest in rests:
        new = PREFIX + rest
        if environ.get(new):
            continue
        old = next((p + rest for p in OLD_PREFIXES if environ.get(p + rest)), None)
        if old:
            environ[new] = environ[old]
            used.append((old, new))
    if used:
        names = ", ".join(f"{o} as {n}" for o, n in used)
        print(f"note: read {names}; set the SYNAPTEXT_* names, the BENCH_* names are deprecated, to be removed in a later minor release",
              file=_sys.stderr if err is None else err)
    return [o for o, _ in used]


adopt_old_names()
