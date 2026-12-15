"""Shared harness for Synaptext (see docs/protocol.md).

The variables are SYNAPTEXT_* (the Synaptext rename). Their older name, BENCH_*, keeps working until a later change
removes it: when the package is imported, each SYNAPTEXT_<NAME> that is unset or empty is taken from BENCH_<NAME>,
with one note on stderr, as the CLI does (crates/bench-cli/src/env.rs).
"""
import os as _os
import sys as _sys

PREFIX = "SYNAPTEXT_"
OLD_PREFIXES = ("BENCH_",)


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
