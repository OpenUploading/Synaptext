"""python -m synaptext.plugins list|check ...: one JSON document on stdout, its exit code.

Started by `synaptext plugins` (crates/bench-cli/src/plugins.rs), which resolves the workspace and the interpreter;
usable by itself the same way. Exit codes: 0 ok, 1 a contract test or discovery found a problem, or an error.
"""
import argparse
import json
import sys
from pathlib import Path

from . import api
from . import contract as C
from . import registry as R


def _registry(a):
    return R.discover(Path(a.repo), workspace=Path(a.workspace) if a.workspace else None,
                      project=Path(a.project) if a.project else None)


def _short(c):
    s = c.provenance()
    return f"  {c.kind:<9} {c.name:<36} {c.dist}{' ' + c.version if c.version else ''}  {s['sha256'][:12]}"


def cmd_list(a):
    reg = _registry(a)
    cs = sorted(reg.contributions.values(), key=lambda c: (api.KINDS.index(c.kind), c.plugin, c.name))
    if a.kind:
        cs = [c for c in cs if c.kind == a.kind]
    lines = [f"{len(cs)} contributions ({sum(1 for c in cs if c.plugin)} from plugins)"]
    lines += [_short(c) for c in cs]
    lines += [f"refused: {p}" for p in reg.problems]
    return {"command": "plugins list", "ok": True, "exit_code": 0, "contributions": [c.summary() for c in cs],
            "problems": reg.problems, "lines": lines}, 0


def cmd_check(a):
    reg = _registry(a)
    chosen = []
    for n in a.names or []:
        found = [c for c in reg.contributions.values() if c.name == n or c.plugin == n]
        if not found and n in reg.refused_of:
            continue
        if not found:
            msg = f"no plugin or contribution {n!r} (synaptext plugins list)"
            return {"command": "plugins check", "ok": False, "exit_code": 1, "error": msg,
                    "lines": [f"error: {msg}"]}, 1
        chosen += [c for c in found if c not in chosen]
    if not a.names:
        chosen = list(reg.contributions.values())
    results = []
    for c in sorted(chosen, key=lambda c: (api.KINDS.index(c.kind), c.name)):
        found = C.check(c, reg)
        results.append({"name": c.name, "kind": c.kind, "ok": not found, "problems": found,
                        "provenance": c.provenance()})
    named = set(a.names or []) | {c.plugin for c in chosen}
    refused = reg.problems if not a.names else [p for n in sorted(named) for p in reg.refused_of.get(n, [])]
    ok = all(r["ok"] for r in results) and not refused
    lines = [f"{sum(r['ok'] for r in results)} of {len(results)} contributions keep their contract"]
    for r in results:
        lines.append(f"  {'ok  ' if r['ok'] else 'FAIL'} {r['kind']:<9} {r['name']}")
        lines += [f"         {p}" for p in r["problems"]]
    lines += [f"refused: {p}" for p in refused]
    code = 0 if ok else 1
    return {"command": "plugins check", "ok": ok, "exit_code": code, "results": results, "problems": refused,
            "lines": lines}, code


def parser():
    ap = argparse.ArgumentParser(prog="python -m synaptext.plugins", description=__doc__.split("\n\n")[0])
    ap.add_argument("--repo", default=str(R.REPO))
    ap.add_argument("--workspace")
    ap.add_argument("--project", help="the directory whose synaptext-plugins.toml is read")
    sub = ap.add_subparsers(dest="cmd", required=True)
    ls = sub.add_parser("list")
    ls.add_argument("--kind", choices=api.KINDS)
    ck = sub.add_parser("check")
    ck.add_argument("names", nargs="*", help="contributions or plugins (all when none is given)")
    return ap


def main(argv=None):
    a = parser().parse_args(argv)
    try:
        doc, code = {"list": cmd_list, "check": cmd_check}[a.cmd](a)
    except Exception as e:  # noqa: BLE001 - one JSON document, whatever happens
        doc, code = {"command": f"plugins {a.cmd}", "ok": False, "exit_code": 1, "error": f"{type(e).__name__}: {e}",
                     "lines": [f"error: {type(e).__name__}: {e}"]}, 1
    print(json.dumps(doc, ensure_ascii=False))
    return code


if __name__ == "__main__":
    sys.exit(main())
