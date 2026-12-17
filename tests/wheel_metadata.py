"""Checks a built `synaptext` wheel against what PyPI and an outside user need, without
uploading it:

  python -I tests/wheel_metadata.py WHEEL --cargo-toml crates/bench-cli/Cargo.toml [--platform manylinux_2_17_x86_64]

Standard library only, so it runs in any Python >= 3.8. One line per check, "ok" or "FAIL"; exit 1 when any failed.

- The file name: name `synaptext`, the version of Cargo.toml, a `py3-none` tag and a platform PyPI accepts (manylinux,
  musllinux or macOS; never a bare `linux_*`), and with --platform, that platform among the tag's dot-separated set
  (maturin writes the compressed set, e.g. `manylinux2014_x86_64.manylinux_2_17_x86_64`, legacy alias first).
- METADATA: Metadata-Version, Name, Version, Summary, Requires-Python, the licence (`License-Expression`, else
  `License`) Apache-2.0 and no licence classifier beside an expression (PyPI refuses the pair), a Markdown long
  description that is not empty, and a Repository URL.
- WHEEL: `Root-Is-Purelib: false` (a platform wheel).
- Entry points: the binary `synaptext` under `<name>-<version>.data/scripts/`.
- The snapshot: `share/synaptext/snapshot/` with COMMIT, pipeline/experiments.toml and pyproject.toml, and no file from a
  build stage, a git directory, a Python cache or an env file.
- The Python package: `synaptext/` under `<name>-<version>.data/purelib/`, which installers put into site-packages, with
  `__init__.py` and a `_version.py` that gives the wheel's version.
- Size: under PyPI's default limit of 100 MiB.
"""
import argparse
import re
import sys
import zipfile
from email.parser import HeaderParser

PYPI_LIMIT = 100 * 1024 * 1024
FORBIDDEN = re.compile(r"(^|/)(\.git|__pycache__|\.DS_Store|stage)(/|$)|\.pyc$|(^|/)\.env(\.|$)")


def cargo_version(path):
    """The [package] version of a Cargo.toml, read without a TOML parser (Python 3.8 has none)."""
    section = None
    with open(path, encoding="utf-8") as f:
        for line in f:
            m = re.match(r"\s*\[([^\]]+)\]", line)
            if m:
                section = m.group(1).strip()
                continue
            m = re.match(r'\s*version\s*=\s*"([^"]+)"', line)
            if section == "package" and m:
                return m.group(1)
    raise SystemExit(f"{path}: no [package] version")


def check(wheel, version, platform=None):
    """[(ok, message)] for every check of the module docstring."""
    out = []

    def add(ok, msg):
        out.append((bool(ok), msg))

    name = wheel.replace("\\", "/").rsplit("/", 1)[-1]
    m = re.fullmatch(r"(?P<n>[^-]+)-(?P<v>[^-]+)-(?P<py>[^-]+)-(?P<abi>[^-]+)-(?P<plat>[^-]+)\.whl", name)
    add(m, f"file name {name} has the five wheel fields")
    if not m:
        return out
    add(m["n"] == "synaptext", f"distribution name {m['n']} is synaptext")
    add(m["v"] == version, f"version {m['v']} is Cargo.toml's {version}")
    add((m["py"], m["abi"]) == ("py3", "none"), f"python tag {m['py']}-{m['abi']} is py3-none")
    plats = m["plat"].split(".")
    pypi = all(p.startswith(("manylinux", "musllinux", "macosx", "win")) for p in plats)
    add(pypi, f"platform tag {m['plat']} is one PyPI accepts (not a bare linux_*)")
    if platform:
        add(platform in plats, f"platform tag {m['plat']} includes {platform}")

    with zipfile.ZipFile(wheel) as z:
        names = z.namelist()
        dist = f"{m['n']}-{m['v']}.dist-info"
        meta_raw = z.read(f"{dist}/METADATA").decode("utf-8") if f"{dist}/METADATA" in names else ""
        wheel_raw = z.read(f"{dist}/WHEEL").decode("utf-8") if f"{dist}/WHEEL" in names else ""
        pkg = f"{m['n']}-{m['v']}.data/purelib/synaptext/"
        version_raw = z.read(pkg + "_version.py").decode("utf-8") if pkg + "_version.py" in names else ""
        size = sum(i.file_size for i in z.infolist())
    add(meta_raw, f"{dist}/METADATA is present")
    add(wheel_raw, f"{dist}/WHEEL is present")

    meta = HeaderParser().parsestr(meta_raw)
    body = meta.get_payload() or ""
    add(meta["Metadata-Version"], f"Metadata-Version {meta['Metadata-Version']}")
    add(meta["Name"] == "synaptext", f"Name {meta['Name']}")
    add(meta["Version"] == version, f"Version {meta['Version']}")
    add((meta["Summary"] or "").strip(), f"Summary: {meta['Summary']}")
    add(meta["Requires-Python"], f"Requires-Python {meta['Requires-Python']}")
    expr, lic = meta["License-Expression"], meta["License"]
    add((expr or lic) == "Apache-2.0", f"licence {'License-Expression' if expr else 'License'}: {expr or lic}")
    classifiers = meta.get_all("Classifier") or []
    lic_cls = [c for c in classifiers if c.startswith("License ::")]
    add(not (expr and lic_cls), f"no licence classifier beside License-Expression ({len(lic_cls)} found)")
    add((meta["Description-Content-Type"] or "").startswith("text/markdown"),
        f"Description-Content-Type {meta['Description-Content-Type']}")
    add(body.strip(), f"long description, {len(body.strip())} characters")
    urls = meta.get_all("Project-URL") or []
    add(any(u.split(",", 1)[0].strip().lower() == "repository" for u in urls), f"Project-URL Repository ({len(urls)} URLs)")

    add(re.search(r"^Root-Is-Purelib: false$", wheel_raw, re.M), "WHEEL: Root-Is-Purelib: false")

    scripts = sorted(n.rsplit("/", 1)[-1] for n in names if n.startswith(f"{m['n']}-{m['v']}.data/scripts/"))
    add("synaptext" in scripts, f"entry point: the synaptext binary in .data/scripts ({', '.join(scripts) or 'none'})")

    snap = f"{m['n']}-{m['v']}.data/data/share/synaptext/snapshot/"
    for rel in ("COMMIT", "pipeline/experiments.toml", "pyproject.toml"):
        add(snap + rel in names, f"snapshot has {rel}")
    add(pkg + "__init__.py" in names, f"python package: {pkg}__init__.py")
    pv = re.search(r'^__version__ = "([^"]+)"$', version_raw, re.M)
    add(pv and pv.group(1) == version,
        f"python package: _version.py gives {pv.group(1) if pv else 'no __version__'}, the wheel's {version}")
    bad =[n for n in names if FORBIDDEN.search(n)]
    add(not bad, f"no build stage, git, cache or env file in the wheel ({', '.join(bad[:5]) or 'none'})")
    add(size < PYPI_LIMIT, f"unpacked size {size / 2**20:.1f} MiB is under PyPI's 100 MiB default")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("wheel")
    ap.add_argument("--cargo-toml", required=True)
    ap.add_argument("--platform", help="a platform tag the wheel must carry, e.g. manylinux_2_17_x86_64")
    a = ap.parse_args(argv)
    results = check(a.wheel, cargo_version(a.cargo_toml), a.platform)
    for ok, msg in results:
        print(f"wheel metadata: {'ok  ' if ok else 'FAIL'} {msg}")
    failed = sum(not ok for ok, _ in results)
    print(f"wheel metadata: {'ok' if not failed else f'{failed} failed'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
