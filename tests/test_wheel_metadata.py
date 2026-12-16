"""tests/wheel_metadata.py: the checks a built `synaptext` wheel must pass before it could go
to PyPI, run here on small hand-made wheels. The real wheel is built and checked by tests/wheel_install_azure.sh."""
import importlib.util
import zipfile

import pytest

from synaptext.paths import REPO

spec = importlib.util.spec_from_file_location("wheel_metadata", REPO / "tests" / "wheel_metadata.py")
wm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wm)

META = """Metadata-Version: 2.4
Name: synaptext
Version: 0.1.0
Summary: Synaptext: measure published brain-to-text methods with controls
Requires-Python: >=3.8
License-Expression: Apache-2.0
Classifier: Programming Language :: Rust
Project-URL: Repository, https://github.com/OpenUploading/Synaptext
Description-Content-Type: text/markdown; charset=UTF-8; variant=GFM

# synaptext

The command.
"""
WHEEL = "Wheel-Version: 1.0\nGenerator: maturin\nRoot-Is-Purelib: false\nTag: py3-none-manylinux_2_17_x86_64\n"
SNAP = "synaptext-0.1.0.data/data/share/synaptext/snapshot/"
PKG = "synaptext-0.1.0.data/purelib/synaptext/"
VERSION_PY = '"""Written by scripts/wheel/build.sh."""\n__version__ = "0.1.0"\n'


def make(tmp_path, name="synaptext-0.1.0-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl", meta=META,
         extra=(), drop=()):
    files = {"synaptext-0.1.0.dist-info/METADATA": meta, "synaptext-0.1.0.dist-info/WHEEL": WHEEL,
             "synaptext-0.1.0.data/scripts/synaptext": "ELF", SNAP + "COMMIT": "abc1234\n",
             SNAP + "pipeline/experiments.toml": "", SNAP + "pyproject.toml": "",
             PKG + "__init__.py": "", PKG + "_version.py": VERSION_PY, **dict(extra)}
    path = tmp_path / name
    with zipfile.ZipFile(path, "w") as z:
        for n, body in files.items():
            if n not in drop:
                z.writestr(n, body)
    return str(path)


def failed(results):
    return [msg for ok, msg in results if not ok]


@pytest.mark.parametrize("plat", [
    "manylinux_2_17_x86_64.manylinux2014_x86_64",
    "manylinux2014_x86_64.manylinux_2_17_x86_64",  # maturin's order: the legacy alias first
    "manylinux_2_17_x86_64",
])
def test_a_complete_wheel_passes_every_check_whatever_the_order_of_its_platform_set(tmp_path, plat):
    wheel = make(tmp_path, name=f"synaptext-0.1.0-py3-none-{plat}.whl")
    assert failed(wm.check(wheel, "0.1.0", "manylinux_2_17_x86_64")) == []


def test_the_version_is_read_from_cargo_toml_package_section(tmp_path):
    cargo = tmp_path / "Cargo.toml"
    cargo.write_text('[package]\nname = "synaptext"\nversion = "0.2.0"\n\n[dependencies]\nclap = { version = "4" }\n'
                     'serde = "1"\n[dependencies.x]\nversion = "9"\n')
    assert wm.cargo_version(cargo) == "0.2.0"
    assert any("Cargo.toml's 0.2.0" in m for m in failed(wm.check(make(tmp_path), "0.2.0")))


@pytest.mark.parametrize("change, expect", [
    (dict(name="synaptext-0.1.0-py3-none-linux_x86_64.whl"), "is one PyPI accepts"),
    (dict(name="synaptext-0.1.0-py3-none-manylinux_2_35_x86_64.whl"), "includes manylinux_2_17_x86_64"),
    (dict(name="synaptext-0.1.0-py3-none-manylinux2014_x86_64.manylinux_2_17_aarch64.whl"),
     "includes manylinux_2_17_x86_64"),
    (dict(meta=META.replace("License-Expression: Apache-2.0", "License-Expression: MIT")), "licence License-Expression: MIT"),
    (dict(meta=META.replace("Classifier: Programming Language :: Rust",
                            "Classifier: License :: OSI Approved :: Apache Software License")),
     "no licence classifier beside License-Expression (1 found)"),
    (dict(meta=META.replace("Project-URL: Repository, https://github.com/OpenUploading/Synaptext\n", "")),
     "Project-URL Repository"),
    (dict(meta=META.split("\n\n")[0] + "\n\n"), "long description, 0 characters"),
    (dict(drop={"synaptext-0.1.0.data/scripts/synaptext"}), "entry point: the synaptext binary"),
    (dict(drop={SNAP + "COMMIT"}), "snapshot has COMMIT"),
    (dict(drop={PKG + "__init__.py"}), "python package: synaptext-0.1.0.data/purelib/synaptext/__init__.py"),
    (dict(drop={PKG + "_version.py"}), "python package: _version.py gives no __version__"),
    (dict(extra={PKG + "_version.py": VERSION_PY.replace("0.1.0", "0.0.9")}),
     "python package: _version.py gives 0.0.9, the wheel's 0.1.0"),
    (dict(extra={SNAP + "synaptext/__pycache__/x.cpython-310.pyc": ""}), "no build stage, git, cache or env file"),
    (dict(extra={SNAP + ".env": "TOKEN=x"}), "no build stage, git, cache or env file"),
])
def test_each_check_fails_on_the_wheel_that_breaks_it(tmp_path, change, expect):
    platform = "manylinux_2_17_x86_64" if "includes" in expect else None
    msgs = failed(wm.check(make(tmp_path, **change), "0.1.0", platform))
    assert len(msgs) == 1 and expect in msgs[0], msgs


def test_a_clone_takes_the_package_version_from_cargo_toml():
    import synaptext
    assert not (REPO / "synaptext" / "_version.py").exists()  # only the wheel's copies have one (scripts/wheel/build.sh)
    assert synaptext.__version__ == wm.cargo_version(REPO / "crates" / "bench-cli" / "Cargo.toml")


def test_the_older_license_field_counts_when_there_is_no_expression(tmp_path):
    meta = META.replace("License-Expression: Apache-2.0", "License: Apache-2.0").replace("2.4", "2.1", 1)
    assert failed(wm.check(make(tmp_path, meta=meta), "0.1.0")) == []


def test_main_prints_one_line_per_check_and_exits_one_on_a_failure(tmp_path, capsys):
    cargo = tmp_path / "Cargo.toml"
    cargo.write_text('[package]\nversion = "0.1.0"\n')
    assert wm.main([make(tmp_path), "--cargo-toml", str(cargo)]) == 0
    assert capsys.readouterr().out.splitlines()[-1] == "wheel metadata: ok"
    bad = make(tmp_path, name="synaptext-0.1.0-py3-none-linux_x86_64.whl")
    assert wm.main([bad, "--cargo-toml", str(cargo)]) == 1
    out = capsys.readouterr().out
    assert "wheel metadata: FAIL platform tag linux_x86_64" in out and out.splitlines()[-1] == "wheel metadata: 1 failed"
