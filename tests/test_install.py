"""scripts/install.sh from a local directory of release files (--from DIR): it checks the checksum, installs
`synaptext`, and links `bench`, the CLI's older name, to it unless another `bench` is there. The
binary is a stand-in shell script, so no release is needed. Linux only, like the prebuilt binaries the script installs."""

import hashlib
import os
import platform
import subprocess
import tarfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
INSTALL = REPO / "scripts" / "install.sh"

pytestmark = pytest.mark.skipif(platform.system() != "Linux", reason="install.sh installs Linux binaries only")

# A stand-in for the binary: like the real one, it names itself after the name it was started under.
FAKE = '#!/bin/sh\ncase $(basename "$0") in bench) n=bench ;; *) n=synaptext ;; esac\necho "$n 9.9.9"\n'
NAMES = ["bench", "synaptext"]


def target() -> str:
    arch = {"x86_64": "x86_64", "amd64": "x86_64", "aarch64": "aarch64", "arm64": "aarch64"}[platform.machine()]
    return f"{arch}-unknown-linux-musl"


def release(d: Path, body: str = FAKE, sums: str | None = None) -> Path:
    stage = d / "stage"
    stage.mkdir(parents=True)
    exe = stage / "synaptext"
    exe.write_text(body)
    exe.chmod(0o755)
    asset = d / f"synaptext-{target()}.tar.gz"
    with tarfile.open(asset, "w:gz") as t:
        t.add(exe, arcname="synaptext")
    digest = hashlib.sha256(asset.read_bytes()).hexdigest()
    (d / "SHA256SUMS").write_text(sums if sums is not None else f"{digest}  {asset.name}\n")
    return d


def install(env_extra: dict[str, str], *args: str) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("SYNAPTEXT_", "BENCH_", "GH_", "GITHUB_TOKEN"))}
    env.update(env_extra)
    return subprocess.run(["sh", str(INSTALL), *args], env=env, capture_output=True, text=True, timeout=60)


def test_installs_synaptext_and_links_the_older_name(tmp_path):
    rel = release(tmp_path / "rel")
    bin_dir = tmp_path / "bin"
    p = install({"HOME": str(tmp_path)}, "--from", str(rel), "--dir", str(bin_dir))
    assert p.returncode == 0, p.stderr
    assert f"sha256 ok: synaptext-{target()}.tar.gz" in p.stderr
    assert (bin_dir / "synaptext").is_file() and not (bin_dir / "synaptext").is_symlink()
    assert os.readlink(bin_dir / "bench") == "synaptext"
    run = lambda name: subprocess.run([str(bin_dir / name)], capture_output=True, text=True).stdout
    assert [run(n) for n in NAMES] == [f"{n} 9.9.9\n" for n in NAMES]
    assert "note: read " not in p.stderr
    assert sorted(x.name for x in bin_dir.iterdir()) == NAMES, "no temporary files are left"

    # Again, over the first install: the links and the binary are replaced, not doubled.
    p = install({"HOME": str(tmp_path)}, "--from", str(rel), "--dir", str(bin_dir))
    assert p.returncode == 0, p.stderr
    assert sorted(x.name for x in bin_dir.iterdir()) == NAMES


@pytest.mark.parametrize("kind", ["file", "link-elsewhere", "dangling-link"])
def test_another_bench_in_the_install_directory_is_kept(tmp_path, kind):
    """A `bench` that is not a link to synaptext (another tool's) is left as it is, with one note; synaptext is
    installed all the same."""
    rel = release(tmp_path / "rel")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    other = tmp_path / "other-bench"
    other.write_text("#!/bin/sh\necho other\n")
    other.chmod(0o755)
    bench = bin_dir / "bench"
    if kind == "file":
        bench.write_text(other.read_text())
        bench.chmod(0o755)
    elif kind == "link-elsewhere":
        bench.symlink_to(other)
    else:
        bench.symlink_to(tmp_path / "gone")
    before = (os.readlink(bench) if bench.is_symlink() else None, bench.read_text() if bench.exists() else None)

    p = install({"HOME": str(tmp_path)}, "--from", str(rel), "--dir", str(bin_dir))
    assert p.returncode == 0, p.stderr
    assert (bin_dir / "synaptext").is_file()
    after = (os.readlink(bench) if bench.is_symlink() else None, bench.read_text() if bench.exists() else None)
    assert after == before, "the other bench is untouched"
    notes = [line for line in p.stderr.splitlines() if "is not a link to synaptext" in line]
    assert len(notes) == 1, p.stderr
    assert "as a link to it" not in p.stderr
    assert sorted(x.name for x in bin_dir.iterdir()) == NAMES, "no temporary files are left"


def test_the_older_variable_names_still_work_with_a_note(tmp_path):
    rel = release(tmp_path / "rel")
    bin_dir = tmp_path / "old"
    p = install({"HOME": str(tmp_path), "BENCH_INSTALL_FROM": str(rel), "BENCH_INSTALL_DIR": str(bin_dir)})
    assert p.returncode == 0, p.stderr
    assert (bin_dir / "synaptext").is_file()
    notes = [line for line in p.stderr.splitlines() if "note: read " in line]
    assert len(notes) == 2, p.stderr
    assert any("read BENCH_INSTALL_DIR as SYNAPTEXT_INSTALL_DIR" in n for n in notes), notes
    assert any("read BENCH_INSTALL_FROM as SYNAPTEXT_INSTALL_FROM" in n for n in notes), notes

    # The new name wins, with no note.
    new_dir = tmp_path / "new"
    p = install({"HOME": str(tmp_path), "SYNAPTEXT_INSTALL_FROM": str(rel), "SYNAPTEXT_INSTALL_DIR": str(new_dir),
                 "BENCH_INSTALL_DIR": str(tmp_path / "ignored")})
    assert p.returncode == 0, p.stderr
    assert (new_dir / "synaptext").is_file() and not (tmp_path / "ignored").exists()
    assert "note: read " not in p.stderr


def test_a_checksum_mismatch_installs_nothing(tmp_path):
    rel = release(tmp_path / "rel", sums=f"{'0' * 64}  synaptext-{target()}.tar.gz\n")
    bin_dir = tmp_path / "bin"
    p = install({"HOME": str(tmp_path)}, "--from", str(rel), "--dir", str(bin_dir))
    assert p.returncode == 1
    assert "checksum mismatch" in p.stderr
    assert not bin_dir.exists() or not any(bin_dir.iterdir())


def test_a_binary_that_does_not_run_is_not_installed(tmp_path):
    rel = release(tmp_path / "rel", body="#!/bin/sh\nexit 1\n")
    bin_dir = tmp_path / "bin"
    p = install({"HOME": str(tmp_path)}, "--from", str(rel), "--dir", str(bin_dir))
    assert p.returncode == 1
    assert "does not run" in p.stderr
    assert not any(bin_dir.iterdir()), "neither synaptext nor a link to it is left behind"
