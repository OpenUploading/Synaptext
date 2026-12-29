"""packaging/docker/install.sh runtime: where uv goes. curl, git, uv's installer and `synaptext` are stand-ins, so
nothing is downloaded or built; the real steps run in tests/docker_install_azure.sh."""
import os
import platform
import shutil
import subprocess
from pathlib import Path

import pytest

INSTALL = Path(__file__).resolve().parents[1] / "packaging" / "docker" / "install.sh"
CERTS = Path("/etc/ssl/certs/ca-certificates.crt")  # without it the script calls apt-get

pytestmark = pytest.mark.skipif(platform.system() != "Linux" or not CERTS.exists() or shutil.which("bash") is None,
                                reason="needs Linux with bash and ca-certificates")

# What uv's installer does, as far as the script can see: an executable in $UV_INSTALL_DIR.
UV_INSTALLER = """mkdir -p "$UV_INSTALL_DIR" &&
printf '#!/bin/sh\\necho uv stub\\n' > "$UV_INSTALL_DIR/uv" && chmod +x "$UV_INSTALL_DIR/uv"
"""


def runtime(tmp_path: Path, prefix: Path) -> subprocess.CompletedProcess:
    """`install.sh runtime` with a PATH that holds the stand-ins and the few commands the script calls, and no uv."""
    tools = tmp_path / "tools"
    if not tools.exists():
        tools.mkdir()
        (tmp_path / "home").mkdir()
        (tmp_path / "uv-installer.sh").write_text(UV_INSTALLER)
        stubs = {"git": "", "curl": f'echo "$*" >> "{tmp_path}/curl.log"; cat "{tmp_path}/uv-installer.sh"',
                 "synaptext": f'echo "$* with $(command -v uv)" >> "{tmp_path}/synaptext.log"'}
        for name, body in stubs.items():
            (tools / name).write_text(f"#!/bin/sh\n{body}\n")
            (tools / name).chmod(0o755)
        for name in ("cat", "chmod", "dirname", "env", "mkdir", "sh"):
            (tools / name).symlink_to(shutil.which(name))
    env = {"PATH": str(tools), "HOME": str(tmp_path / "home"), "PREFIX": str(prefix)}
    return subprocess.run([shutil.which("bash"), str(INSTALL), "runtime"], env=env, capture_output=True, text=True,
                          timeout=60)


def test_uv_goes_to_the_home_of_a_user_who_cannot_write_to_the_prefix(tmp_path):
    prefix = tmp_path / "prefix"
    prefix.mkdir()
    if os.geteuid() == 0:  # file modes do not stop root, but nobody can create a file in /proc/sys
        (prefix / "bin").symlink_to("/proc/sys")
    else:
        (prefix / "bin").mkdir(mode=0o555)
    assert not os.access(prefix / "bin", os.W_OK)

    p = runtime(tmp_path, prefix)
    assert p.returncode == 0, p.stderr
    uv = tmp_path / "home" / ".local" / "bin" / "uv"
    assert uv.is_file()
    assert (tmp_path / "synaptext.log").read_text() == f"setup core with {uv}\n"

    # Again: the uv of the first run is found, though the caller's PATH does not name ~/.local/bin.
    p = runtime(tmp_path, prefix)
    assert p.returncode == 0, p.stderr
    assert len((tmp_path / "curl.log").read_text().splitlines()) == 1


def test_uv_goes_to_a_writable_prefix(tmp_path):
    prefix = tmp_path / "prefix"
    p = runtime(tmp_path, prefix)
    assert p.returncode == 0, p.stderr
    assert (tmp_path / "synaptext.log").read_text() == f"setup core with {prefix / 'bin' / 'uv'}\n"
    assert not (tmp_path / "home" / ".local").exists()
