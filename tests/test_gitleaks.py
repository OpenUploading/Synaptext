"""Secret scan of the tree with gitleaks, using .gitleaks.toml.

Runs when gitleaks is installed: GITLEAKS names the binary, else `gitleaks` on PATH. scripts/azure/pytest.sh installs
a pinned release; elsewhere the scan skips without it. The config check runs everywhere.
"""
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / ".gitleaks.toml"


def test_the_config_keeps_the_default_rules():
    try:
        import tomllib
    except ModuleNotFoundError:   # Python 3.10
        tomllib = pytest.importorskip("tomli")
    cfg = tomllib.loads(CONFIG.read_text())
    assert cfg["extend"] == {"useDefault": True}, "the default rules stay on"
    assert "rules" not in cfg and not cfg.get("extend", {}).get("disabledRules"), "no rule is replaced or turned off"


def test_the_tree_has_no_secrets(tmp_path):
    exe = os.environ.get("GITLEAKS") or shutil.which("gitleaks")
    if not exe or not Path(exe).is_file():
        pytest.skip("gitleaks is not installed (set GITLEAKS or put it on PATH)")
    report = tmp_path / "report.json"
    p = subprocess.run([exe, "dir", str(REPO), "--config", str(CONFIG), "--no-banner", "--redact", "--exit-code", "3",
                        "--report-format", "json", "--report-path", str(report)],
                       capture_output=True, text=True, timeout=900)
    assert p.returncode in (0, 3), f"gitleaks did not run (exit {p.returncode}):\n{p.stderr[-3000:]}"
    found = json.loads(report.read_text() or "[]") if report.exists() else []
    where = sorted(f"{os.path.relpath(f['File'], REPO)}:{f['StartLine']} {f['RuleID']}" for f in found)
    assert p.returncode == 0 and not where, f"gitleaks reports {len(where)} possible secrets:\n" + "\n".join(where)
