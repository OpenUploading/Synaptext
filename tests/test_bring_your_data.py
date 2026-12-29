"""docs/bring-your-data.md, run as written: from recordings to a dataset, a protocol, an audit and a submission.

The block between `<!-- bring-your-data:start` and `<!-- bring-your-data:end -->` is read from the page and run with
bash under `set -euo pipefail`, from the checkout, in a new HOME and a new workspace, as tests/test_first_run.py runs
docs/research.md's first dev run. The end-to-end test needs the built CLI: `SYNAPTEXT_BIN` names it (scripts/azure/pytest.sh
sets it after building `synaptext`); without it, the test skips. The workspace's core env is this interpreter's env,
linked in. The static checks and the test of examples/bring_your_data/to_audit.py on its own always run.
"""
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

try:
    import tomllib
except ImportError:  # Python 3.10: the core env installs tomli (pyproject.toml)
    import tomli as tomllib

REPO = Path(__file__).resolve().parents[1]
DOC = REPO / "docs" / "bring-your-data.md"
PROTOCOL = "local:own-eeg-run@1"
LABEL = "own-eeg-run-v1"
LIMIT_S = 900  # the audit refits 50 times; a node with other heads running may be slower

sys.path.insert(0, str(REPO / "examples" / "bring_your_data"))
import to_audit  # noqa: E402


def block():
    text = DOC.read_text(encoding="utf-8")
    m = re.search(r"^<!-- bring-your-data:start[^\n]*\n```bash\n(.*?)\n```\n<!-- bring-your-data:end -->$", text,
                  re.S | re.M)
    assert m, f"{DOC} has no bring-your-data block (```bash between the bring-your-data markers)"
    return m.group(1)


def commands():
    """The block's commands, comments cut and continuation lines joined."""
    joined = re.sub(r"\\\n\s*", " ", block())
    return [re.sub(r"\s+#.*$", "", line).strip() for line in joined.splitlines() if line.strip()]


def test_the_block_goes_from_recordings_to_a_submission():
    cmds = commands()
    synaptext = [c.split()[1] for c in cmds if c.startswith("synaptext ")]
    assert synaptext == ["data", "data", "data", "protocol", "audit", "submit"], cmds
    joined = "\n".join(cmds)
    assert f"examples/bring_your_data/to_audit.py {PROTOCOL} " in joined
    assert f"~/own-data/audit/{LABEL}/*.json" in joined, "submit takes the record the audit wrote"
    assert "--gpu" not in joined, "the walkthrough runs on CPU"
    assert "--licence" in [c for c in cmds if c.startswith("synaptext submit")][0]
    # the protocol's held-out unit is the audit's, and the label is the one to_audit.py derives from the protocol id
    assert "--held-out run " in joined and to_audit.UNITS[-1] == "run"
    assert PROTOCOL.split(":", 1)[1].replace("@", "-v") == LABEL


def _datacard(capsys, *argv):
    from synaptext.datacard.__main__ import main
    code = main([str(a) for a in argv])
    return code, json.loads(capsys.readouterr().out.strip().splitlines()[-1])


@pytest.fixture
def protocol(tmp_path, capsys, monkeypatch):
    """The walkthrough's dataset and protocol in a new workspace, made with the Python side of `synaptext data`."""
    ws, eeg = tmp_path / "ws", tmp_path / "eeg"
    code, doc = _datacard(capsys, "example", "eeg-classes", eeg, "--workspace", ws)
    assert code == 0, doc
    code, doc = _datacard(capsys, "add", eeg, "--workspace", ws, "--modality", "eeg", "--task", "classes",
                          "--name", "own-eeg", "--licence", "CC0-1.0", "--access", "public")
    assert code == 0 and doc["written"], doc["lines"]
    code, doc = _datacard(capsys, "protocol-new", "--workspace", ws, "--repo", REPO, "--data", "own-eeg",
                          "--held-out", "run", "--val", "s1/r2", "--test", "s1/r3")
    assert code == 0 and doc["id"] == PROTOCOL, doc["lines"]
    for k in [k for k in os.environ if k.startswith(("SYNAPTEXT_", "BENCH_"))]:  # synaptext-rename: keep
        monkeypatch.delenv(k)
    monkeypatch.setenv("SYNAPTEXT_ROOT", str(ws))
    return ws


def test_to_audit_writes_one_epoch_per_item_and_a_spec_held_out_by_run(protocol, tmp_path, capsys):
    out = tmp_path / "spec"
    assert to_audit.main([PROTOCOL, str(out), "--peripheral", "3"]) == 0
    capsys.readouterr()
    d = np.load(out / "data.npz", allow_pickle=False)
    # 2 participants x 3 runs x 16 one-second items at 250 Hz, 3 EEG channels and 1 EOG (synaptext/examples)
    assert d["X"].shape == (96, 4, 250) and d["X"].dtype == np.float32
    assert sorted(np.bincount(d["y"]).tolist()) == [48, 48]
    assert len(set(d["run"].tolist())) == 6 and len(set(d["participant"].tolist())) == 2
    assert all(r.count("/") == 2 and r.startswith(p) for r, p in zip(d["run"].tolist(), d["participant"].tolist()))
    assert len(set(d["item"].tolist())) == 96
    assert json.loads((out / "classes.json").read_text()) == {"a": 0, "b": 1}
    spec = tomllib.loads((out / "spec.toml").read_text())
    assert (spec["label"], spec["task"], spec["held_out_unit"]) == (LABEL, "classification", "run")
    assert spec["groups"] == {"participant": "participant", "session": "session", "run": "run"}
    assert spec["model"]["entry"] == "synaptext.audit_models:riemann_lr" and spec["model"]["peripheral"] == [3]
    assert Path(spec["model"]["data"]).is_absolute() and Path(spec["model"]["data"]) == (out / "data.npz").resolve()
    # class a carries the 10 Hz rhythm on the EEG channels only: its EEG power is higher, its EOG power is not
    pw = (d["X"] ** 2).mean(axis=2)
    a, b = d["y"] == 0, d["y"] == 1
    assert pw[a, :3].mean() > 1.5 * pw[b, :3].mean() and abs(pw[a, 3].mean() - pw[b, 3].mean()) < 0.3


def test_to_audit_names_a_decoder_file_by_its_absolute_path(protocol, tmp_path, monkeypatch):
    """The audit reads a relative entry from the spec's folder, where docs/bring-your-data.md's my_decoder.py is not."""
    from synaptext import audit as A
    monkeypatch.chdir(tmp_path)
    Path("my_decoder.py").write_text("def fit_predict(X_train, y_train, X_test, *, seed=0):\n    return y_train[:1]\n")
    assert to_audit.main([PROTOCOL, "spec", "--entry", "my_decoder.py:fit_predict"]) == 0
    entry = A.load_spec(tmp_path / "spec" / "spec.toml")["model"]["entry"]
    assert entry == f"{(tmp_path / 'my_decoder.py').resolve()}:fit_predict"


def test_to_audit_refuses_what_it_cannot_read(protocol, tmp_path):
    with pytest.raises(SystemExit, match="the recordings have 4 channels"):
        to_audit.main([PROTOCOL, str(tmp_path / "a"), "--peripheral", "4"])
    with pytest.raises(SystemExit, match="local:nope@1"):
        to_audit.main(["local:nope@1", str(tmp_path / "b")])
    assert not (tmp_path / "a").exists() and not (tmp_path / "b").exists(), "nothing is written on a refusal"


def _workspace(tmp_path):
    """A new HOME, and a workspace whose core env is this interpreter's."""
    home, root = tmp_path / "home", tmp_path / "ws"
    home.mkdir()
    (root / "envs").mkdir(parents=True)
    (root / "envs" / "core").symlink_to(Path(sys.prefix), target_is_directory=True)
    assert (root / "envs" / "core" / "bin" / "python").exists(), sys.prefix
    return home, root


def test_the_block_runs_as_written(tmp_path):
    exe = os.environ.get("SYNAPTEXT_BIN")
    if not (exe and Path(exe).is_file()):
        pytest.skip("SYNAPTEXT_BIN is not set to the built synaptext (scripts/azure/pytest.sh sets it)")
    home, root = _workspace(tmp_path)
    # a new user's shell has none of the job's workspace variables (tests/test_first_run.py)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("SYNAPTEXT_", "BENCH_"))}  # synaptext-rename: keep
    for k in ("PYTHONPATH", "VIRTUAL_ENV"):
        env.pop(k, None)
    bindir = tmp_path / "bin"
    bindir.mkdir()
    (bindir / "synaptext").symlink_to(Path(exe).resolve())
    env.update(HOME=str(home), SYNAPTEXT_ROOT=str(root), SYNAPTEXT_REPO=str(REPO),
               PATH=os.pathsep.join([str(bindir), env.get("PATH", "/usr/bin:/bin")]))
    t0 = time.monotonic()
    r = subprocess.run(["bash", "-c", "set -euo pipefail; set -x\n" + block()], cwd=REPO, env=env,
                       capture_output=True, text=True, timeout=LIMIT_S)
    took = time.monotonic() - t0
    print(r.stdout[-6000:], r.stderr[-6000:], sep="\n")
    assert r.returncode == 0, f"the block exited {r.returncode} after {took:.0f} s"
    print(f"bring your data: the block took {took:.0f} s")

    own = home / "own-data"
    recs = list((own / "audit" / LABEL).glob("*.json"))
    assert len(recs) == 1, recs
    rec = json.loads(recs[0].read_text())
    assert rec["verdict"] == "pass" and rec["mode"] == "model" and rec["held_out_unit"] == "run", rec["checks"]
    ran = {c["id"] for c in rec["checks"] if c.get("status") != "skipped"}
    assert {"split_leakage", "permutation_null", "control_noise", "control_zero",
            "control_peripheral_only"} <= ran, sorted(ran)
    # the planted rhythm is in the EEG channels: the real input beats every control
    real = rec["summary"]["real"]["value"]
    for c in ("noise", "zero", "peripheral_only"):
        assert real > rec["summary"]["controls"][c]["value"], (c, rec["summary"])

    sub = own / "submission" / "audit" / LABEL
    m = tomllib.loads((sub / "submission.toml").read_text())
    assert (m["kind"], m["family"], m["slug"], m["tier"], m["licence"]) == \
        ("audit", "audit", LABEL, "submitted", "CC-BY-4.0")
    assert {"submission.toml", "record.json", "CHECKLIST.md", "SHA256SUMS"} <= {p.name for p in sub.iterdir()}
    packed = (sub / "record.json").read_text()
    assert str(home) not in packed and str(root) not in packed, "submit cuts local paths to file names"
    assert not (REPO / "results" / "submissions" / "audit" / LABEL).exists(), "the walkthrough writes nothing into the checkout"
