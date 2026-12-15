"""docs/research.md's "Your first dev run" block, run as written.

The block between `<!-- first-run:start` and `<!-- first-run:end -->` is read from docs/research.md and run with bash
under `set -euo pipefail`, from the checkout, in a new HOME and a new workspace, so the page and the run cannot drift
apart. The end-to-end test needs the built CLI: `SYNAPTEXT_BIN` names it (scripts/azure/pytest.sh sets it after
building `synaptext`); without it, the test skips. The workspace's core env is this interpreter's env, linked in.
The static checks always run.
"""
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
CONFIG = "linear_eeg_example_local-first-eeg-run-1"
RUN = "strong-l2"
LIMIT_S = 600  # the page says "a few minutes"; a node with other heads running may be slower
PAGE = "docs/research.md"


def block():
    text = (REPO / PAGE).read_text(encoding="utf-8")
    m = re.search(r"^<!-- first-run:start[^\n]*\n```bash\n(.*?)\n```\n<!-- first-run:end -->$", text, re.S | re.M)
    assert m, f"{PAGE} has no first-run block (```bash between the first-run markers)"
    return m.group(1)


def commands():
    """The block's commands, comments cut."""
    return [re.sub(r"\s+#.*$", "", line).strip() for line in block().splitlines() if line.strip()]


def test_the_block_runs_the_whole_loop_on_the_example_card():
    cmds = commands()
    synaptext = [c.split()[1] for c in cmds if c.startswith("synaptext ")]
    assert synaptext == ["data", "data", "protocol", "dev", "dev", "train", "train", "compare", "dev", "test", "test",
                         "compare"], cmds
    joined = "\n".join(cmds)
    assert "--from linear_eeg_example --protocol local:first-eeg-run@1" in joined
    # the config path is the one `synaptext dev new` writes: <method>_<protocol, ':' and '@' made '-'>.toml
    assert f"C=~/first-run/project/configs/{CONFIG}.toml" in cmds
    assert joined.count(f"~/first-run/project/records/{CONFIG}/{RUN} --split") == 2
    assert "--gpu" not in joined, "the example card runs on CPU"
    # the knob the variant changes is the card's
    card = (REPO / "pipeline" / "zoo" / "linear_eeg_example" / "method.toml").read_text()
    assert re.search(r'^c = \["--c", 1\.0\]', card, re.M) and "c = 0.01" in joined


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
    # a new user's shell has none of the job's workspace variables; the CLI still reads BENCH_* as SYNAPTEXT_* when
    # that is unset (crates/bench-cli/src/env.rs), so those go too
    env = {k: v for k, v in os.environ.items() if not k.startswith(("SYNAPTEXT_", "BENCH_"))}  # synaptext-rename: keep
    for k in ("PYTHONPATH", "VIRTUAL_ENV"):
        env.pop(k, None)
    # the binary is named synaptext in the PATH the block sees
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
    print(f"first run: the block took {took:.0f} s")

    project = home / "first-run" / "project"
    for split in ("val", "test"):
        rec = json.loads((project / "records" / CONFIG / RUN / split / "record.json").read_text())
        assert rec["guards"]["ok"] is True and rec["family"] == "example", rec["guards"]
        assert rec["lineage"]["kind"] == "variant" and rec["lineage"]["knobs"]["c"] == 0.01
        assert set(rec["summary"]) == {"cls_eeg", "cls_noise", "cls_shuffled"}
        # the planted rhythm is in the signal, not in what the controls leave
        s = {c: rec["summary"][c]["bal_acc.macro@1"]["mean"] for c in rec["summary"]}
        assert s["cls_eeg"] > max(s["cls_noise"], s["cls_shuffled"]), s
    anchors = list((root / "runs" / "_dev" / "_anchors").glob("linear_eeg_example_*/anchor/test/record.json"))
    assert len(anchors) == 1, anchors
    assert json.loads(anchors[0].read_text())["lineage"]["kind"] == "anchor"
    # both comparisons ran under the protocol's rule and gave an outcome (compare exits 0 on any valid one)
    outcomes = re.findall(r"^outcome +(.+)$", r.stdout + "\n" + r.stderr, re.M)
    assert len(outcomes) == 2 and "inconclusive" not in outcomes and "invalid" not in outcomes, outcomes
    assert not (REPO / "results" / "example").exists(), "an example card never writes to results/"


def _datacard(capsys, *argv):
    from synaptext.datacard.__main__ import main
    code = main([str(a) for a in argv])
    return code, json.loads(capsys.readouterr().out.strip().splitlines()[-1])


def test_the_example_dataset_adds_and_splits_by_run(tmp_path, capsys):
    ws, eeg = tmp_path / "ws", tmp_path / "eeg"
    code, doc = _datacard(capsys, "example", "eeg-classes", eeg, "--workspace", ws)
    assert code == 0 and (doc["recordings"], doc["items"]) == (6, 96), doc
    assert "never real recordings" in doc["lines"][0]
    code, doc = _datacard(capsys, "example", "eeg-classes", eeg, "--workspace", ws)
    assert code == 1 and "not empty" in doc["error"], "it never writes over a directory"
    code, doc = _datacard(capsys, "add", eeg, "--workspace", ws, "--modality", "eeg", "--task", "classes",
                          "--name", "first-eeg", "--licence", "CC0-1.0", "--access", "public")
    assert code == 0 and doc["written"], doc["lines"]
    code, doc = _datacard(capsys, "protocol-new", "--workspace", ws, "--repo", REPO, "--data", "first-eeg",
                          "--held-out", "run", "--val", "s1/r2", "--test", "s1/r3")
    assert code == 0 and doc["written"] and doc["id"] == "local:first-eeg-run@1", doc["lines"]
    assert doc["template"] == "classes@1" and doc["counts"]["by_role"] == {"train": 32, "val": 32, "test": 32}
