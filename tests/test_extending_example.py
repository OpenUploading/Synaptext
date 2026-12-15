"""The worked example of docs/extending.md (examples/extending/): its run module writes the record that is committed
beside it, and that record compares with its targets.csv row as `synaptext report` reads it.

crates/bench-cli/tests/extending_example.rs runs `synaptext check` and `synaptext report` on the same files.
"""
import importlib.util
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
EX = REPO / "examples" / "extending"
RUNNER = EX / "families" / "example_family" / "run_example.py"
RECORDS = EX / "results" / "example_family" / "nearest_centroid"
VOLATILE = {"bench_commit", "written_utc", "environment"}  # differ by machine and time, by design


def close(a, b) -> bool:
    """Equal, with floats compared to 1e-12 relative, through dicts and lists."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(close(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(close(x, y) for x, y in zip(a, b))
    if isinstance(a, float) or isinstance(b, float):
        return a == pytest.approx(b, rel=1e-12)
    return a == b


def load_runner():
    spec = importlib.util.spec_from_file_location("synaptext_example_run", RUNNER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def committed():
    recs = sorted(p for p in RECORDS.glob("*.json"))
    assert len(recs) == 1, f"expected one committed example record in {RECORDS}, found {len(recs)}"
    return recs[0], json.loads(recs[0].read_text())


def test_the_run_module_writes_the_committed_record(tmp_path):
    runner = load_runner()
    recs = sorted(RECORDS.glob("*.json"))
    run_id = recs[0].stem if recs else "20261211T000000Z-example"
    out = runner.main(["--out", str(tmp_path), "--run-id", run_id])
    assert out == tmp_path / "example_family" / "nearest_centroid" / f"{run_id}.json"
    new = json.loads(out.read_text())
    if not recs:
        pytest.fail("no committed example record; the run module wrote:\n" + out.read_text())
    _, old = committed()
    assert set(new) == set(old), out.read_text()
    for k in sorted(set(new) - VOLATILE):
        assert close(new[k], old[k]), (k, out.read_text())


def test_the_committed_record_is_measured_and_within_its_tolerance():
    _, rec = committed()
    (row,) = rec["comparison"]
    assert row["target_id"] == "example-nc-accuracy"
    assert row["measured"] == round(rec["summary"]["all"]["accuracy"], 4)
    assert row["gap_points"] == round(100 * (rec["summary"]["all"]["accuracy"] - row["published"]), 2)
    assert row["tolerance_points"] == 2.0 and row["meets_criterion"] is True
