"""The example card's driver (synaptext/examples/linear_eeg.py; pipeline/zoo/linear_eeg_example): its stages end to end on a
small synthetic EEG set with a planted class signal, in the core env.

The data are generated here (never real recordings): class "a" items carry a 10 Hz rhythm, class "b" items do not.
The record must hold the real cell well above chance and both controls near it, with the guards passing.
"""
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from synaptext.examples import linear_eeg as L

HZ = 250.0
PARTS = ("p01", "p02")
ROLE_OF_RUN = {"r1": "train", "r2": "val", "r3": "test"}
ITEMS = 16  # per run


def make_spec(root):
    """A view spec as `python -m synaptext.datacard view-spec` writes it: 2 participants x 3 runs, one role each."""
    rng = np.random.default_rng(7)
    recs = []
    for p in PARTS:
        for run, role in ROLE_OF_RUN.items():
            n = int(HZ * (ITEMS + 1))
            x = rng.standard_normal((4, n)).astype("float32")
            items = []
            t = np.arange(int(HZ)) / HZ
            for i in range(ITEMS):
                label = "a" if (i + (run == "r2")) % 2 == 0 else "b"
                a = int(HZ * (0.5 + i))
                if label == "a":
                    x[:3, a:a + int(HZ)] += 2.0 * np.sin(2 * np.pi * 10 * t)
                items.append({"id": f"{p}-{run}-{i:02d}", "onset_s": 0.5 + i, "duration_s": 1.0, "label": label})
            path = root / "raw" / f"{p}_s1_{run}.npy"
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, x)
            recs.append({"participant": p, "session": "s1", "run": run, "path": str(path), "format": "npy",
                         "sampling_hz": HZ, "n_channels": 4, "role": role, "items": items})
    spec = {"schema": "test", "dataset": "local:synth", "dataset_sha256": "d" * 64, "modality": "eeg",
            "task": "classes", "protocol": "local:synth-run@1", "recordings": recs}
    spec["spec_sha256"] = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    (root / "spec.json").write_text(json.dumps(spec))
    return spec


def resolved(root, view_stage, knobs=None):
    """A resolved config as `synaptext dev setup` / `train` write it, with the setup stage's view."""
    return {
        "schema": L.RESOLVED_SCHEMA, "kind": "anchor", "project": "demo", "config": "anchor", "smoke": False,
        "method": {"id": L.METHOD, "family": L.FAMILY, "upstream": "synaptext@0000000", "upstream_tree": "0" * 64,
                   "env": {"name": "core", "lock": "pyproject.toml", "lock_sha256": "1" * 64},
                   "controls": {"noise": "example_gauss@1", "shuffled": "example_derange@1"},
                   "data": {"view_builder": "synaptext.examples.linear_eeg:epochs", "view_builder_version": 1,
                            "manifest_builder": "synaptext.examples.linear_eeg:manifest"}},
        "protocol": {"id": "local:synth-run@1", "sha256": "2" * 64, "held_out_unit": "run", "scope": "local",
                     "dataset_sha256": {"local:synth": "d" * 64},
                     "metrics": {"headline": L.BAL, "primary": [L.BAL], "report": []},
                     **({k: view_stage[k] for k in ("view", "view_map_sha256", "manifest", "manifest_sha256")}
                        if view_stage else {})},
        "knobs": knobs or {"c": 1.0, "max_iter": 1000}, "changed_knobs": {}, "replace": {}, "seeds": [0, 1, 2],
        "code": {"commit": "0" * 64}, "anchor_key": "linear_eeg_example_local_synth-run_1_abc", "compare_sha256": None,
    }


def write(path, obj):
    path.write_text(json.dumps(obj))
    return path


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setenv("SYNAPTEXT_RUNS", str(tmp_path / "runs"))
    make_spec(tmp_path)
    setup = tmp_path / "views"
    L.main(["setup", "--resolved", str(write(tmp_path / "r0.json", resolved(tmp_path, None))),
            "--raw", str(setup), "--spec", str(tmp_path / "spec.json")])
    stage = json.loads((setup / "stage.json").read_text())
    R = write(tmp_path / "resolved.json", resolved(tmp_path, stage))
    return tmp_path, stage, R


def test_setup_attests_every_item_in_its_role(run):
    root, stage, _ = run
    assert stage["attest"] == {"ok": True, "items": 96, "roles_differ": []}
    assert stage["counts"]["by_role"] == {"train": 32, "val": 32, "test": 32}
    man = json.loads(Path(stage["manifest"]).read_text())
    assert {u["role"] for u in man["units"] if u["run"] == "r3"} == {"test"}
    assert all("label" not in u for u in man["units"]), "the manifest carries label hashes, never labels"
    # the same directory refuses the view of another spec
    spec = json.loads((root / "spec.json").read_text())
    spec["spec_sha256"] = "other"
    with pytest.raises(SystemExit, match="holds another view"):
        L.epochs(spec, Path(stage["view"]))


def test_train_test_record_scores_the_real_input_above_its_controls(run):
    root, _, R = run
    raw, records = root / "raw_run", root / "records"
    common = ["--resolved", str(R), "--raw", str(raw)]
    L.main(["prepare", *common])
    with pytest.raises(SystemExit, match="no finished training"):
        L.main(["test", *common, "--seed", "0"])
    for s in (0, 1, 2):
        L.main(["train", *common, "--seed", str(s)])
        L.main(["test", *common, "--seed", str(s)])
    for split in ("val", "test"):
        L.main(["record", *common, "--records", str(records), "--run-id", "anchor-1", "--split", split])
        rec = json.loads((records / split / "record.json").read_text())
        assert rec["guards"]["ok"] is True and rec["guards"]["failed"] == []
        assert rec["kind"] == "dev" and rec["family"] == "example" and rec["method_env"]["gpu"] is None
        assert "not a published method" in rec["example"]
        assert "host" not in rec, "dev records name no machine"
        s = rec["summary"]
        assert s["cls_eeg"][L.BAL]["mean"] > 0.9, s
        for c in ("cls_noise", "cls_shuffled"):
            assert s[c][L.BAL]["mean"] < 0.8, (c, s)
        with gzip.open(records / split / "units.jsonl.gz", "rt") as f:
            rows = [json.loads(line) for line in f]
        assert len(rows) == 3 * 3 * 32 and {r["cell"] for r in rows} == set(L.CELLS)


def test_the_seed_fixes_the_fit_and_the_controls(run):
    root, _, R = run
    raw = root / "raw_run"
    common = ["--resolved", str(R), "--raw", str(raw)]
    L.main(["prepare", *common])
    L.main(["train", *common, "--seed", "0"])
    first = (raw / "s0" / "val" / "units.jsonl").read_text()
    (raw / "s0" / "val" / "units.jsonl").unlink()
    (raw / "s0" / "train.done").unlink()
    L.main(["train", *common, "--seed", "0"])
    assert (raw / "s0" / "val" / "units.jsonl").read_text() == first


def test_the_controls_keep_shape_and_never_return_an_item_itself():
    xs = [np.full((2, 50), float(i), dtype="float32") for i in range(6)]
    meta = {"seed": 3, "index": list(range(6)), "participant": ["a", "a", "a", "b", "b", "c"]}
    out = L.derange_epochs(xs, meta)
    assert [o.shape for o in out] == [x.shape for x in xs]
    moved = [int(o[0, 0]) for o in out]
    assert all(m != i for i, m in enumerate(moved[:5])) and moved[5] == 5, moved  # c has one item: kept
    assert {moved[i] for i in range(3)} == {0, 1, 2} and {moved[3], moved[4]} == {3, 4}, "within participant"
    g = L.gauss_epochs(xs, meta)
    assert [o.shape for o in g] == [x.shape for x in xs] and all(o.dtype == np.float32 for o in g)
    assert np.array_equal(g[0], L.gauss_epochs(xs, meta)[0])


def test_the_driver_refuses_what_it_cannot_run(run, tmp_path):
    root, stage, _ = run
    R = resolved(root, stage)
    for change, want in [
        (lambda r: r["method"].update(id="other"), "is not linear_eeg_example"),
        (lambda r: r.update(knobs={"c": 1.0}), "knobs must be exactly"),
        (lambda r: r["protocol"]["metrics"].update(primary=["wer.jiwer@1"]), "scores bal_acc.macro@1 only"),
        (lambda r: r.update(replace={"a.b": "c:d"}), "no replaceable symbols"),
        (lambda r: r["method"]["controls"].update(noise="zero@1"), "control noise"),
    ]:
        bad = json.loads(json.dumps(R))
        change(bad)
        with pytest.raises(SystemExit, match=want):
            L.load_resolved(write(tmp_path / "bad.json", bad))
    spec = json.loads((root / "spec.json").read_text())
    for k, v, want in [("modality", "meg", "reads EEG datasets"), ("task", "words", "reads EEG datasets")]:
        with pytest.raises(SystemExit, match=want):
            L.epochs({**spec, k: v}, tmp_path / "v2")
    spec["recordings"][0]["items"][0]["duration_s"] = None
    with pytest.raises(SystemExit, match="no duration"):
        L.epochs(spec, tmp_path / "v3")
