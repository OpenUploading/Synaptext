"""Input controls of E4.1, E4.2, E4.4 and E4.6: the driver's restore, gate and record, the LibriBrain
loader wrapper, bm_launch's eval-control arguments, the recording-order recovery of E4.6 and the pipelines.
Pure Python (the core env has no torch);
the transforms themselves are checked on the node by `input_controls.py --check` in each family's env."""
import ast
import json
import sys
from pathlib import Path

import numpy as np
import pytest

try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11
    import tomli as tomllib

from families.listening_meg import input_controls as ic
from families.listening_meg import libribrain_control_eval as lce
from families.listening_meg import run_input_controls as ric

REPO = Path(__file__).resolve().parents[1]
FAM = REPO / "families" / "listening_meg"


@pytest.fixture
def roots(tmp_path, monkeypatch):
    results, runs = tmp_path / "results", tmp_path / "runs"
    monkeypatch.setattr(ric, "results_root", lambda: results)
    monkeypatch.setattr(ric, "runs_root", lambda: runs)
    orig = ric.write_record
    monkeypatch.setattr(ric, "write_record", lambda *a, **k: orig(*a, root=results, **k))
    return results, runs


def bm_record(results: Path, experiment="E4.4", ref="R1", seeds=(2036, 2037)):
    per = {str(s): {"top1": 0.40 + s / 1e5, "top5": 0.6, "top10": 0.70, "n_test_samples": 100, "n_candidates": 50,
                    "null": {"n_perm": 1000, "top1": {"null_mean": 0.02}, "top10": {"null_mean": 0.2}}}
           for s in seeds}
    rec = {"seeds": list(seeds), "split_units": ["segment"], "upstream": {"brainmagick": "x@y"},
           "summary": {"all": {"top1": 0.4, "top10": 0.7}, "per_seed": per}}
    p = results / "listening_meg" / ric.EXPERIMENTS[experiment]["method"] / f"{ref}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rec))
    return rec


def lb_record(results: Path, ref="R2", seeds=(0, 1)):
    per = {str(s): {"f1_micro": 0.12, "n_test_windows": 8,
                    "circular_null": {"metric": "f1_micro", "n": 1000, "mean": 0.05}} for s in seeds}
    rec = {"seeds": list(seeds), "summary": {"all": {"f1_micro": 0.12}, "per_seed": per}}
    p = results / "listening_meg" / "libribrain_phoneme" / f"{ref}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rec))
    return rec


def test_the_real_input_comes_first_and_every_control_is_defined():
    assert ic.CONTROLS[0] == "real"
    assert set(ic.CONTROLS) == set(ic.DEFINITIONS) == set(ic.SEED_OFFSET)
    assert len(set(ic.SEED_OFFSET.values())) == len(ic.CONTROLS)
    with pytest.raises(ValueError):
        ic.make("shuffled", 0)   # across-window shuffling equals the records' null and is not a control here


def test_input_controls_stays_python_38_compatible():
    text = (FAM / "input_controls.py").read_text()
    assert "from __future__" not in text and " | None" not in text and "list[" not in text
    ast.parse(text, feature_version=(3, 8))


def test_controlled_loader_replaces_the_input_only():
    loader = [(np.array([1, 2]), np.array([0, 1]), "meta"), (np.array([3]), np.array([1]), "meta")]
    out = list(lce.ControlledLoader(loader, lambda x: x * 10))
    assert [b[0].tolist() for b in out] == [[10, 20], [30]]
    assert [b[1].tolist() for b in out] == [[0, 1], [1]] and all(b[2] == "meta" for b in out)


def test_the_seed_config_reads_this_nodes_tree():
    cfg = {"data": {"datasets": {"train": [{"libribrain_phoneme": {"data_path": "/old"}}],
                                 "test": [{"libribrain_phoneme": {"data_path": "/old", "tmax": 0.5}}]}}}
    out = lce.set_data_path(cfg, "/new")
    assert out["data"]["datasets"]["test"][0]["libribrain_phoneme"] == {"data_path": "/new", "tmax": 0.5}
    assert out["data"]["datasets"]["train"][0]["libribrain_phoneme"]["data_path"] == "/new"


def test_the_gate_passes_the_same_value_and_stops_another(roots):
    want = {"top1": 0.40, "top10": 0.70, "n_test_samples": 100, "n_candidates": 50}
    ok = ric.gate("E4.4", {**want, "top1": 0.4015}, want)
    assert ok["gate"] == ric.GATE and ok["metric_diffs"]["top1"] == pytest.approx(0.0015)
    with pytest.raises(SystemExit, match="outside the gate"):
        ric.gate("E4.4", {**want, "top10": 0.703}, want)
    with pytest.raises(SystemExit, match="another test set"):
        ric.gate("E4.4", {**want, "n_candidates": 49}, want)
    with pytest.raises(SystemExit, match="outside the gate"):
        ric.gate("E4.2", {"f1_micro": float("nan"), "n_test_windows": 8}, {"f1_micro": 0.12, "n_test_windows": 8})
    ric.gate("E4.1", {"f1_speech": 0.9, "n_test_windows": 8}, {"f1_speech": 0.9, "n_test_windows": 8})
    with pytest.raises(SystemExit, match="another test set"):
        ric.same_test_set("E4.6", {"n_test_samples": 99, "n_candidates": 50}, want)


def test_restore_copies_what_the_evaluation_reads_to_the_same_paths(roots, tmp_path):
    results, runs = roots
    bm_record(results)
    state = tmp_path / "state"
    for s in (2036, 2037):
        d = state / "runs" / "listening_meg" / "brainmagick_gwilliams" / "R1" / f"seed{s}"
        (d / "dora" / "xps" / f"sig{s}").mkdir(parents=True)
        (d / "dora" / "xps" / f"sig{s}" / "checkpoint.th").write_text("w")
        (d / "dora" / "eval").mkdir()
        (d / "train.json").write_text(json.dumps({"sig": f"sig{s}"}))
        (d / "result.json").write_text("{}")
    ric.restore("E4.4", "R1", state)
    for s in (2036, 2037):
        d = runs / "listening_meg" / "brainmagick_gwilliams" / "R1" / f"seed{s}"
        assert (d / "dora" / "xps" / f"sig{s}" / "checkpoint.th").read_text() == "w"
        assert not (d / "dora" / "eval").exists()   # the measured evaluation is not needed, and not copied
    (state / "runs" / "listening_meg" / "brainmagick_gwilliams" / "R1" / "seed2037" / "dora" / "xps" / "sig2037"
     / "checkpoint.th").unlink()
    (runs / "listening_meg" / "brainmagick_gwilliams" / "R1" / "seed2037" / "dora" / "xps" / "sig2037"
     / "checkpoint.th").unlink()
    with pytest.raises(SystemExit, match="checkpoint.th"):
        ric.restore("E4.4", "R1", state)


def test_restore_of_a_libribrain_seed_takes_the_checkpoint_its_log_names(roots, tmp_path):
    # A job's state keeps every best checkpoint a seed wrote (the sync only copies): the log picks the tested one.
    results, runs = roots
    lb_record(results)
    state = tmp_path / "state"
    tested = "best-val_bal_acc-r-epoch=07-val_f1_macro=0.0310.ckpt"
    for s in (0, 1):
        d = state / "runs" / "listening_meg" / "libribrain_phoneme" / "R2" / f"seed{s}"
        (d / "checkpoints").mkdir(parents=True)
        (d / "results" / "test-best-x").mkdir(parents=True)
        for name in ("best-val_bal_acc-r-epoch=02-val_f1_macro=0.0290.ckpt", tested, "last.ckpt"):
            (d / "checkpoints" / name).write_text(name)
        (d / "log").write_text(f"Epoch 7 ...\nDebug message: loading:  /tmp/bench/runs/x/seed{s}/checkpoints/{tested}\n"
                               "LOGGED BEST RESULTS in  3  seconds\n")
        for f in ("config.yaml", "train.json"):
            (d / f).write_text("{}")
    ric.restore("E4.2", "R2", state)
    d = runs / "listening_meg" / "libribrain_phoneme" / "R2" / "seed1"
    assert ric.best_checkpoint(d).name == tested
    assert sorted(p.name for p in (d / "checkpoints").iterdir()) == [tested]   # only the tested one is copied
    (d / "log").write_text("Debug message: loading: /a/best-1.ckpt\nDebug message: loading: /a/best-2.ckpt\n")
    with pytest.raises(SystemExit, match="expected one 'Debug message"):
        ric.best_checkpoint(d)
    (d / "log").write_text("no such line\n")
    with pytest.raises(SystemExit, match="expected one 'Debug message"):
        ric.best_checkpoint(d)
    (d / "log").write_text("Debug message: loading:  /a/best-gone.ckpt\n")
    with pytest.raises(SystemExit, match="not in checkpoints"):
        ric.best_checkpoint(d)


def test_libribrain_metrics_match_the_measured_run_modules():
    y, p = np.array([1, 1, 0, 1, 0]), np.array([1, 0, 0, 1, 1])
    m = ric.libribrain_metrics("speech", y, p)
    assert m["f1_speech"] == pytest.approx(2 * 2 / (2 * 2 + 1 + 1)) and m["f1_micro"] == pytest.approx(0.6)
    assert m["n_test_windows"] == 5 and "f1_speech" not in ric.libribrain_metrics("phoneme", y, p)


def write_results(runs, experiment, run, seeds, values):
    for s in seeds:
        for c in ic.CONTROLS:
            d = runs / "listening_meg" / ric.controls_method(experiment) / run / f"seed{s}" / c
            d.mkdir(parents=True)
            d.joinpath("result.json").write_text(json.dumps({"result": values(s, c), "secs": 3, "gpu": {"card": 0}}))


def test_the_record_holds_our_controls_and_the_null_and_no_published_value(roots):
    results, runs = roots
    bm_record(results)
    vals = {"real": 0.40, "noise": 0.001, "zero": 0.0007, "time_shuffle": 0.002}
    write_results(runs, "E4.4", "C1", (2036, 2037),
                  lambda s, c: {"top1": vals[c] + s / 1e6, "top10": 10 * vals[c], "n_test_samples": 100,
                                "n_candidates": 50})
    out = ric.aggregate("E4.4", "R1", "C1")
    assert out == results / "listening_meg" / "brainmagick_gwilliams_input_controls" / "C1.json"
    rec = json.loads(out.read_text())
    s = rec["summary"]
    assert rec["experiment"] == "E4.4" and rec["reference_record"].endswith("brainmagick_gwilliams/R1.json")
    assert s["noise"]["top1"] == pytest.approx(0.001 + 2036.5e-6) and s["noise"]["top1_seed_sd"] > 0
    assert s["shuffled_pairing"]["2036"]["top1"] == 0.02 and set(rec["controls"]) == set(ic.CONTROLS)
    text = out.read_text().lower()
    for word in ("published", "tolerance", "reproduc", "gap_points"):
        assert word not in text


def test_the_aggregate_waits_for_every_control(roots):
    results, runs = roots
    lb_record(results)
    write_results(runs, "E4.2", "C2", (0,), lambda s, c: {"f1_micro": 0.1, "n_test_windows": 8})
    with pytest.raises(SystemExit, match="seed 1: real is not evaluated"):
        ric.aggregate("E4.2", "R2", "C2")
    write_results(runs, "E4.2", "C2", (1,), lambda s, c: {"f1_micro": 0.1, "n_test_windows": 8})
    rec = json.loads(ric.aggregate("E4.2", "R2", "C2").read_text())
    assert rec["summary"]["shuffled_pairing"]["0"] == {"what": rec["summary"]["shuffled_pairing"]["0"]["what"],
                                                       "n_perm": 1000, "f1_micro": 0.05}


def test_eval_control_takes_a_signature_a_control_and_a_seed():
    sys.path.insert(0, str(FAM))
    try:
        import bm_launch
    finally:
        sys.path.remove(str(FAM))
    with pytest.raises(SystemExit, match="eval-control <sig> <control> <seed>"):
        bm_launch.main(["eval-control", "abc"])
    with pytest.raises(SystemExit, match="eval-control"):
        bm_launch.main(["nonsense"])


@pytest.mark.parametrize("name", ["input_controls_bm", "input_controls_libribrain", "input_controls_e46"])
def test_every_evaluation_stage_names_a_known_experiment_and_its_measured_run(name):
    p = tomllib.loads((REPO / "pipeline" / "pipelines" / f"{name}.toml").read_text())
    evals = [s for s in p["stage"] if "run_input_controls" in " ".join(s.get("command", []))
             and "eval" in s["command"]]
    assert evals and all(s.get("gpu") is True and "{gpu}" in s["command"] for s in evals)
    for s in evals:
        c = s["command"]
        exp, ref = c[c.index("--experiment") + 1], c[c.index("--ref") + 1]
        assert exp in ric.EXPERIMENTS
        if not ref.startswith("{run_id:"):   # E4.1's run is trained in the same pipeline
            assert (REPO / "results" / "listening_meg" / ric.EXPERIMENTS[exp]["method"] / f"{ref}.json").is_file()
        # every seed of the measured run is evaluated
    for exp in {s["command"][s["command"].index("--experiment") + 1] for s in evals}:
        stages = [s for s in evals if exp in s["command"]]
        ref = stages[0]["command"][stages[0]["command"].index("--ref") + 1]
        if not ref.startswith("{run_id:"):
            rec = json.loads((REPO / "results" / "listening_meg" / ric.EXPERIMENTS[exp]["method"]
                              / f"{ref}.json").read_text())
            assert sorted(int(s["command"][s["command"].index("--seed") + 1]) for s in stages) == sorted(rec["seeds"])


def test_a_libribrain_restore_goes_on_without_train_json_and_results(roots, tmp_path, capsys):
    # E4.2's state has no train.json (job dreamy_needle_y8zsmy3vbw); the evaluation does not read it.
    results, runs = roots
    lb_record(results)
    state = tmp_path / "state"
    tested = "best-val_bal_acc-r-epoch=07-val_f1_macro=0.0310.ckpt"
    for s in (0, 1):
        d = state / "runs" / "listening_meg" / "libribrain_phoneme" / "R2" / f"seed{s}"
        (d / "checkpoints").mkdir(parents=True)
        (d / "checkpoints" / tested).write_text("b")
        (d / "log").write_text(f"Debug message: loading:  /x/seed{s}/checkpoints/{tested}\n")
        (d / "config.yaml").write_text("{}")
    ric.restore("E4.2", "R2", state)
    assert "the state has no train.json; not needed" in capsys.readouterr().out
    d = runs / "listening_meg" / "libribrain_phoneme" / "R2" / "seed0"
    assert ric.best_checkpoint(d).name == tested and not (d / "train.json").exists()
    (state / "runs" / "listening_meg" / "libribrain_phoneme" / "R2" / "seed1" / "config.yaml").unlink()
    with pytest.raises(SystemExit, match="config.yaml"):
        ric.restore("E4.2", "R2", state)


def test_experiment_stages_ask_procs_only_of_experiments_that_take_jobs():
    # `synaptext run --procs` rewrites --jobs and refuses an experiment that has none (job dreamy_needle_y8zsmy3vbw).
    exps = {e["id"]: e for e in tomllib.loads((REPO / "pipeline" / "experiments.toml").read_text())["experiment"]}
    for name in ("input_controls_bm", "input_controls_libribrain", "input_controls_e46"):
        path = REPO / "pipeline" / "pipelines" / f"{name}.toml"
        if not path.exists():
            continue
        for s in tomllib.loads(path.read_text())["stage"]:
            if "experiment" in s and "procs" in s:
                assert "--jobs" in exps[s["experiment"]].get("args", []), (name, s["name"])


# ---- E4.6's recording order ------------------------------------------------------------------------------------------
def bm_launch_module():
    sys.path.insert(0, str(FAM))
    try:
        import bm_launch
    finally:
        sys.path.remove(str(FAM))
    return bm_launch


def test_the_order_match_finds_a_permutation_and_refuses_an_unclear_one():
    bl = bm_launch_module()
    # node 0 is training 2, node 1 is training 0, node 2 is training 1
    dist = [[0.9, 0.8, 0.01], [0.02, 0.7, 0.9], [0.8, 0.03, 0.6]]
    m = bl.match_orders(dist)
    assert m["unique"] and m["node_to_training"] == [2, 0, 1] and m["min_second_over_nearest"] == pytest.approx(20)
    json.dumps(m, allow_nan=False)   # no infinity in what goes into a record
    near = [[0.01, 0.015, 0.9], [0.9, 0.01, 0.5], [0.8, 0.6, 0.01]]   # row 0: second nearest within RATIO
    m = bl.match_orders(near)
    assert m["one_to_one"] and not m["clear"] and not m["unique"]
    twice = [[0.01, 0.9, 0.9], [0.02, 0.9, 0.8], [0.9, 0.9, 0.01]]     # rows 0 and 1 both nearest to training 0
    m = bl.match_orders(twice)
    assert not m["one_to_one"] and not m["unique"]
    assert not bl.match_orders([[0.01, 0.9]])["unique"]                  # one node recording, two in the checkpoint
    assert bl.match_orders([[0.0, 0.5], [0.5, 0.0]])["min_second_over_nearest"] is None
    assert bl.match_orders([[0.0, 0.5], [0.5, 0.0]])["unique"]


def test_recording_order_is_listed_by_recording_index():
    bl = bm_launch_module()

    class Brennan2019Recording:
        def __init__(self, uid, index):
            self.subject_uid = self.recording_uid = uid
            self.recording_index, self.subject_index = index, int(uid[1:])
    order = bl.recording_order([Brennan2019Recording("S12", 1), Brennan2019Recording("S03", 0)])
    assert [o["recording_uid"] for o in order] == ["S03", "S12"] and order[0]["study"] == "Brennan2019Recording"


def test_recording_order_takes_a_signature_and_an_output_and_a_refused_match_is_never_used(tmp_path):
    bl = bm_launch_module()
    with pytest.raises(SystemExit, match="recording-order <sig> <out.json>"):
        bl.main(["recording-order", "abc"])
    f = tmp_path / "order.json"
    f.write_text(json.dumps({"unique": False, "node_to_training": [1, 0]}))
    with pytest.raises(SystemExit, match="refused"):
        bl.load_recording_map(str(f))
    f.write_text(json.dumps({"unique": True, "node_to_training": [1, 1]}))
    with pytest.raises(SystemExit, match="not a permutation"):
        bl.load_recording_map(str(f))
    f.write_text(json.dumps({"unique": True, "node_to_training": [1, 2, 0]}))
    assert bl.load_recording_map(str(f)) == [1, 2, 0]


def order_rec(unique=True, n=3):
    return {"sig": "86f0d29f", "checkpoint": "/x/checkpoint.th", "checkpoint_sha256": "ab" * 32,
            "node_order": ["S05", "S01", "S03"][:n], "training_order": ["S01", "S03", "S05"][:n] if unique else None,
            "node_to_training": [2, 0, 1][:n], "nearest": [0.01] * n, "second": [0.5] * n, "one_to_one": unique,
            "clear": unique, "unique": unique, "ratio": 2.0, "min_second_over_nearest": 50.0, "permuted": unique}


def test_only_e46_recovers_its_recording_order():
    assert [e for e, c in ric.EXPERIMENTS.items() if c.get("recover_order")] == ["E4.6"]


def test_a_refused_order_match_stops_the_seed_before_any_evaluation(roots, capsys):
    results, runs = roots
    bm_record(results, "E4.6", "R6", (2036,))
    f = ric.order_file("E4.6", "C6", 2036)
    f.parent.mkdir(parents=True)
    f.write_text(json.dumps(order_rec(unique=False)))
    with pytest.raises(SystemExit, match="not recovered one to one") as e:
        ric.recover_order("E4.6", "R6", "C6", 2036, 0)
    assert "86f0d29f" in str(e.value) and "node_to_training" in str(e.value)   # the refusal says what the match found
    f.write_text(json.dumps(order_rec()))
    assert ric.recover_order("E4.6", "R6", "C6", 2036, 0)["training_order"] == ["S01", "S03", "S05"]
    assert "sha256 " + "ab" * 32 in capsys.readouterr().out


def test_the_e46_record_holds_both_recording_orders_and_the_match(roots):
    results, runs = roots
    bm_record(results, "E4.6", "R6", (2036, 2037))
    write_results(runs, "E4.6", "C6", (2036, 2037),
                  lambda s, c: {"top1": 0.05, "top10": 0.25, "n_test_samples": 100, "n_candidates": 50})
    for s in (2036, 2037):
        ric.order_file("E4.6", "C6", s).parent.mkdir(parents=True)
        ric.order_file("E4.6", "C6", s).write_text(json.dumps(order_rec()))
        (ric.out_dir("E4.6", "C6", s, "real") / "recording_order.eval-control.json").write_text(json.dumps(
            {"cmd": "eval-control", "recordings": [{"index": i, "recording_uid": u}
                                                   for i, u in enumerate(["S05", "S01", "S03"])]}))
    rec = json.loads(ric.aggregate("E4.6", "R6", "C6").read_text())
    o = rec["recording_order"]["2037"]
    assert o["eval"] == ["S05", "S01", "S03"] and o["recovered"]["training_order"] == ["S01", "S03", "S05"]
    assert o["recovered"]["checkpoint_sha256"] == "ab" * 32 and o["recovered"]["node_to_training"] == [2, 0, 1]


def test_the_e44_record_holds_its_evaluation_order_when_logged(roots):
    results, runs = roots
    bm_record(results)
    write_results(runs, "E4.4", "C1", (2036, 2037),
                  lambda s, c: {"top1": 0.4, "top10": 0.7, "n_test_samples": 100, "n_candidates": 50})
    rec = json.loads(ric.aggregate("E4.4", "R1", "C1").read_text())
    assert rec["recording_order"] == {"2036": {"eval": None}, "2037": {"eval": None}}


def test_brainmagick_runs_keep_the_order_they_numbered_the_recordings_in(tmp_path):
    from families.listening_meg import run_brainmagick as rb
    dora = tmp_path / "dora"
    dora.mkdir()
    assert rb.read_order(dora, "train") is None
    (dora / "recording_order.train.json").write_text(json.dumps(
        {"cmd": "train", "recordings": [{"index": 0, "recording_uid": "S03"}, {"index": 1, "recording_uid": "S01"}]}))
    assert rb.read_order(dora, "train") == ["S03", "S01"]
    out = rb.recording_orders({1: {"recording_order": ["S03", "S01"]}, 2: {"recording_order": ["S03", "S01"]}},
                              {1: {"recording_order": ["S03", "S01"]}, 2: {"recording_order": ["S01", "S03"]}})
    assert out["1"]["same"] is True and out["2"]["same"] is False
    assert rb.recording_orders({3: {}}, {3: {}}) == {"3": {"train": None, "eval": None, "same": None}}


def test_bm_launch_stays_python_38_compatible():
    text = (FAM / "bm_launch.py").read_text()
    assert "from __future__" not in text and " | None" not in text and "list[" not in text
    ast.parse(text, feature_version=(3, 8))



# ---- E4.6's repeat diagnostic ---------------------------------------------------------------------------------------
def test_repeats_are_compared_with_each_other_and_with_the_record():
    want = {"top1": 0.0445, "top5": 0.1463, "top10": 0.2309, "n_test_samples": 5885, "n_candidates": 190}
    a = {"top1": 0.0442, "top5": 0.1473, "top10": 0.2284, "n_test_samples": 5885, "n_candidates": 190, "sig": "s"}
    b = {**a, "top10": 0.2306}
    c = ric.compare_repeats([a, b], want)
    assert c["metrics"] == ["top1", "top10", "top5"]
    assert c["run_to_run_max_abs"]["top1"] == 0 and c["run_to_run_max_abs"]["top10"] == pytest.approx(0.0022)
    assert c["run_to_run_reaches_gate"] == ["top10"]
    assert c["vs_record"]["top10"] == pytest.approx([-0.0025, -0.0003])
    assert ric.compare_repeats([a, a], want)["run_to_run_reaches_gate"] == []
    with pytest.raises(SystemExit, match="different test sets"):
        ric.compare_repeats([a, {**a, "n_candidates": 189}], want)


def test_repeat_never_gates_and_writes_no_record(roots, monkeypatch, capsys):
    results, runs = roots
    bm_record(results, experiment="E4.6", ref="R6", seeds=(2038,))
    d = runs / "listening_meg" / "brainmagick_brennan" / "R6" / "seed2038"
    monkeypatch.setattr(ric, "check_restored", lambda *a: None)
    monkeypatch.setattr(ric, "recover_order", lambda *a: {})
    import types
    monkeypatch.setitem(sys.modules, "synaptext.gpu", types.SimpleNamespace(acquire=lambda g: g))
    import synaptext
    monkeypatch.setattr(synaptext, "gpu", sys.modules["synaptext.gpu"], raising=False)
    got = iter([0.30, 0.31])   # far outside the gate: repeat must not stop
    monkeypatch.setattr(ric, "eval_bm", lambda *a: {"top1": 0.1, "top5": 0.2, "top10": next(got),
                                                      "n_test_samples": 100, "n_candidates": 50, "sig": "s"})
    path = ric.repeat("E4.6", "R6", "C", 2038, 0, 2)
    out = json.loads(path.read_text())
    assert out["run_to_run_max_abs"]["top10"] == pytest.approx(0.01) and out["run_to_run_reaches_gate"] == ["top10"]
    assert "reaches the gate 0.002 on: top10" in capsys.readouterr().out
    assert not (results / "listening_meg" / "brainmagick_brennan_input_controls").exists()
    with pytest.raises(SystemExit, match="--times 2 or more"):
        ric.repeat("E4.6", "R6", "C", 2038, 0, 1)


def test_the_repeat_pipeline_evaluates_seeds_of_the_e46_record_twice():
    p = tomllib.loads((REPO / "pipeline" / "pipelines" / "input_controls_e46_repeat.toml").read_text())
    reps = [s for s in p["stage"] if "repeat" in s.get("command", [])]
    assert reps and all(s.get("gpu") is True and "{gpu}" in s["command"] for s in reps)
    rec = json.loads((REPO / "results" / "listening_meg" / "brainmagick_brennan" / "20261210T230736Z-all.json")
                     .read_text())
    for s in reps:
        c = s["command"]
        assert c[c.index("--ref") + 1] == "20261210T230736Z-all" and int(c[c.index("--seed") + 1]) in rec["seeds"]
        assert int(c[c.index("--times") + 1]) >= 2
    assert not any("aggregate" in s.get("command", []) for s in p["stage"])
    step = (FAM / "azure_input_controls_e46.sh").read_text()
    assert "input_controls_e46_repeat.toml" in step and "repeat)" in step
