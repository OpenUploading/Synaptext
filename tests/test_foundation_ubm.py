"""families/foundation: the Universal Brain Model run module's pure parts (no env, no GPU, no data).

run_ubm.py recomputes the metric from each unit's saved predictions, plans the units, counts split leakage and writes
the files `synaptext audit` reads; nb_driver.py runs in envs/foundation_ubm and is only checked for what needs no
NeuralBench (window ids, the input controls when torch is installed).
"""
import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

from families.foundation import run_ubm as ru

REPO = Path(__file__).resolve().parents[1]
EXPERIMENTS = {e["id"]: e for e in tomllib.loads((REPO / "pipeline" / "experiments.toml").read_text())["experiment"]}


def test_labels_take_argmax_of_logits_and_one_hot_rows():
    assert ru.labels(np.array([[0.1, 2.0, 0.3], [5.0, 0.0, 0.0]])).tolist() == [1, 0]
    assert ru.labels(np.eye(3)[[2, 0, 1]]).tolist() == [2, 0, 1]
    assert ru.labels(np.array([3, 1])).tolist() == [3, 1]


def test_balanced_accuracy_is_the_mean_recall_over_classes_present():
    t = np.array([0, 0, 0, 0, 1, 1])
    p = np.array([0, 0, 0, 0, 0, 1])
    assert ru.balanced_accuracy(t, p) == pytest.approx((1.0 + 0.5) / 2)
    assert ru.balanced_accuracy(t, t) == 1.0


def test_pairing_null_keeps_each_groups_labels_and_sits_at_chance():
    rng = np.random.default_rng(0)
    t = rng.integers(0, 4, 2000)
    groups = np.repeat(["a", "b"], 1000)
    null = ru.pairing_null(t, t, groups, 200, np.random.default_rng(1))
    assert null.mean() == pytest.approx(0.25, abs=0.02)
    assert ru.p_value(null, 1.0) == pytest.approx(1 / 201)
    # within-group permutation: a group whose labels are all one class stays perfectly predicted
    t2 = np.r_[np.zeros(50, int), rng.integers(1, 3, 50)]
    g2 = np.repeat(["x", "y"], 50)
    null2 = ru.pairing_null(t2, t2, g2, 50, np.random.default_rng(2))
    assert np.all(null2 >= 1 / 3)


def test_a_participant_key_prior_lifts_the_participant_null_but_not_the_global_one():
    # Each participant presses mostly one key and the model always predicts that key for that participant: the
    # predictions carry the participant's key prior and nothing about single keystrokes.
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(4), 500)
    t = np.where(rng.random(2000) < 0.7, groups, rng.integers(0, 4, 2000))
    p = groups.copy()
    obs = ru.balanced_accuracy(t, p)
    within = ru.pairing_null(t, p, groups, 100, np.random.default_rng(1))
    overall = ru.pairing_null(t, p, np.zeros(2000, int), 100, np.random.default_rng(2))
    assert overall.mean() == pytest.approx(0.25, abs=0.02)
    assert within.mean() == pytest.approx(obs, abs=0.01) and within.mean() > 0.6
    assert ru.p_value(within, obs) > 0.05


def test_unit_jobs_reads_cards_and_commits_of_the_runs_jobs_only(tmp_path):
    def job(d, jid, argv, gpus, commit):
        (d / jid).mkdir(parents=True)
        (d / jid / "job.json").write_text(json.dumps({"id": jid, "argv": argv, "gpus": gpus, "commit": commit}))

    a, b = tmp_path / "a", tmp_path / "b"
    py = ["python", "-m", "families.foundation.run_ubm"]
    job(a, "j1", py + ["--units", "x:main:33", "--resume", "R1"], [0], "c1")
    job(a, "j2", py + ["--units", "y:main:33", "--resume", "R2"], [1], "c1")
    job(b, "j3", py + ["--units", "z:main:34,z:main:35", "--resume", "R1"], [2], "c2")
    job(b, "j4", py + ["--stage", "prepare"], [], "c2")
    out = ru.unit_jobs("R1", [a, b, tmp_path / "missing"])
    assert out == {"x:main:33": {"job": "j1", "gpus": [0], "commit": "c1"},
                   "z:main:34": {"job": "j3", "gpus": [2], "commit": "c2"},
                   "z:main:35": {"job": "j3", "gpus": [2], "commit": "c2"}}


@pytest.mark.parametrize("n", ["91", "93"])
def test_aggregate_pipeline_writes_the_record_again_under_the_runs_id(n):
    first = tomllib.loads((REPO / "pipeline" / "pipelines" / f"ubm_e{n}.toml").read_text())
    again = tomllib.loads((REPO / "pipeline" / "pipelines" / f"ubm_e{n}_aggregate.toml").read_text())
    assert again["run_id"] == first["run_id"]
    (stage,) = again["stage"]
    assert "--aggregate" in stage["command"] and f"{{run_id:R{n}}}" in stage["command"]
    assert "experiment" not in stage, "trains nothing"
    (own,) = [st for st in first["stage"] if "--aggregate" in st.get("command", [])]
    assert stage["command"] == own["command"], "the run's own aggregate stage"


def test_aggregate_step_takes_e93_with_its_method_and_pipeline():
    script = (REPO / "families" / "foundation" / "azure_ubm_aggregate.sh").read_text()
    assert "E9.3) METHOD=ubm_base_eeg_speech" in script and "E9.1) METHOD=ubm_base_eeg_typing" in script
    assert 'pipeline/pipelines/ubm_e${N}_aggregate.toml' in script


def test_each_task_records_its_own_data_licence():
    """E9.3's first record named E9.1's data licence."""
    typing = ru.licences(ru.TASKS[("eeg", "typing")])
    speech = ru.licences(ru.TASKS[("eeg", "speech")])
    assert "SpanishBCBL" in typing["data"] and "CC BY-NC 4.0" in typing["data"]
    assert "NEMAR nm000180" in speech["data"] and speech["data"].startswith("CC BY 4.0")
    assert "SpanishBCBL" not in speech["data"]
    assert typing["weights"] == speech["weights"] and typing["code"] == speech["code"]


def test_units_cover_every_adaptation_and_seed_then_the_controls_once():
    units = ru.plan_units(["lpft_no-agg_attentive", "frozen_mean_linear"], [33, 34, 35],
                          ["participant_heldout", "shuffled_labels"])
    assert len(units) == 8
    assert units[-2:] == [("lpft_no-agg_attentive", "participant_heldout", 33),
                          ("lpft_no-agg_attentive", "shuffled_labels", 33)]
    assert ru.parse_unit("frozen_mean_linear:main:34") == ("frozen_mean_linear", "main", 34)
    for bad in ("frozen_mean_linear:main", "a:sideways:33", "a:main:x"):
        with pytest.raises(SystemExit):
            ru.parse_unit(bad)


@pytest.mark.parametrize("exp", ["E9.1", "E9.2"])
def test_pipeline_units_are_exactly_the_planned_units_of_the_experiment(exp):
    n = exp.replace("E9.", "9")
    pipe = tomllib.loads((REPO / "pipeline" / "pipelines" / f"ubm_e{n}.toml").read_text())
    staged = [s["args"][s["args"].index("--units") + 1] for s in pipe["stage"] if "--units" in s.get("args", [])]
    args = EXPERIMENTS[exp]["args"]
    adaptations = args[args.index("--adaptations") + 1].split(",")
    planned = ru.plan_units(adaptations, list(ru.SEEDS), ["participant_heldout", "shuffled_labels"])
    assert staged == [":".join(map(str, u)) for u in planned]
    assert {s.get("experiment") for s in pipe["stage"]} == {None, exp}
    (rid,) = pipe["run_id"]
    assert rid["name"] == f"R{n}" and rid["file"] == f"e{n}_run_id"
    final = [s for s in pipe["stage"] if s["name"] == f"e{n}"][0]
    assert set(final["needs"]) == {s["name"] for s in pipe["stage"] if s.get("experiment") == exp}
    assert "--aggregate" in final["command"] and f"{{run_id:R{n}}}" in final["command"]
    size = args[args.index("--size") + 1]
    for s in pipe["stage"]:   # the CPU stages run no experiment, so they name the experiment's size themselves
        if "command" in s:
            assert s["command"][s["command"].index("--size") + 1] == size if "--size" in s["command"] else size == "base"
            assert all(f"R{m}" not in " ".join(s["command"]) for m in ("91", "92") if m != n)


def test_checkpoint_specs_pin_a_revision_and_large_is_not_offered():
    for size, (repo, rev, nbytes) in ru.CHECKPOINTS.items():
        assert ru.checkpoint_spec(size) == f"hf://{repo}@{rev}" and len(rev) == 40 and nbytes > 0
    assert "large" not in ru.CHECKPOINTS
    assert ru.method_name("base", "eeg", "typing") in EXPERIMENTS["E9.1"]["methods"]


def test_large_exits_3_before_touching_anything(tmp_path, monkeypatch):
    monkeypatch.setenv("SYNAPTEXT_ROOT", str(tmp_path))
    assert ru.main(["--size", "large"]) == 3
    assert not any(tmp_path.iterdir())


def test_leakage_counts_test_sentences_seen_in_training_without_keeping_text():
    rows = ([{"split": "train", "sentence": f"s{i}", "subject": "1"} for i in range(5)]
            + [{"split": "val", "sentence": "s5", "subject": "2"}]
            + [{"split": "test", "sentence": s, "subject": "1"} for s in ("s5", "s6", "s7")])
    out = ru.leakage(rows)
    assert out["test_sentences_in_train_or_val"] == 1
    assert out["n_sentences"] == {"train": 5, "val": 1, "test": 3}
    assert out["test_participants_in_train"] == 1
    assert "s5" not in json.dumps(out)
    assert ru.sentence_key("s5") == ru.sentence_key("s5") != ru.sentence_key("s6")


# ---- a synthetic run: unit files as nb_driver writes them, then the record payload and the audit files ----

N_CLASSES = 5


def fake_unit(d: Path, seed: int, signal: bool = True):
    """nb_driver's files for 3 participants x 20 sentences; sentences 0-13 train/val, 14-19 test."""
    rng = np.random.default_rng(seed)
    d.mkdir(parents=True, exist_ok=True)
    split, test = [], []
    for subj in ("1", "2", "3"):
        for sent in range(20):
            part = "train" if sent < 11 else "val" if sent < 14 else "test"
            for k in range(4):
                row = {"id": f"tl{subj}|{sent * 10 + k:.3f}", "timeline": f"tl{subj}", "start": sent * 10 + k,
                       "split": part, "subject": subj, "sentence": f"sentence {sent}", "button": "a"}
                split.append(row)
                if part == "test":
                    test.append(row)
    with open(d / "events_split.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(split[0]))
        w.writeheader()
        w.writerows(split)
    y = np.random.default_rng(0).integers(0, N_CLASSES, len(test))  # the labels are the data's: the same in every seed
    onehot = np.eye(N_CLASSES)[y]
    for name in ("main", "noise", "zero"):
        good = signal and name == "main"
        logits = onehot * 3 + rng.normal(size=onehot.shape) if good else rng.normal(size=onehot.shape)
        np.savez(d / f"pred_{name}.npz", y_pred=logits, y_true=onehot, subject_id=np.array([int(r["subject"]) for r in test]))
        with open(d / f"pred_{name}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["id", "timeline", "start", "sentence", "text", "button", "subject"],
                               extrasaction="ignore")
            w.writeheader()
            w.writerows(test)
    (d / "result.json").write_text(json.dumps({"metrics": {"test/bal_acc": 0.5}, "wall_s": 1.0}))


def test_summary_recomputes_the_metric_and_the_controls_from_saved_predictions(tmp_path):
    fake_unit(tmp_path, 0)
    s = ru.summarise_unit(tmp_path, N_CLASSES, np.random.default_rng(0))
    assert s["balanced_accuracy"] > 0.9 and s["n_test_windows"] == 3 * 6 * 4 and s["n_participants"] == 3
    assert s["pairing_null"]["mean"] == pytest.approx(1 / N_CLASSES, abs=0.05) and s["pairing_null"]["p"] < 0.01
    assert s["n_typed_sentences"] == 3 * 6
    for k, within in (("pairing_null_sentence", "participant and sentence"), ("pairing_null_all", "all test windows")):
        assert s[k]["within"] == within and s[k]["p"] < 0.01
    # over all windows the null sits at chance; within one typed sentence (4 windows here) few pairs move, so it
    # stays between that and the measured value
    assert s["pairing_null_all"]["mean"] == pytest.approx(1 / N_CLASSES, abs=0.05)
    assert s["pairing_null_all"]["mean"] < s["pairing_null_sentence"]["mean"] < s["balanced_accuracy"]
    assert s["controls"]["noise"] < 0.5 and s["controls"]["zero"] < 0.5
    assert s["leakage"]["test_sentences_in_train_or_val"] == 0
    assert s["recompute_minus_neuralbench"] == pytest.approx(s["balanced_accuracy"] - 0.5)
    assert "sentence 1" not in json.dumps(s)


def test_audit_files_pass_bench_audit_with_sentence_as_the_held_out_unit(tmp_path):
    from synaptext import audit

    a = "lpft_no-agg_attentive"
    for s in (33, 34):
        fake_unit(ru.unit_dir(tmp_path, (a, "main", s)), s)
    fake_unit(ru.unit_dir(tmp_path, (a, "shuffled_labels", 33)), 99, signal=False)
    spec_path = ru.write_audit(tmp_path, a, [33, 34], "decomeg_eeg")
    spec = audit.load_spec(spec_path)
    assert spec["held_out_unit"] == "sentence" and set(spec["controls"]) == {"noise", "zero", "shuffled_train"}
    text = "".join(p.read_text() for p in spec_path.parent.glob("*.csv"))
    assert "sentence 1" not in text, "sentence text never leaves the run directory"
    _, rec = audit.run_spec(spec, tmp_path / "out", run_id="t")
    checks = {c["id"]: c["status"] for c in rec["checks"]}
    assert checks["split_leakage"] == "pass"
    assert checks["permutation_null"] == "pass"
    assert checks["control_noise"] == "pass" and checks["control_shuffled_train"] == "pass"
    assert rec["verdict"] == "pass"


def test_aggregate_refuses_while_a_unit_is_unfinished(tmp_path):
    class A:
        device_type, task, size, smoke = "eeg", "typing", "base", False
    units = [("lpft_no-agg_attentive", "main", 33)]
    with pytest.raises(SystemExit, match="not finished"):
        ru.aggregate(tmp_path, "r", A, units, None)


def test_aggregate_names_the_units_whose_metric_differs_from_neuralbenchs(tmp_path, monkeypatch, capsys):
    """The difference was recorded and nothing said it. Seed 33's NeuralBench value is 0.0002 off the recomputed one,
    seed 34's 0.00005: only the first is named, and the record is written all the same."""
    class A:
        device_type, task, size, smoke = "eeg", "typing", "base", False
    a, off = "lpft_no-agg_attentive", {33: 2e-4, 34: 5e-5}
    for seed, by in off.items():
        d = ru.unit_dir(tmp_path, (a, "main", seed))
        fake_unit(d, seed)
        got = ru.summarise_unit(d, N_CLASSES, np.random.default_rng(0))["balanced_accuracy"]
        (d / "result.json").write_text(json.dumps({"metrics": {"test/bal_acc": got - by}, "wall_s": 1.0}))
    monkeypatch.setenv("SYNAPTEXT_RUNS", str(tmp_path / "runs"))
    monkeypatch.setattr(ru, "N_PERM", 20)
    monkeypatch.setattr(ru, "unit_done", lambda d: True)
    monkeypatch.setattr(ru, "write_audit", lambda *x: tmp_path / "spec.toml")
    written = {}
    monkeypatch.setattr(ru, "write_record", lambda family, method, run_id, payload: written.update(payload))
    ru.aggregate(tmp_path, "r", A, [(a, "main", s) for s in off], None)
    warned = [line for line in capsys.readouterr().out.splitlines() if "WARNING" in line]
    assert len(warned) == 1 and f"{a}:main:33:" in warned[0] and "+0.000200" in warned[0]
    assert written["per_unit"][f"{a}:main:33"]["recompute_minus_neuralbench"] == pytest.approx(2e-4)


def test_a_unit_without_a_neuralbench_value_is_not_named():
    units = {"a:main:1": {"balanced_accuracy": 0.5, "recompute_minus_neuralbench": None},
             "a:main:2": {"balanced_accuracy": 0.5, "recompute_minus_neuralbench": -1.1e-4},
             "a:main:3": {"balanced_accuracy": 0.5, "recompute_minus_neuralbench": 9e-5},
             "a:main:4": {"balanced_accuracy": 0.5, "recompute_minus_neuralbench": float("nan")}}
    lines = ru.metric_mismatches(units, "balanced_accuracy")
    assert [line.split(": ")[0] for line in lines] == ["a:main:2", "a:main:4"]


# ---- nb_driver (runs in envs/foundation_ubm; only what needs no NeuralBench) ----

def _driver():
    spec = importlib.util.spec_from_file_location("nb_driver", REPO / "families" / "foundation" / "nb_driver.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_window_ids_join_the_predictions_and_the_split_table():
    d = _driver()
    assert d.window_id("sub-01_ses-1", 12.3456) == "sub-01_ses-1|12.346"
    assert d.window_id("t", 1) == d.window_id("t", 1.0)


def test_noise_keeps_each_windows_channel_mean_and_sd_and_zero_is_zero():
    torch = pytest.importorskip("torch")
    d = _driver()
    x = torch.randn(4, 3, 2000) * torch.tensor([1.0, 5.0, 0.1]).view(1, 3, 1) + 7
    g = torch.Generator().manual_seed(0)
    n = d.perturb(x, "noise", g)
    assert n.shape == x.shape and n.dtype == x.dtype
    assert torch.allclose(n.mean(-1), x.mean(-1), atol=0.3)
    assert torch.allclose(n.std(-1), x.std(-1), rtol=0.1)
    assert not torch.allclose(n, x)
    assert torch.count_nonzero(d.perturb(x, "zero")) == 0


# ---- E9.3: retrieval (eeg/speech), as neuraltrain scores it ----

SPEECH = ru.TASKS[("eeg", "speech")]


def test_candidate_ranks_average_ties_as_neuraltrain_does():
    # neuraltrain's docstring: the zero-based rank of "1" in [0, 1, 1, 1, 2] is 2
    assert ru.candidate_ranks(np.array([[0.0, 1, 1, 1, 2]])).tolist() == [[4, 2, 2, 2, 0]]
    assert ru.candidate_ranks(np.array([[np.nan, 1.0, 2.0]])).tolist() == [[1, 1, 1]]
    rng = np.random.default_rng(0)
    s = rng.normal(size=(30, 12)).round(1)   # rounding makes ties
    R = ru.candidate_ranks(s)
    for i in range(30):
        for j in range(12):
            gt, ge = np.sum(s[i] > s[i, j]), np.sum(s[i] >= s[i, j]) - 1
            assert R[i, j] == (gt + ge) / 2


def test_inverse_normalized_rank_runs_from_one_to_zero_and_ignores_scale():
    assert ru.inv_norm_rank([0, 0], 5) == 1.0 and ru.inv_norm_rank([4], 5) == 0.0 and ru.inv_norm_rank([2], 5) == 0.5
    rng = np.random.default_rng(1)
    x, y = rng.normal(size=(8, 6)), rng.normal(size=(5, 6))
    base = ru.candidate_ranks(ru.retrieval_scores(x, y))
    # candidates are normalized (norm_kind "y"); a positive scale of a prediction changes no rank
    assert np.array_equal(base, ru.candidate_ranks(ru.retrieval_scores(3 * x, y * np.arange(1, 6)[:, None])))


def fake_speech_unit(d: Path, seed: int, signal: bool = True, dim: int = 16):
    """nb_driver's retrieval files for 3 participants hearing 20 sentences of 4 words; sentences 14-19 are test."""
    rng = np.random.default_rng(seed)
    d.mkdir(parents=True, exist_ok=True)
    split, test = [], []
    for subj in ("1", "2", "3"):
        for sent in range(20):
            part = "train" if sent < 11 else "val" if sent < 14 else "test"
            for k in range(4):
                row = {"id": f"tl{subj}|{sent * 10 + k:.3f}", "timeline": f"tl{subj}", "start": sent * 10 + k,
                       "split": part, "subject": subj, "sentence": f"sentence {sent}", "text": f"word{k}",
                       "sequence_id": sent, "word_id": k}
                split.append(row)
                if part == "test":
                    test.append({**row, "stim": (sent - 14) * 4 + k})
    with open(d / "events_split.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(split[0]))
        w.writeheader()
        w.writerows(split)
    stim = np.array([r["stim"] for r in test])
    set_s = np.arange(24)
    set_t = rng.normal(size=(24, dim)).astype(np.float32)
    for name in ("main", "noise", "zero"):
        good = signal and name == "main"
        pred = set_t[stim] + 0.3 * rng.normal(size=(len(stim), dim)) if good else rng.normal(size=(len(stim), dim))
        np.savez(d / f"pred_{name}.npz", y_pred=pred.astype(np.float16), stimulus_id=stim,
                 subject_id=np.array([int(r["subject"]) for r in test]), set_targets=set_t, set_stimulus_id=set_s)
        with open(d / f"pred_{name}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["id", "timeline", "start", "subject", "sentence", "text", "sequence_id",
                                              "word_id"], extrasaction="ignore")
            w.writeheader()
            w.writerows(test)
    (d / "result.json").write_text(json.dumps({"metrics": {SPEECH["neuralbench_key"]: 0.9}, "wall_s": 1.0}))


def test_retrieval_summary_recomputes_the_score_the_nulls_and_the_controls(tmp_path):
    fake_speech_unit(tmp_path, 0)
    s = ru.summarise(tmp_path, SPEECH, np.random.default_rng(0))
    assert s["inv_norm_rank_mean"] > 0.95 and s["top1_acc"] > 0.5
    assert s["n_test_windows"] == 3 * 24 and s["n_candidates"] == 24 and s["n_participants"] == 3
    for k in ("pairing_null", "pairing_null_sentence", "pairing_null_all"):
        assert s[k]["p"] < 0.01, k
    assert s["pairing_null"]["mean"] == pytest.approx(0.5, abs=0.03)
    assert s["pairing_null_all"]["mean"] == pytest.approx(0.5, abs=0.03)
    # within one heard sentence (4 words) the stimuli are near each other in no way here, but few pairs move
    assert s["pairing_null_sentence"]["mean"] < s["inv_norm_rank_mean"]
    assert all(v == pytest.approx(0.5, abs=0.1) for v in s["controls"].values())
    assert s["leakage"]["test_tokens_in_train_or_val"] == 0 and s["leakage"]["n_tokens"]["test"] == 24
    assert s["recompute_minus_neuralbench"] == pytest.approx(s["inv_norm_rank_mean"] - 0.9)
    text = json.dumps(s)
    assert "sentence 1" not in text and "word0" not in text, "no stimulus text in the summary"


def test_retrieval_summary_refuses_a_control_pass_on_other_windows(tmp_path):
    fake_speech_unit(tmp_path, 0)
    z = dict(np.load(tmp_path / "pred_zero.npz"))
    z["stimulus_id"] = z["stimulus_id"][::-1]
    np.savez(tmp_path / "pred_zero.npz", **z)
    with pytest.raises(SystemExit, match="zero pass"):
        ru.summarise(tmp_path, SPEECH, np.random.default_rng(0))


def test_token_leakage_counts_a_story_position_in_two_partitions():
    rows = [{"split": "train", "sequence_id": "3", "word_id": "1", "sentence": "a", "subject": "1"},
            {"split": "test", "sequence_id": "3", "word_id": "1", "sentence": "a", "subject": "1"},
            {"split": "test", "sequence_id": "3", "word_id": "2", "sentence": "a", "subject": "1"}]
    out = ru.leakage_tokens(rows)
    assert out["test_tokens_in_train_or_val"] == 1 and out["n_tokens"] == {"train": 1, "val": 0, "test": 2}
    assert ru.token_key({"sequence_id": "67.0", "word_id": "7"}) == "67:7" and ru.token_key({}) is None


def test_retrieval_audit_files_pass_bench_audit_with_the_story_position_held_out(tmp_path):
    from synaptext import audit

    a = "lpft_no-agg_attentive"
    for s in (33, 34):
        fake_speech_unit(ru.unit_dir(tmp_path, (a, "main", s)), s)
    fake_speech_unit(ru.unit_dir(tmp_path, (a, "shuffled_labels", 33)), 99, signal=False)
    spec_path = ru.write_audit_retrieval(tmp_path, a, [33, 34], "brennan2019")
    spec = audit.load_spec(spec_path)
    assert spec["task"] == "retrieval" and spec["held_out_unit"] == "token"
    assert (spec["retrieval"]["candidates"], spec["retrieval"]["top_k"]) == (24, ru.TOP_K)
    text = "".join(p.read_text() for p in spec_path.parent.glob("*.csv"))
    assert "sentence 1" not in text and "word0" not in text, "stimulus text never leaves the run directory"
    _, rec = audit.run_spec(spec, tmp_path / "out", run_id="t")
    checks = {c["id"]: c["status"] for c in rec["checks"]}
    assert checks["split_leakage"] == "pass" and checks["retrieval_chance"] == "pass"
    assert checks["control_noise"] == "pass" and checks["control_shuffled_train"] == "pass"


def test_speech_is_registered_as_e93s_task_with_its_own_unit_and_chance():
    assert SPEECH["kind"] == "retrieval" and ru.nominal_chance(SPEECH) == 0.5
    assert ru.nominal_chance(ru.TASKS[("eeg", "typing")]) == pytest.approx(1 / 29)
    args = EXPERIMENTS["E9.3"]["args"]
    key = (args[args.index("--device-type") + 1], args[args.index("--task") + 1])
    assert ru.TASKS[key] is SPEECH and EXPERIMENTS["E9.3"]["datasets"][0] == SPEECH["dataset"]
    assert ru.method_name(args[args.index("--size") + 1], *key) in EXPERIMENTS["E9.3"]["methods"]


def test_e93_pipeline_prepares_on_a_card_runs_the_planned_units_and_aggregates_speech():
    pipe = tomllib.loads((REPO / "pipeline" / "pipelines" / "ubm_e93.toml").read_text())
    prep = [s for s in pipe["stage"] if s["name"] == "e93-prepare"][0]
    assert prep["experiment"] == "E9.3" and prep["args"][-2:] == ["--device", "cuda"]
    staged = [s["args"][s["args"].index("--units") + 1] for s in pipe["stage"] if "--units" in s.get("args", [])]
    args = EXPERIMENTS["E9.3"]["args"]
    planned = ru.plan_units(args[args.index("--adaptations") + 1].split(","), list(ru.SEEDS),
                            ["participant_heldout", "shuffled_labels"])
    assert staged == [":".join(map(str, u)) for u in planned]
    final = [s for s in pipe["stage"] if s["name"] == "e93"][0]
    assert set(final["needs"]) == {s["name"] for s in pipe["stage"] if s.get("experiment") == "E9.3"} - {"e93-prepare"}
    cmd = final["command"]
    assert "--aggregate" in cmd and cmd[cmd.index("--task") + 1] == "speech" and "{run_id:R93}" in cmd


def test_e93_smoke_runs_the_runs_own_prepare_before_its_debug_unit():
    """A green smoke must mean the run's setup works: the smoke runs the run's prepare stage (NeuralBench's full
    preparation, with its worker processes) before the debug unit, which prepares only a subset, inline."""
    run = tomllib.loads((REPO / "pipeline" / "pipelines" / "ubm_e93.toml").read_text())["stage"]
    smoke = tomllib.loads((REPO / "pipeline" / "pipelines" / "ubm_e93_smoke.toml").read_text())["stage"]
    run_prep = [s for s in run if s["name"] == "e93-prepare"][0]
    smoke_prep = [s for s in smoke if s["name"] == "e93-smoke-prepare"][0]
    assert {k: v for k, v in smoke_prep.items() if k != "name"} == {k: v for k, v in run_prep.items() if k != "name"}
    unit = [s for s in smoke if s["name"] == "e93-smoke"][0]
    assert unit["needs"] == ["e93-smoke-prepare"] and "--smoke" in unit["args"]


def test_driver_retrieval_set_is_the_mean_target_of_each_stimulus():
    d = _driver()
    ids, s = d.retrieval_set(np.array([[1.0, 0], [3, 2], [5, 5]]), np.array([7, 7, 2]))
    assert ids.tolist() == [2, 7] and s.tolist() == [[5, 5], [2, 1]] and s.dtype == np.float32
    assert d.NEMAR_RECORDINGS == 31 and d.WIDE < 4096


def test_nemar_study_pickles_by_reference_and_keeps_only_the_laid_out_recordings(monkeypatch, tmp_path):
    """NeuralSet prepares extractors in worker processes and pickles the study: a class defined inside a function
    cannot be pickled (the E9.3 run shy_frog_cdgmc48y2z stopped there). The parent class here stands in for
    NeuralFetch's Brennan2019Hierarchical, which the core env does not have."""
    import pickle
    import types

    class Info:
        def __init__(self, **kw):
            self.kw = kw

        def model_copy(self, update):
            return Info(**{**self.kw, **update})

    class Brennan2019Hierarchical:
        _info = Info(num_timelines=33, num_subjects=33)

        def __init__(self, path):
            self.path = Path(path)

        def iter_timelines(self):
            for s in ("S01", "S04", "S05"):
                yield {"subject": s}

    fake = types.ModuleType("neuralfetch.studies.brennan2019hierarchical")
    fake.Brennan2019Hierarchical = Brennan2019Hierarchical
    for name, mod in (("neuralfetch", types.ModuleType("neuralfetch")),
                      ("neuralfetch.studies", types.ModuleType("neuralfetch.studies")),
                      ("neuralfetch.studies.brennan2019hierarchical", fake)):
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.delitem(sys.modules, "nemar_study", raising=False)
    monkeypatch.setattr(sys, "path", list(sys.path))
    cls = _driver().register_nemar_study()
    try:
        assert cls.__name__ == "Brennan2019Nemar" and "<locals>" not in cls.__qualname__
        assert pickle.loads(pickle.dumps(cls)) is cls
        assert cls._info.kw == {"num_timelines": 31, "num_subjects": 31}
        (tmp_path / "download").mkdir()
        for s in ("S01", "S05"):
            (tmp_path / "download" / f"{s}.vhdr").write_text("h")
        study = pickle.loads(pickle.dumps(cls(tmp_path)))
        assert [tl["subject"] for tl in study.iter_timelines()] == ["S01", "S05"]
        with pytest.raises(RuntimeError, match="prepare E9.3"):
            study._download()
    finally:
        sys.modules.pop("nemar_study", None)


# ---- E9.3: NEMAR nm000180 in NeuralFetch's layout (brennan_layout.py) ----

def _layout():
    spec = importlib.util.spec_from_file_location("brennan_layout",
                                                  REPO / "families" / "foundation" / "brennan_layout.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fake_nemar(root: Path, lay, missing=("S04", "S16"), extra=("S02",)):
    nemar, deepblue, elec = root / "nm000180", root / "deepblue", root / "elec"
    for s in [s for s in lay.LOADER if s not in missing] + list(extra):
        sub = f"sub-{int(s[1:]):03d}"
        e = nemar / sub / "eeg"
        e.mkdir(parents=True)
        stem = f"{sub}_task-alicelistening_eeg"
        (e / f"{stem}.vhdr").write_bytes(
            f"Brain Vision Data Exchange Header File Version 1.0\r\n[Common Infos]\r\nDataFile={stem}.eeg\r\n"
            f"MarkerFile={stem}.vmrk\r\nSamplingInterval=2000\r\n".encode())
        (e / f"{stem}.eeg").write_bytes(b"\0" * 8)
        (e / f"{stem}.vmrk").write_text(f"DataFile={stem}.eeg\n")
    (nemar / "sourcedata" / "proc").mkdir(parents=True)
    for s in lay.LOADER:
        (nemar / "sourcedata" / "proc" / f"{s}.mat").write_bytes(b"m")
    (nemar / "stimuli").mkdir()
    for i in range(1, 13):
        (nemar / "stimuli" / lay.WAV.format(i)).write_bytes(b"w")
    deepblue.mkdir()
    (deepblue / lay.CSV).write_text("Word\n")
    elec.mkdir()
    (elec / lay.ELEC).write_text("1\t0.0\t3.5\t8.3\n")
    return nemar, deepblue, elec


def test_layout_links_nemars_files_where_the_loader_reads_them(tmp_path):
    lay = _layout()
    assert len(lay.LOADER) == 33
    nemar, deepblue, elec = fake_nemar(tmp_path, lay)
    study = tmp_path / "Brennan2019Nemar"
    args = [str(nemar), str(deepblue), str(elec), str(study)]
    assert lay.main(args + ["--check"]) == 1
    assert lay.main(args) == 0
    dl = study / "download"
    facts = json.loads((study / "layout.json").read_text())
    assert len(facts["recordings_used"]) == 31 and facts["loader_recordings_missing"] == ["S04", "S16"]
    assert facts["laid_out_not_used"] == ["S02"] and facts["recordings_used"]["S05"] == "sub-005"
    hdr = (dl / "S05.vhdr").read_bytes()
    assert b"DataFile=S05.eeg\r\n" in hdr and b"MarkerFile=S05.vmrk\r\n" in hdr and b"SamplingInterval=2000\r\n" in hdr
    assert not (dl / "S05.vhdr").is_symlink()
    assert (dl / "S05.eeg").resolve() == (nemar / "sub-005/eeg/sub-005_task-alicelistening_eeg.eeg").resolve()
    for rel in ("timelock-preprocessing/S05.mat", f"audio/{lay.WAV.format(12)}", lay.CSV, lay.ELEC):
        assert (dl / rel).is_symlink(), rel
    assert lay.main(args + ["--check"]) == 0
    (dl / "S05.vhdr").write_text("edited")
    assert lay.main(args + ["--check"]) == 1


def test_layout_refuses_when_nemar_lacks_another_recording(tmp_path):
    lay = _layout()
    nemar, deepblue, elec = fake_nemar(tmp_path, lay, missing=("S04", "S16", "S05"))
    with pytest.raises(SystemExit, match="S05"):
        lay.main([str(nemar), str(deepblue), str(elec), str(tmp_path / "study")])


def test_layout_rewrites_only_the_two_file_lines_of_a_header():
    lay = _layout()
    text = "A=1\nDataFile=sub-001_x.eeg\nMarkerFile=sub-001_x.vmrk\n; DataFile is named above\n"
    assert lay.rewrite_header(text, "S01") == "A=1\nDataFile=S01.eeg\nMarkerFile=S01.vmrk\n; DataFile is named above\n"
    with pytest.raises(ValueError):
        lay.rewrite_header("A=1\n", "S01")


def test_speech_prepare_refuses_the_cpu(monkeypatch, tmp_path):
    monkeypatch.setenv("SYNAPTEXT_ROOT", str(tmp_path))
    monkeypatch.setattr(ru, "env_python", lambda: Path(__file__))   # exists: get past the env check
    monkeypatch.setattr(ru, "runs_root", lambda: tmp_path / "runs")
    with pytest.raises(SystemExit, match="never on CPU"):
        ru.main(["--device-type", "eeg", "--task", "speech", "--stage", "prepare", "--device", "cpu"])
