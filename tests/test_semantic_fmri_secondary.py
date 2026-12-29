"""families/semantic_fmri/secondary.py (E5.6) and run_tang2023.py's E5.6 plan: the bands, the per-scan and pooled
shares, identification, the multi-speaker cells, the refusals, and a record written end to end. Synthetic inputs
only: no GPU, no dataset."""
import json

import numpy as np
import pytest

from synaptext.paths import REPO
from families.semantic_fmri import run_tang2023 as rt
from families.semantic_fmri import secondary as sec
from families.semantic_fmri import timepoints as tp

FAM = REPO / "families" / "semantic_fmri"
SYNAPTEXT_ENV = {"SYNAPTEXT_JOB_ID": "J1", "SYNAPTEXT_GPU_GRANTED": "4", "SYNAPTEXT_GPU_MEM_MIB": "4096"}
N_NULL = 100  # p floor 1/101: BH passes k windows at the floor of n when 20 * n / k < 101
SEGMENT = {"imagined_speech": (0, 60), "perceived_movie": (10, 70), "perceived_multispeaker": (10, 80)}


def test_bands_are_the_published_range_widened_by_ten_points_and_clamped():
    assert sec.band((41, 74)) == (31, 84) and sec.band((21, 45)) == (11, 55)
    assert sec.band((0, 1)) == (0, 11) and sec.band((63, 75)) == (53, 85) and sec.band((95, 99)) == (85, 100)
    assert set(sec.PUBLISHED) == {("imagined_speech", "share"), ("perceived_movie", "share")} | {
        ("perceived_multispeaker", c) for c in sec.CELLS}


def test_tasks_and_references_agree_with_the_run_plan():
    assert len(sec.TASKS["imagined_speech"]) == 10 and sec.TASKS["imagined_speech"][:2] == [
        "alpha_repeat-1", "alpha_repeat-2"]
    assert rt.REFERENCES["imagined_speech"] == sec.STORIES
    assert rt.REFERENCES["perceived_multispeaker"] == (sec.FEMALE, sec.MALE)
    assert set(rt.SECONDARY) == set(sec.EXPERIMENTS)
    assert sec.own_reference("imagined_speech", "charlie_repeat-2") == "charlie"
    assert sec.own_reference("perceived_movie", "laluna") == "laluna"


def _decode(segment, rng):
    times = np.sort(rng.uniform(segment[0] - 5, segment[1] + 5, segment[1] - segment[0] + 10))
    return [f"w{i}" for i in range(times.size)], times


def _write_scan(root, subject, experiment, task, n_top, rng, offset=None):
    """Decode and score files of one scan. Against reference r the decode tops every null in the first n_top[r]
    windows and lies below every null elsewhere; nulls are U(0.1, 1). One word per second. offset[r] is added to every
    score against r, the decode's and the nulls'."""
    seg = SEGMENT[experiment]
    words, times = _decode(seg, rng)
    n_win = len(tp.windows(*seg, 20))
    ws, ss, wn, sn = {}, {}, {}, {}
    for ref, k in n_top.items():
        key = (ref, "BERT")
        wn[key] = rng.uniform(0.1, 1, (N_NULL, n_win))
        ws[key] = np.where(np.arange(n_win) < k, 2.0, 0.05)
        wn[key], ws[key] = wn[key] + (offset or {}).get(ref, 0.0), ws[key] + (offset or {}).get(ref, 0.0)
        sn[key], ss[key] = wn[key].mean(1), ws[key].mean()
    null_words = np.empty(N_NULL, dtype=object)
    for i in range(N_NULL):
        null_words[i] = np.array([f"n{i}_{j}" for j in range(times.size)])
    score = root / "scores" / subject / experiment / f"{task}.npz"
    decode = root / "results" / subject / experiment / f"{task}.npz"
    score.parent.mkdir(parents=True, exist_ok=True)
    decode.parent.mkdir(parents=True, exist_ok=True)
    np.savez(score, window_scores=np.array(ws, dtype=object), story_scores=np.array(ss, dtype=object),
             window_null_scores=np.array(wn, dtype=object), story_null_scores=np.array(sn, dtype=object),
             null_words=null_words, n_null=N_NULL)
    np.savez(decode, words=np.array(words), times=times)
    return n_win


def _saved_outputs(root, subject="S2", swap_identity=None, offset=None):
    """All E5.6 scans of one subject. Imagined: 20 of 41 windows significant against the own story, 0 against the
    others (one scan's own story loses to bravo when swap_identity names it). Movies: 10 of 41. Multi-speaker: the
    attended story 30 of 51, the unattended 0."""
    rng = np.random.default_rng(0)
    for task in sec.TASKS["imagined_speech"]:
        own = task.split("_")[0]
        tops = {r: (20 if r == own else 0) for r in sec.STORIES}
        if task == swap_identity:
            tops = {**tops, own: 0, ("bravo" if own != "bravo" else "alpha"): 20}
        _write_scan(root, subject, "imagined_speech", task, tops, rng, offset)
    for task in sec.TASKS["perceived_movie"]:
        _write_scan(root, subject, "perceived_movie", task, {task: 10}, rng)
    _write_scan(root, subject, "perceived_multispeaker", sec.FEMALE, {sec.FEMALE: 30, sec.MALE: 0}, rng)
    _write_scan(root, subject, "perceived_multispeaker", sec.MALE, {sec.FEMALE: 0, sec.MALE: 30}, rng)
    work = root / "work"
    (work / "data_test").mkdir(parents=True, exist_ok=True)
    segs = {t: list(SEGMENT[e]) for e, ts in sec.TASKS.items() for t in ts}
    (work / "data_test" / "eval_segments.json").write_text(json.dumps(segs))
    return work


def _main(root, work, *extra):
    return sec.main(["--subjects", "S2", "--score-dir", str(root / "scores"), "--result-dir", str(root / "results"),
                     "--models-dir", str(root / "models"), "--work", str(work), "--results-root", str(root / "res"),
                     *extra])


def test_record_end_to_end(tmp_path, monkeypatch):
    monkeypatch.delenv("SYNAPTEXT_JOB_ID", raising=False)
    work = _saved_outputs(tmp_path)
    assert _main(tmp_path, work, "--run-id", "t1", "--note", "n1") == 0
    r = json.loads((tmp_path / "res" / "semantic_fmri" / "tang2023_secondary" / "t1.json").read_text())
    assert r["method"] == "tang2023_secondary" and r["subjects"] == ["S2"] and r["notes"] == ["n1"]
    s = r["S2"]
    # windows centred on 10..50 (imagined), 20..60 (movies: 41 each) and 20..70 (multi-speaker: 51); n_top windows at
    # the p floor 1/101 pass BH when 1/101 * n / k < 0.05, true for k = 20 of 41, 10 of 41 and 30 of 51
    im = s["imagined_speech"]
    assert im["share"]["n_windows"] == 410 and im["share"]["n_q05"] == 200
    assert im["share"]["measured_pct"] == round(100 * 200 / 410, 2) and im["share"]["band_pct"] == [31, 84]
    assert im["share"]["within_criterion"] is True
    assert im["identification"]["n_correct"] == 10 and im["identification"]["within_criterion"] is True
    assert im["identification"]["candidate_set"] == 5 and im["identification"]["chance"] == 0.2
    assert im["identification_null_relative"]["n_correct"] == 10
    assert im["mismatched_reference_control"]["n_q05"] == 0 and im["mismatched_reference_control"]["n_windows"] == 1640
    mv = s["perceived_movie"]
    assert mv["share"]["measured_pct"] == round(100 * 30 / 123, 2) and mv["share"]["within_criterion"] is True
    assert mv["sensitivity"]["mean_of_scan_shares_pct"] == round(100 * 10 / 41, 2)
    ms = s["perceived_multispeaker"]["cells"]
    assert ms["female_attended"]["measured_pct"] == round(100 * 30 / 51, 2) and ms["female_attended"]["within_criterion"]
    assert ms["male_attended"]["within_criterion"] and ms["female_unattended"]["measured_pct"] == 0.0
    assert ms["female_unattended"]["band_pct"] == [0, 11] and ms["male_unattended"]["within_criterion"]
    assert [c["item"] for c in r["criteria"]] == [
        "imagined_speech.share", "imagined_speech.identification", "perceived_movie.share",
        "perceived_multispeaker.female_attended", "perceived_multispeaker.female_unattended",
        "perceived_multispeaker.male_attended", "perceived_multispeaker.male_unattended"]
    assert all(c["within_criterion"] for c in r["criteria"]) and r["comparison"] == []
    assert len(r["recomputed_from"]) == 15 and r["models"]["encoding_model_imagined"] is None


def test_identification_counts_a_wrong_top1(tmp_path, monkeypatch):
    monkeypatch.delenv("SYNAPTEXT_JOB_ID", raising=False)
    work = _saved_outputs(tmp_path, swap_identity="delta_repeat-1")
    assert _main(tmp_path, work, "--run-id", "t2", "--experiments", "imagined_speech") == 0
    r = json.loads((tmp_path / "res" / "semantic_fmri" / "tang2023_secondary" / "t2.json").read_text())
    ident = r["S2"]["imagined_speech"]["identification"]
    assert ident["n_correct"] == 9 and ident["within_criterion"] is True  # one miss is inside the bench's tolerance
    wrong = [x for x in ident["scans"] if not x["correct"]]
    assert [(x["scan"], x["top1"]) for x in wrong] == [("delta_repeat-1", "bravo")]
    assert list(r["S2"]) == ["imagined_speech"]


def test_identification_by_story_z_does_not_follow_a_transcripts_own_level(tmp_path, monkeypatch):
    """Every score against bravo is 3 higher, the nulls' too. The registered raw count then names bravo for every scan
    and keeps its criterion; the null-relative count beside it, which the old record did not hold, is not moved."""
    monkeypatch.delenv("SYNAPTEXT_JOB_ID", raising=False)
    work = _saved_outputs(tmp_path, offset={"bravo": 3.0})
    assert _main(tmp_path, work, "--run-id", "t3", "--experiments", "imagined_speech") == 0
    r = json.loads((tmp_path / "res" / "semantic_fmri" / "tang2023_secondary" / "t3.json").read_text())
    im = r["S2"]["imagined_speech"]
    raw, rel = im["identification"], im["identification_null_relative"]
    assert {x["top1"] for x in raw["scans"]} == {"bravo"} and raw["n_correct"] == 2
    assert raw["criterion_min_correct"] == 9 and raw["within_criterion"] is False
    assert rel["n_correct"] == rel["n_scans_ranked"] == rel["n_scans"] == 10 and rel["preregistered"] is False
    assert all(x["top1"] == x["scan"].split("_")[0] and x["correct"] is True for x in rel["scans"])
    # each scan's z are the record's own by_reference values
    assert all(x["story_z"][s] == im["scans"][x["scan"]]["by_reference"][s]["story_z"]
               for x in rel["scans"] for s in sec.STORIES)
    # no criterion of its own: the judged items are the registered ones
    assert [c["item"] for c in r["criteria"]] == ["imagined_speech.share", "imagined_speech.identification"]


def test_a_scan_without_a_story_z_is_not_ranked():
    def scan(own, **z):
        return {"own_reference": own, "by_reference": {r: {"story_z": z.get(r, 0.0)} for r in sec.STORIES}}
    scans = {"alpha_repeat-1": scan("alpha", alpha=3.0), "alpha_repeat-2": scan("alpha", alpha=3.0, echo=None),
             "delta_repeat-1": scan("delta", bravo=2.0, delta=1.0), "echo_repeat-1": scan("echo", echo=2.0, delta=2.0)}
    out = sec.identification_null_relative(scans)
    assert [(x["top1"], x["correct"]) for x in out["scans"]] == [
        ("alpha", True), (None, None), ("bravo", False), ("delta", False)]  # a tie is not correct
    assert (out["n_scans"], out["n_scans_ranked"], out["n_correct"]) == (4, 3, 1)


def test_refusals(tmp_path):
    work = _saved_outputs(tmp_path)
    with pytest.raises(SystemExit, match="missing saved outputs"):
        sec.main(["--subjects", "S3", "--score-dir", str(tmp_path / "scores"), "--result-dir",
                  str(tmp_path / "results"), "--work", str(work)])
    with pytest.raises(SystemExit, match="one subject"):
        sec.main(["--subjects", "S1", "S2", "--run-id", "x", "--work", str(work)])
    # a multi-speaker scan scored against one story only cannot give the unattended cell
    rng = np.random.default_rng(1)
    _write_scan(tmp_path, "S2", "perceived_multispeaker", sec.FEMALE, {sec.FEMALE: 30}, rng)
    paths = {t: (tmp_path / "scores" / "S2" / "perceived_multispeaker" / f"{t}.npz",
                 tmp_path / "results" / "S2" / "perceived_multispeaker" / f"{t}.npz")
             for t in sec.TASKS["perceived_multispeaker"]}
    segs = json.loads((work / "data_test" / "eval_segments.json").read_text())
    with pytest.raises(ValueError, match="attend-M"):
        sec.summarise_experiment("perceived_multispeaker", paths, segs)
    segs["attend-F"] = [10, 81]  # one window more than was scored
    _write_scan(tmp_path, "S2", "perceived_multispeaker", sec.FEMALE, {sec.FEMALE: 30, sec.MALE: 0}, rng)
    with pytest.raises(ValueError, match="windows"):
        sec.summarise_experiment("perceived_multispeaker", paths, segs)


# ---- run_tang2023.py's E5.6 plan -------------------------------------------------------------------------------------

def _work(tmp_path):
    """A working copy with E5.6's response files and transcripts (empty files suffice for the plan)."""
    work = tmp_path / "work"
    for exp, tasks in sec.TASKS.items():
        (work / "data_test" / "test_response" / "S2" / exp).mkdir(parents=True)
        (work / "data_test" / "test_stimulus" / exp).mkdir(parents=True)
        for t in tasks + (["sintel"] if exp == "perceived_movie" else []):
            (work / "data_test" / "test_response" / "S2" / exp / f"{t}.hf5").touch()
        for g in {t.split("_")[0] for t in tasks}:
            (work / "data_test" / "test_stimulus" / exp / f"{g}.TextGrid").touch()
    segs = {t: [0, 60] for ts in sec.TASKS.values() for t in ts}
    (work / "data_test" / "eval_segments.json").write_text(json.dumps(segs))
    return work


def _e56_args():
    text = (REPO / "pipeline" / "experiments.toml").read_text()
    block = text.split('id = "E5.6"', 1)[1].split("[[experiment]]", 1)[0]
    return json.loads(next(line for line in block.splitlines() if line.startswith("args = "))[7:])


def test_e56_plan_scores_tasks_with_a_reference_and_ends_with_one_record(tmp_path, capsys):
    work = _work(tmp_path)
    steps = rt.plan(rt.parser().parse_args(_e56_args() + ["--subjects", "S2"]), SYNAPTEXT_ENV, work)
    assert "sintel: no reference transcript" in capsys.readouterr().out
    decodes = [e["TASK"] for e, c in steps if c[-1] == "decode"]
    assert decodes == sec.TASKS["imagined_speech"] + sec.TASKS["perceived_movie"] + sec.TASKS["perceived_multispeaker"]
    ev = {e["TASK"]: e for e, c in steps if c[-1] == "evaluate"}
    assert ev["bravo_repeat-2"]["REFS"] == "alpha bravo charlie delta echo" and ev["laluna"]["METRICS"] == "BERT"
    assert "REFS" not in ev["laluna"] and ev["attend-M"]["REFS"] == "attend-F attend-M"
    assert {e["NULL"] for e in ev.values()} == {"200"} and {e["PEAK_MIB"] for e in ev.values()} == {"4096"}
    record = steps[-1][1]
    assert record[1:3] == ["-m", "families.semantic_fmri.secondary"] and record[3:5] == ["--subjects", "S2"]
    assert record[record.index("--experiments") + 1:record.index("--run-id")] == list(sec.EXPERIMENTS)
    assert not any(c[-1] == "record" for _, c in steps)  # record_tang2023.py is Table 1's only


def test_e56_models_imagined_and_overrides(tmp_path):
    work = _work(tmp_path)
    steps = rt.plan(rt.parser().parse_args(["--subjects", "S2", "--stage", "models-imagined"]), SYNAPTEXT_ENV, work)
    assert steps == [({"PEAK_MIB": "4096", "THREADS": "2"}, ["bash", str(FAM / "run_models.sh"), "S2", "4",
                                                          "em-imagined"])]
    a = rt.parser().parse_args(["--subjects", "S2", "--experiments", "imagined_speech", "--tasks", "alpha_repeat-1",
                                "--stage", "evaluate", "--references", "bravo", "charlie"])
    with pytest.raises(SystemExit, match="own story alpha"):
        rt.plan(a, SYNAPTEXT_ENV, work)
    a = rt.parser().parse_args(["--subjects", "S2", "--experiments", "perceived_movie", "--tasks", "nosuchclip",
                                "--stage", "decode"])
    with pytest.raises(SystemExit, match="eval_segments"):
        rt.plan(a, SYNAPTEXT_ENV, work)
    steps = rt.plan(rt.parser().parse_args(["--subjects", "S2", "--stage", "evaluate", "--card", "4"]), SYNAPTEXT_ENV,
                    work)
    assert "REFS" not in steps[0][0] and "METRICS" not in steps[0][0]  # perceived_speech keeps E5.2/E5.3's evaluate
