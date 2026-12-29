"""families/semantic_fmri/run_controls.py (E5.5): the TR shuffle (seeded, a true row permutation), the substitute
pick (seeded, never the test story, only stories long enough), the crop, the stage plan under a bench GPU grant and by
hand (every output redirected into the control's own dir), a --dry-run smoke run, and the record from synthetic
score files. Synthetic inputs only: no GPU, no dataset, no h5py."""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from synaptext.paths import REPO
from families.semantic_fmri import record_tang2023 as rec
from families.semantic_fmri import run_controls as rc
from families.semantic_fmri import run_tang2023 as rt

FAM = REPO / "families" / "semantic_fmri"
TASK = "wheretheressmoke"
SYNAPTEXT_ENV = {"SYNAPTEXT_JOB_ID": "J1", "SYNAPTEXT_GPU_GRANTED": "4", "SYNAPTEXT_GPU_MEM_MIB": "4096"}
RUNS = Path("/runs/semantic_fmri")


# ---- shuffle -------------------------------------------------------------------------------------------------------

def _resp(n_trs=300, n_vox=7, seed=0):
    return np.random.default_rng(seed).standard_normal((n_trs, n_vox))


def test_shuffle_is_seeded():
    r = _resp()
    a, pa = rc.shuffle_trs(r, 7)
    b, pb = rc.shuffle_trs(r, 7)
    c, pc = rc.shuffle_trs(r, 8)
    assert np.array_equal(pa, pb) and np.array_equal(a, b)  # same seed, same order
    assert not np.array_equal(pa, pc)  # another seed, another order
    assert np.array_equal(pa, np.random.default_rng(7).permutation(300))  # the documented generator


def test_shuffle_permutes_whole_trs_only():
    r = _resp()
    s, perm = rc.shuffle_trs(r, 0)
    assert s.shape == r.shape and sorted(perm.tolist()) == list(range(300))
    assert np.array_equal(s, r[perm])  # each TR keeps its voxel pattern
    assert not np.array_equal(s, r) and np.sum(perm == np.arange(300)) < 30  # the time course is destroyed
    assert np.allclose(np.sort(s, axis=0), np.sort(r, axis=0))  # every voxel keeps its values


# ---- substitute ----------------------------------------------------------------------------------------------------

TR_COUNTS = {TASK: 1000, "alternateithicatom": 363, "avatar": 387, "legacy": 410, "odetostepfather": 424,
             "short": 200, "souls": 365, "undertheinfluence": 324}


def test_substitute_never_picks_the_test_story():
    # the test story is the longest and has a response file (ds003020 ships wheretheressmoke.hf5 too)
    avail = set(TR_COUNTS)
    picks = {rc.pick_substitute(TR_COUNTS, TASK, 301, seed) for seed in range(500)}
    picks_avail = {rc.pick_substitute(TR_COUNTS, TASK, 301, seed, avail) for seed in range(500)}
    assert TASK not in picks and TASK not in picks_avail
    assert picks == set(TR_COUNTS) - {TASK, "short"}  # every long-enough story can come up, the short one never


def test_substitute_refuses_when_only_the_test_story_qualifies():
    with pytest.raises(ValueError, match="no story other than"):
        rc.pick_substitute(TR_COUNTS, TASK, 900, 0)
    with pytest.raises(ValueError):
        rc.pick_substitute({TASK: 400}, TASK, 1, 0)


def test_substitute_pick_is_seeded_and_ignores_dict_order():
    shuffled = dict(reversed(list(TR_COUNTS.items())))
    for seed in range(20):
        assert rc.pick_substitute(TR_COUNTS, TASK, 301, seed) == rc.pick_substitute(shuffled, TASK, 301, seed)
    assert len({rc.pick_substitute(TR_COUNTS, TASK, 301, s) for s in range(20)}) > 1


def test_substitute_candidates_need_a_response_file():
    assert rc.substitute_candidates(TR_COUNTS, TASK, 301, available={"avatar", TASK, "short"}) == ["avatar"]


def test_substitute_response_crops_to_the_test_length():
    src = _resp(410)
    out = rc.substitute_response(src, 301)
    assert out.shape == (301, 7) and np.array_equal(out, src[:301])
    with pytest.raises(ValueError, match="TRs"):
        rc.substitute_response(_resp(200), 301)


# ---- plan ----------------------------------------------------------------------------------------------------------

def run_plan(argv, env):
    return rc.plan(rc.parser().parse_args(argv), env, RUNS)


def test_modules_registered_in_experiments_toml():
    text = (REPO / "pipeline" / "experiments.toml").read_text()
    for exp_id, mod in (("E5.4", "timepoints"), ("E5.5", "run_controls")):
        block = text.split(f'id = "{exp_id}"', 1)[1].split("[[experiment]]", 1)[0]
        assert re.search(rf'^module = "families\.semantic_fmri\.{mod}"$', block, re.M)
        assert (FAM / f"{mod}.py").is_file()


def test_no_option_trips_bench_run_filters():
    def abbrev(name, target, n):  # crates/bench-cli/src/config.rs
        return len(name) >= n and target.startswith(name)
    longs = [s[2:] for act in rc.parser()._actions for s in act.option_strings if s.startswith("--")]
    for name in longs:
        assert not abbrev(name, "gpu", 1) and not abbrev(name, "device", 1), name
        assert not (abbrev(name, "jobs", 1) or abbrev(name, "n-jobs", 3) or abbrev(name, "n_jobs", 3)), name


def test_plan_under_bench_runs_both_controls_through_run_gpu_sh():
    steps = run_plan(["--subjects", "S1", "--source-experiment", "E5.2"], SYNAPTEXT_ENV)
    gpu_steps, (rec_env, rec_cmd) = steps[:-1], steps[-1]
    assert [c[6] for _, c in gpu_steps] == [str(FAM / "run_controls.py"), "evaluate_predictions.py"] * 2
    assert [c[c.index("--out") + 1] for _, c in gpu_steps[::2]] == [
        str(RUNS / "controls" / "S1" / "shuffle"), str(RUNS / "controls" / "S1" / "substitute")]
    for e, c in gpu_steps:
        assert c[:2] == ["bash", str(FAM / "run_gpu.sh")] and c[2:4] == ["4", "4096"]  # granted card and peak
        ctl = Path(c[4]).parent
        assert ctl.parent == RUNS / "controls" / "S1" and ctl.name in rc.CONTROLS
        # every output of a control lands in its own dir, never in E5.2/E5.3's results/ or scores/
        assert e == {"SEMDEC_RESULT_DIR": str(ctl / "results"), "SEMDEC_SCORE_DIR": str(ctl / "scores")}
    evals = [c for _, c in gpu_steps if "evaluate_predictions.py" in c]
    assert len(evals) == 2 and all(c[-2:] == ["--null", "200"] and TASK in c for c in evals)
    decodes = [c for _, c in gpu_steps if "_decode" in c]
    assert [c[c.index("--control") + 1] for c in decodes] == ["shuffle", "substitute"]
    assert all(c[c.index("--seed") + 1] == "0" for c in decodes)
    assert rec_env == {} and rec_cmd[1:3] == [str(FAM / "run_controls.py"), "_record"]
    assert rec_cmd[rec_cmd.index("--run-id") + 1].endswith("-controls-s1")
    assert rec_cmd[rec_cmd.index("--source-experiment") + 1] == "E5.2"


def test_plan_by_hand_one_control_one_stage():
    steps = run_plan(["--subjects", "S2", "--card", "3", "--controls", "substitute", "--stage", "decode",
                      "--seed", "5", "--substitute-story", "avatar"], {})
    assert len(steps) == 1
    e, c = steps[0]
    assert c[2:4] == ["3", str(rt.gpu_mem_mib("E5.5"))]  # by hand: E5.5's gpu_mem_mib is the default peak
    assert c[c.index("--seed") + 1] == "5" and c[c.index("--substitute-story") + 1] == "avatar"
    steps = run_plan(["--subjects", "S2", "S3", "--stage", "record", "--source-experiment", "E5.3"], {})  # CPU: no card
    assert [c[c.index("--subject") + 1] for _, c in steps] == ["S2", "S3"]


def test_plan_another_seed_gets_its_own_dirs_and_run_id():
    steps = run_plan(["--subjects", "S2", "--seed", "2", "--source-experiment", "E5.3"], SYNAPTEXT_ENV)
    gpu_steps, (_, rec_cmd) = steps[:-1], steps[-1]
    seed_dir = RUNS / "controls" / "S2" / "seed2"
    assert [c[c.index("--out") + 1] for _, c in gpu_steps[::2]] == [str(seed_dir / "shuffle"),
                                                                     str(seed_dir / "substitute")]
    for e, c in gpu_steps:  # run dirs and redirected outputs of seed 2 stay under seed2/, never seed 0's dirs
        assert Path(c[4]).parent.parent == seed_dir and Path(e["SEMDEC_RESULT_DIR"]).parent.parent == seed_dir
    assert all(c[c.index("--seed") + 1] == "2" for _, c in gpu_steps if "_decode" in c)
    assert rec_cmd[rec_cmd.index("--seed") + 1] == "2"
    assert rec_cmd[rec_cmd.index("--run-id") + 1].endswith("-controls-s2-seed2")
    # seed 0 keeps the layout the pre-registered run used (its run state is restored from it)
    assert rc.control_dir(RUNS, "S2", "shuffle", 0) == rc.control_dir(RUNS, "S2", "shuffle") \
        == RUNS / "controls" / "S2" / "shuffle"


def test_extra_seeds_pick_the_stories_stated_before_the_run():
    """E5.5's exploratory seeds 1-3 (added after the pre-registered seed-0 result) use seed 0's rule unchanged:
    default_rng(seed) over the TRs and over the substitute candidates. The candidates are the 63 that the seed-0
    runs recorded for S2 and S3; the stories below were stated in the PR before the seeds ran."""
    res = REPO / "results" / "semantic_fmri" / "tang2023_controls"
    for name, subj in (("20261210T035537Z-controls-s2.json", "S2"), ("20261210T041758Z-controls-s3.json", "S3")):
        r = json.loads((res / name).read_text())[subj]
        sub, sh = r["substitute"]["control"], r["shuffle"]["control"]
        pool, n_trs = sub["candidates"], sh["original_shape"][0]
        assert len(pool) == 63 and n_trs == 291
        counts = {s: n_trs for s in pool} | {TASK: n_trs}
        picks = [rc.pick_substitute(counts, TASK, n_trs, seed) for seed in range(4)]
        assert picks[0] == sub["substitute_story"] == "thepostmanalwayscalls"  # matches the recorded seed 0
        assert picks[1:] == ["lifeanddeathontheoregontrail", "thefreedomridersandme", "thecurse"]
        _, perm = rc.shuffle_trs(np.zeros((n_trs, 1)), 0)
        assert perm[:10].tolist() == sh["permutation_head"]  # and its TR permutation


def test_a_record_needs_the_experiment_whose_models_decoded():
    """The old plan ran record and all without it, and every record then said "the subject's E5.2/E5.3 models"."""
    for stage in ("record", "all"):
        with pytest.raises(SystemExit, match="--source-experiment is required"):
            run_plan(["--subjects", "S1", "--stage", stage], SYNAPTEXT_ENV)
    for stage in ("decode", "evaluate"):  # these write no record
        assert len(run_plan(["--subjects", "S1", "--stage", stage], SYNAPTEXT_ENV)) == 2
    with pytest.raises(SystemExit):  # argparse: E5.5 is not an experiment that fits models
        run_plan(["--subjects", "S1", "--source-experiment", "E5.5"], SYNAPTEXT_ENV)


def test_plan_refusals():
    with pytest.raises(SystemExit, match="--card"):
        run_plan(["--subjects", "S1", "--source-experiment", "E5.2"], {})
    with pytest.raises(SystemExit, match="differs"):
        run_plan(["--subjects", "S1", "--card", "0", "--source-experiment", "E5.2"], SYNAPTEXT_ENV)
    with pytest.raises(SystemExit, match="one subject"):
        run_plan(["--subjects", "S1", "S2", "--run-id", "x", "--card", "1"], {})
    with pytest.raises(SystemExit, match="another story"):
        run_plan(["--subjects", "S1", "--card", "1", "--substitute-story", TASK], {})
    with pytest.raises(SystemExit, match="--seed"):
        run_plan(["--subjects", "S1", "--card", "1", "--seed", "-1"], {})


def test_dry_run_smoke():
    env = {k: v for k, v in os.environ.items() if not k.startswith("SYNAPTEXT_GPU") and k != "SYNAPTEXT_JOB_ID"}
    r = subprocess.run([sys.executable, "-m", "families.semantic_fmri.run_controls", "--subjects", "S1", "--card", "0",
                        "--source-experiment", "E5.2", "--dry-run"],
                       cwd=REPO, env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    lines = [line for line in r.stdout.splitlines() if line.startswith("[run_controls] ")]
    assert len(lines) == 5  # (decode, evaluate) x 2 controls, then one record
    assert all("run_gpu.sh 0 " in line for line in lines[:4]) and " _record " in lines[4]


# ---- record --------------------------------------------------------------------------------------------------------

def test_control_verdict():
    below, ok = rc.control_verdict({"wer": {"z": 0.3}, "bleu1": {"z": -1.0}, "meteor": {"z": 1.99},
                                    "bertscore": {"z": 2.0}})
    assert below == {"wer": True, "bleu1": True, "meteor": True, "bertscore": False} and ok is False
    assert rc.control_verdict({"wer": {"z": None}}) == ({"wer": False}, False)
    assert rc.control_verdict({"wer": {"z": 1.0}})[1] is True


def _score_file(path, story_offset, n_null=50, n_win=6, seed=0):
    """Score file shaped like patched evaluate_predictions.py output; the story score is the null mean + offset."""
    rng = np.random.default_rng(seed)
    ws, ss, wn, sn = {}, {}, {}, {}
    for m in rec.METRICS:
        k = (TASK, m)
        wn[k] = rng.uniform(0, 1, (n_null, n_win))
        sn[k] = wn[k].mean(1)
        ss[k] = sn[k].mean() + story_offset * sn[k].std()
        ws[k] = np.full(n_win, ss[k])
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, window_scores=np.array(ws, dtype=object), story_scores=np.array(ss, dtype=object),
             window_null_scores=np.array(wn, dtype=object), story_null_scores=np.array(sn, dtype=object),
             n_null=n_null)


def test_record_end_to_end(tmp_path):
    runs = tmp_path / "runs"
    for c, offset in (("shuffle", 0.5), ("substitute", 3.0)):  # substitute stays above the null: fails
        d = rc.control_dir(runs, "S1", c)
        _score_file(d / "scores" / "S1" / "perceived_speech" / f"{TASK}.npz", offset)
        (d / "control.json").write_text(json.dumps({"control": c, "seed": 0}))
    assert rc.main(["_record", "--subject", "S1", "--controls", "shuffle", "substitute", "--runs", str(runs),
                    "--source-experiment", "E5.6", "--run-id", "t1", "--results-root", str(tmp_path / "res"),
                    "--note", "n"]) == 0
    r = json.loads((tmp_path / "res" / "semantic_fmri" / "tang2023_controls" / "t1.json").read_text())
    assert r["method"] == "tang2023_controls" and r["notes"] == ["n"] and r["uncontrolled"] is None
    assert r["source_experiment"] == "E5.6"  # the caller's: the old text named E5.2/E5.3 for S1's E5.6 models too
    assert "the subject's E5.6 models" in r["pipeline"] and "E5.2/E5.3" not in r["pipeline"]
    sh, sub = r["S1"]["shuffle"], r["S1"]["substitute"]
    assert sh["control"] == {"control": "shuffle", "seed": 0} and sh["n_null"] == 50
    assert all(m["z"] == pytest.approx(0.5, abs=1e-3) for m in sh["metrics"].values()) and sh["falls_to_null"]
    assert all(m["z"] == pytest.approx(3.0, abs=1e-3) for m in sub["metrics"].values()) and not sub["falls_to_null"]
    assert r["passed"] is False and r["comparison"] == [] and r["seed"] == 0
    # seed 0 is the pre-registered run: E5.5's criterion and its result, in the pre-registered records' layout (which
    # had no top-level "seed" and no "source_experiment", added later) and with their criterion string
    pre = json.loads((REPO / "results" / "semantic_fmri" / "tang2023_controls" /
                      "20261210T035537Z-controls-s2.json").read_text())
    # (records no longer name the machine they ran on: "host" later left synaptext/records.py)
    assert [k for k in r if k not in ("seed", "source_experiment")] == [
        k if k != "S2" else "S1" for k in pre if k != "host"]
    assert r["criterion"] == pre["criterion"] == rc.CRITERION and "exploratory" not in r


def test_record_of_another_seed(tmp_path):
    runs = tmp_path / "runs"
    for c in rc.CONTROLS:
        d = rc.control_dir(runs, "S2", c, 3)
        _score_file(d / "scores" / "S2" / "perceived_speech" / f"{TASK}.npz", 0.5)
        (d / "control.json").write_text(json.dumps({"control": c, "seed": 3}))
    args = ["_record", "--subject", "S2", "--controls", *rc.CONTROLS, "--runs", str(runs),
            "--source-experiment", "E5.3", "--results-root", str(tmp_path / "res")]
    assert rc.main(args + ["--seed", "3", "--run-id", "t3"]) == 0
    r = json.loads((tmp_path / "res" / "semantic_fmri" / "tang2023_controls" / "t3.json").read_text())
    # exploratory: no result under E5.5's criterion (docs/experiments.md's E5.5 sub-line); the per-control descriptions
    # stay. Every z here is 0.5, so a result would have been "passed".
    assert r["seed"] == 3 and r["exploratory"] is True and r["passed"] is None
    assert r["criterion"] == rc.CRITERION_EXPLORATORY and r["criterion"].startswith("none: exploratory")
    assert "EXPERIMENTS.md E5.5)" not in r["criterion"]
    assert all(v["falls_to_null"] is True and all(v["z_below_2"].values()) for v in r["S2"].values())
    assert all(v["control"]["seed"] == 3 for v in r["S2"].values())
    assert list(r).index("exploratory") == list(r).index("seed") + 1
    with pytest.raises(FileNotFoundError):  # seed 0's dirs were never written here
        rc.main(args + ["--run-id", "t0"])
    other = json.dumps({"control": "shuffle", "seed": 1})
    (rc.control_dir(runs, "S2", "shuffle", 3) / "control.json").write_text(other)
    with pytest.raises(SystemExit, match="has seed 1, expected 3"):  # a dir written by another seed's decode
        rc.main(args + ["--seed", "3", "--run-id", "t4"])


def test_evaluate_refuses_a_dir_of_another_seed(tmp_path, monkeypatch):
    """--stage evaluate scores the decode in the control dir of --seed: it refuses a dir that has no decode, or
    whose control.json names another seed, before anything runs."""
    runs = tmp_path / "semantic_fmri"
    argv = ["--subjects", "S2", "--seed", "2", "--card", "0", "--stage", "evaluate"]
    a = rc.parser().parse_args(argv)
    with pytest.raises(SystemExit, match="seed None, expected 2"):  # no decode of seed 2 yet
        rc.check_seed_of_dirs(a, runs)
    for c in rc.CONTROLS:
        d = rc.control_dir(runs, "S2", c, 2)
        d.mkdir(parents=True)
        (d / "control.json").write_text(json.dumps({"control": c, "seed": 2}))
    rc.check_seed_of_dirs(a, runs)  # the decode of seed 2 wrote both dirs: fine
    (rc.control_dir(runs, "S2", "substitute", 2) / "control.json").write_text(json.dumps({"seed": 0}))
    with pytest.raises(SystemExit, match="seed 0, expected 2"):
        rc.check_seed_of_dirs(a, runs)
    # main() runs the check for --stage evaluate before any step; a dry run only prints the plan
    for k in [k for k in os.environ if k.startswith("SYNAPTEXT_GPU") or k == "SYNAPTEXT_JOB_ID"]:
        monkeypatch.delenv(k)
    monkeypatch.setenv("SYNAPTEXT_RUNS", str(tmp_path))
    with pytest.raises(SystemExit, match="seed 0, expected 2"):
        rc.main(argv)
    assert rc.main(argv + ["--dry-run"]) == 0
