"""E4.5, brainmagick side: the re-scoring of saved probabilities (candidate_sweep), patch 03's two controls as
the diff adds them, the variants run_brainmagick trains, the E4.5 aggregate (run_e45_brainmagick) and its pipeline.

One test needs brainmagick's env (bm_launch.py sweep on files written as run_eval_probs.py writes them) and is skipped
elsewhere; the E4.5 pipeline runs it on the node before any training (stage e45-tests).
"""
import json
import os
import re
import subprocess
from bisect import bisect_right
from pathlib import Path

import numpy as np
import pytest

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

from families.listening_meg import candidate_sweep as cs
from families.listening_meg import check_e45_patch as chk
from families.listening_meg import run_brainmagick as rb
from families.listening_meg import run_e45_brainmagick as e45

REPO = Path(__file__).resolve().parents[1]
PATCH = REPO / "families/listening_meg/patches/brainmagick_03_e45_controls.diff"
PIPE = REPO / "pipeline/pipelines/e45_brainmagick.toml"
_BENCH_ROOT = Path(os.environ.get("SYNAPTEXT_ROOT", "/nonexistent"))
_BM_PY = _BENCH_ROOT / "envs" / "listening_meg_bm" / "bin" / "python"


# ---- candidate_sweep -------------------------------------------------------------------------------------------

def probs_case(n=600, v=120, hit=0.6, seed=0):
    """Softmax rows over v candidates; each candidate is the truth of n / v samples; `hit` of them get a large bump."""
    rng = np.random.RandomState(seed)
    col = np.arange(n) % v
    logits = rng.randn(n, v)
    right = rng.rand(n) < hit
    logits[np.arange(n)[right], col[right]] += 8
    p = np.exp(logits)
    return (p / p.sum(1, keepdims=True)).astype(np.float32), col


def naive_topk(probs, col, k):
    return float(np.mean([c in np.argsort(-row)[:k] for row, c in zip(probs, col)]))


def test_full_set_is_upstream_topk_without_ties_and_its_null_sits_at_chance():
    probs, col = probs_case()
    out = cs.full_set(probs, col, 50, np.random.RandomState(1))
    assert out["tied_samples"] == 0
    assert out["top1"] == pytest.approx(naive_topk(probs, col, 1)) and out["top10"] == pytest.approx(naive_topk(probs, col, 10))
    assert out["top1"] > 0.5
    assert out["null"]["top1"]["p"] == pytest.approx(1 / 51)
    assert out["null"]["top1"]["null_mean"] == pytest.approx(1 / 120, abs=0.006)
    assert out["null"]["top10"]["null_mean"] == pytest.approx(10 / 120, abs=0.02)
    assert (out["chance_top1"], out["chance_top10"]) == (1 / 120, 10 / 120)


def test_ties_count_as_their_expectation():
    probs = np.array([[0.4, 0.4, 0.2], [0.2, 0.2, 0.6], [0.3, 0.3, 0.4]], np.float32)
    col = np.array([0, 0, 2])
    # sample 0: true ties with one other at the top: top-1 1/2; sample 1: one above, one tie: top-1 0; sample 2: hit
    s, ties = cs.score(probs, np.arange(3), None, col, ks=(1, 2))
    assert ties == 2
    assert s[1] == pytest.approx((0.5 + 0 + 1) / 3)
    assert s[2] == pytest.approx((1 + 0.5 + 1) / 3)


def test_each_sample_meets_its_true_segment_and_n_minus_1_others():
    # 3 samples over 4 candidates; first = columns {1, 2}, rest = {1}
    probs = np.array([[0.1, 0.5, 0.3, 0.1],     # truth 0, not in first: ranked among {1} + itself -> miss at 1
                      [0.1, 0.2, 0.6, 0.1],     # truth 2, in first: ranked among {1, 2} -> hit
                      [0.4, 0.1, 0.1, 0.4]],    # truth 3, not in first: {1} + itself -> hit
                     np.float32)
    s, ties = cs.score_sets(probs, np.array([0, 2, 3]), np.array([1, 2]), np.array([1]), ks=(1, 2))
    assert s[1] == pytest.approx(2 / 3) and s[2] == 1.0 and ties == 0
    tie = np.array([[0.1, 0.5, 0.3, 0.5]], np.float32)                   # truth 3 ties with column 1
    s, ties = cs.score_sets(tie, np.array([3]), np.array([1, 2]), np.array([1]), ks=(1,))
    assert s[1] == 0.5 and ties == 1


def test_a_subset_ranks_only_among_its_own_candidates():
    # sample 0's truth is column 0, beaten by column 1; drop column 1 from the set and it is a hit
    probs = np.array([[0.3, 0.6, 0.1], [0.1, 0.2, 0.7]], np.float32)
    col = np.array([0, 2])
    s, _ = cs.score(probs, np.array([0]), np.array([0, 2]), np.array([0]), ks=(1,))
    assert s[1] == 1.0
    s, _ = cs.score(probs, np.array([0]), None, np.array([0]), ks=(1,))
    assert s[1] == 0.0


def test_size_sweep_draws_subsets_and_the_full_size_is_the_full_set():
    probs, col = probs_case()
    rows = cs.size_sweep(probs, col, [10, 50, 120, 200], 20, np.random.RandomState(3))
    assert [r["N"] for r in rows] == [10, 50, 120, 200]
    assert "skipped" in rows[3] and rows[2]["draws"] == 1 and rows[2]["top1_sd"] is None
    full = cs.full_set(probs, col, 1, np.random.RandomState(0))
    assert rows[2]["top1_mean"] == pytest.approx(full["top1"])
    assert all(r["n_samples"] == 600 for r in rows[:3])                       # every sample in every draw
    assert rows[0]["chance_top10"] == 1.0 and rows[1]["chance_top1"] == 1 / 50
    assert rows[1]["null_top1_mean"] == pytest.approx(1 / 50, abs=0.02)
    assert rows[1]["p_top1_paired"] == pytest.approx(1 / 21)


def test_a_paired_draw_that_ties_the_score_up_to_rounding_counts_in_p(monkeypatch):
    """0.1 + 0.2 is one rounding step above 0.3. The old `q >= o` lost such a tie and gave p = 1 / 6."""
    probs, col = probs_case()
    values = iter([0.1 + 0.2, 0.3] * 5)  # per draw: the true pairs' score, then the shuffled pairs'
    monkeypatch.setattr(cs, "score_sets", lambda *a: ({k: v for v in [next(values)] for k in cs.KS}, 0))
    [row] = cs.size_sweep(probs, col, [10], 5, np.random.RandomState(0))
    assert row["draws"] == 5 and [row[f"p_top{k}_paired"] for k in cs.KS] == [1.0] * len(cs.KS)


def test_groups_split_the_full_set_and_weight_back_to_it():
    probs, col = probs_case()
    groups = np.arange(600) % 3
    out = cs.by_group(probs, col, groups, 20, np.random.RandomState(0))
    assert sorted(out) == ["0", "1", "2"] and all(v["n_samples"] == 200 for v in out.values())
    full = cs.full_set(probs, col, 1, np.random.RandomState(0))
    assert e45.weighted(out, [0, 1, 2], 1) == pytest.approx(full["top1"])
    assert all(v["null"]["top1"]["p"] == pytest.approx(1 / 21) for v in out.values())


def test_target_columns_maps_hashes_and_refuses_strangers_and_repeats():
    vocab = np.array([70, 10, 50], np.int64)
    assert cs.target_columns(vocab, np.array([50, 70, 10, 10])).tolist() == [2, 0, 1, 1]
    with pytest.raises(ValueError, match="not among"):
        cs.target_columns(vocab, np.array([50, 99]))
    with pytest.raises(ValueError, match="repeat"):
        cs.target_columns(np.array([1, 1, 2]), np.array([1]))


def test_evaluate_is_fixed_by_its_seed_and_shares_subsets_between_models_of_one_seed():
    probs, col = probs_case()
    vocab = (np.arange(120) + 10 ** 12) * 7919
    a = cs.evaluate(probs, vocab, vocab[col], [50], 10, 10, 2036, groups=np.arange(600) % 2)
    b = cs.evaluate(probs, vocab, vocab[col], [50], 10, 10, 2036, groups=np.arange(600) % 2)
    assert a == b and sorted(a["groups"]) == ["0", "1"]
    c = cs.evaluate(probs, vocab, vocab[col], [50], 10, 10, 2037)
    assert c["sizes"][0]["top1_mean"] != a["sizes"][0]["top1_mean"]


# ---- patch 03, as the diff adds it ---------------------------------------------------------------------------

def added_block(first: str) -> str:
    """The run of added lines starting at `first`, exactly as in the diff."""
    lines = PATCH.read_text().splitlines()
    i = next(k for k, l in enumerate(lines) if l.startswith("+" + first))
    j = next(k for k in range(i, len(lines)) if not lines[k].startswith("+"))
    return "\n".join(l[1:] for l in lines[i:j])


class StandInConcat:
    """torch.utils.data.ConcatDataset's index arithmetic (datasets, cumulative_sizes, __len__, __getitem__)."""

    def __init__(self, datasets):
        self.datasets = list(datasets)
        self.cumulative_sizes, n = [], 0
        for d in self.datasets:
            n += len(d)
            self.cumulative_sizes.append(n)

    def __len__(self):
        return self.cumulative_sizes[-1]

    def __getitem__(self, idx):
        d = bisect_right(self.cumulative_sizes, idx)
        return self.datasets[d][idx - (self.cumulative_sizes[d - 1] if d else 0)]


def patched_namespace():
    import bisect
    import typing as tp
    ns = {"ConcatDataset": StandInConcat, "np": np, "bisect": bisect, "tp": tp}
    exec(compile(added_block("class ShuffledPairing(ConcatDataset):"), str(PATCH), "exec"), ns)
    return ns


def test_patch_03_controls_on_fake_datasets():
    ns = patched_namespace()
    chk.check_shuffled_pairing(ns["ShuffledPairing"], StandInConcat)
    chk.check_hold_out(ns["hold_out_subjects"])


def test_patch_03_touches_the_dataset_its_config_and_the_scalers_only_and_is_off_by_default():
    text = PATCH.read_text()
    assert re.findall(r"^diff --git a/(\S+)", text, re.M) == ["bm/conf/config.yaml", "bm/dataset.py", "bm/norm.py",
                                                            "bm/solver.py"]
    added = [l[1:] for l in text.splitlines() if l.startswith("+") and not l.startswith("+++")]
    assert any(l.startswith("  shuffle_pairing_seed: -1 ") for l in added)
    assert any(l.startswith("  test_subjects: []") for l in added)
    assert "        shuffle_pairing_seed: int = -1," in added
    assert "        test_subjects: tp.Optional[tp.Sequence[str]] = None," in added
    assert "    if test_subjects:" in added and "    if shuffle_pairing_seed >= 0:" in added
    assert [l for l in added if re.match(r"(import|from)\s", l)] == ["import bisect"]
    # the held recordings' MEG scalers: fit only when hold_out_subjects left some (test_subjects), and every test
    # recording must have a scaler before training starts (a recording without one fails at the first test pass)
    assert "    def fit_meg(self, loaders: tp.Sequence[tp.Iterable[DataLoader]]):" in added
    assert "        if scaler_only:" in added
    assert '            raise ValueError(f"test recordings {missing} have no MEG scaler")' in added
    assert "    splits[0].scaler_only_datasets = scaler_only   # read by Solver._fit_scaler; empty unless test_subjects" \
        in added


# ---- run_brainmagick variants ----------------------------------------------------------------------------------

def test_the_folds_split_the_27_participants_into_three_of_nine():
    folds = rb.HELDOUT_FOLDS
    assert sorted(u for f in folds.values() for u in f) == [f"{i:02d}" for i in range(1, 28)]
    assert [len(f) for f in folds.values()] == [9, 9, 9]
    assert folds[0][:3] == ["01", "04", "07"] and folds[2][-1] == "27"


def test_variants_switch_one_control_on_e44s_configuration():
    v = rb.VARIANTS
    assert sorted(v) == ["heldout_f0", "heldout_f1", "heldout_f2", "no_subject_layers", "shuffled_pairing"]
    assert v["shuffled_pairing"] == ["dset.shuffle_pairing_seed=0"]
    assert v["no_subject_layers"] == ["simpleconv.subject_layers=false"]
    assert v["heldout_f1"] == ["simpleconv.subject_layers=false",
                               "dset.test_subjects=['02','05','08','11','14','17','20','23','26']"]
    assert sorted(e45.variant_values()) == sorted(v)


@pytest.mark.parametrize("argv,ok", [
    (["--variant", "heldout_f0", "--resume", "R", "--no-record"], True),
    (["--variant", "heldout_f0", "--resume", "R", "--no-record", "--stage", "train"], True),
    (["--variant", "heldout_f0", "--resume", "R"], False),
    (["--variant", "heldout_f0", "--no-record"], False),
    (["--variant", "heldout_f0", "--resume", "R", "--no-record", "--stage", "prepare"], False),
    (["--variant", "heldout_f0", "--resume", "R", "--no-record", "--study", "brennan2019"], False),
    (["--variant", "heldout_f0", "--resume", "R", "--no-record", "--smoke"], False),
    ([], True),
])
def test_a_variant_runs_only_inside_an_e45_run(argv, ok):
    args = rb.parser().parse_args(argv)
    if ok:
        rb.check_variant(args)
    else:
        with pytest.raises(SystemExit):
            rb.check_variant(args)


def test_the_series_now_ends_with_patch_03():
    assert rb.PATCHES[-1] == "families/listening_meg/patches/brainmagick_03_e45_controls.diff"


# ---- run_e45_brainmagick ---------------------------------------------------------------------------------------

def sweep_out(top1, top10, n_cand=1428, groups=None, null_top1=0.0007):
    full = {"n_samples": 1000, "n_candidates": n_cand, "tied_samples": 0, "top1": top1, "top10": top10,
            "chance_top1": 1 / n_cand, "chance_top10": 10 / n_cand,
            "null": {"top1": {"observed": top1, "null_mean": null_top1, "null_max": 2 * null_top1, "p": 1 / 101},
                     "top10": {"observed": top10, "null_mean": 0.007, "null_max": 0.008, "p": 1 / 101}}}
    sizes = [{"N": n, "draws": 100, "n_samples": 1000, "top1_mean": top1, "top1_sd": 0.01, "top10_mean": top10,
              "top10_sd": 0.01, "chance_top1": 1 / n, "chance_top10": min(1, 10 / n), "null_top1_mean": 1 / n,
              "null_top10_mean": 10 / n, "p_top1_paired": 0.01, "p_top10_paired": 0.01} for n in e45.SIZES]
    g = {str(i): {"n_samples": 10, "tied_samples": 0, "top1": top1, "top10": top10, "null": full["null"]}
         for i in (groups if groups is not None else range(27))}
    return {"full": full, "sizes": sizes, "groups": g, "upstream_topk": {"top1": top1, "top10": top10}}


def result(top1, top10, n_cand=1428):
    return {"sig": "abc", "top1": top1, "top5": top1, "top10": top10, "n_test_samples": 1000, "n_candidates": n_cand,
            "null": {"top1": {"p": 0.001}}, "train_secs": 1, "epochs_run": 11}


def controls(shuffled_top1=0.0007, folds=None):
    folds = folds or {k: [rb.GWILLIAMS_UIDS.index(u) for u in us] for k, us in rb.HELDOUT_FOLDS.items()}
    ctl = {"shuffled_pairing": sweep_out(shuffled_top1, 0.007), "no_subject_layers": sweep_out(0.3, 0.6)}
    ctl.update({f"heldout_f{k}": sweep_out(0.05, 0.2, groups=ids) for k, ids in folds.items()})
    res = {"shuffled_pairing": result(shuffled_top1, 0.007), "no_subject_layers": result(0.3, 0.6)}
    res.update({f"heldout_f{k}": result(0.05, 0.2) for k in folds})
    return ctl, res


def test_summarise_passes_when_both_shuffled_controls_stay_below_twice_chance():
    e44 = {s: sweep_out(0.40, 0.70) for s in (2036, 2037, 2038)}
    ctl, res = controls()
    body = e45.summarise(e44, ctl, res)
    assert body["criterion_threshold_top1"] == pytest.approx(2 / 1428)
    assert body["passed"] is True
    # the old text said that the MEG-XL side "is not yet run"; its record is in the directory named now
    scope, megxl = body["passed_scope"], "results/listening_meg/megxl_word_retrieval_controls/"
    assert scope.startswith("brainmagick side of E4.5 only") and megxl in scope and "not yet run" not in scope
    assert list((REPO / megxl).glob("*.json"))
    h = body["controls"]["participant_heldout"]
    assert h["all_folds_sample_weighted"]["top1"] == pytest.approx(0.05)
    f0 = h["folds"]["heldout_f0"]
    assert f0["test_participants"] == rb.HELDOUT_FOLDS[0]
    assert f0["within_participant_same_samples"]["e44_paper_config_mean_of_seeds"]["top1"] == pytest.approx(0.40)
    assert sorted(f0["per_participant"]) == rb.HELDOUT_FOLDS[0]
    assert [r["N"] for r in body["controls"]["candidate_set_size"]["e44_mean_of_seeds"]] == e45.SIZES


def test_summarise_fails_the_criterion_on_a_shuffled_model_at_twice_chance():
    e44 = {s: sweep_out(0.40, 0.70) for s in (2036, 2037, 2038)}
    ctl, res = controls(shuffled_top1=2 / 1428)
    assert e45.summarise(e44, ctl, res)["passed"] is False
    e44[2037] = sweep_out(0.40, 0.70, null_top1=0.0015)        # a test-time null mean above 2 / 1428
    ctl, res = controls()
    assert e45.summarise(e44, ctl, res)["passed"] is False


def test_summarise_refuses_a_fold_whose_test_samples_are_other_participants():
    e44 = {s: sweep_out(0.40, 0.70) for s in (2036, 2037, 2038)}
    folds = {k: [rb.GWILLIAMS_UIDS.index(u) for u in us] for k, us in rb.HELDOUT_FOLDS.items()}
    folds[1] = folds[1][:-1] + [0]
    ctl, res = controls(folds=folds)
    with pytest.raises(SystemExit, match="heldout_f1"):
        e45.summarise(e44, ctl, res)


def test_check_same_refuses_a_rescoring_that_disagrees_with_the_evaluation():
    sw = sweep_out(0.4, 0.7)
    e45.check_same("x", sw, 0.4, 0.7, 1428)
    with pytest.raises(SystemExit, match="evaluation said"):
        e45.check_same("x", sw, 0.41, 0.7, 1428)
    with pytest.raises(SystemExit, match="evaluation said"):
        e45.check_same("x", sw, 0.4, 0.7, 1363)
    sw["full"]["top1"] = 0.402                                  # tie-aware off by more than the tied share (0)
    with pytest.raises(SystemExit, match="tied share"):
        e45.check_same("x", sw, 0.4, 0.7, 1428)


def test_e44s_eval_dirs_are_read_from_its_state_by_record():
    rec = e45.e44_record()
    assert rec["run_id"] == "20261209T045755Z-all" and rec["seeds"] == [2036, 2037, 2038]
    d = e45.e44_eval_dir(Path("/m"), rec["run_id"], 2036, rec["summary"]["per_seed"]["2036"]["sig"])
    assert str(d) == ("/m/runs/listening_meg/brainmagick_gwilliams/20261209T045755Z-all/seed2036/dora/eval/"
                      "signatures/f7a9cd64")


# ---- pipeline and step script ---------------------------------------------------------------------------------

def test_the_pipeline_trains_every_variant_once_after_the_checks_and_aggregates_them_all():
    p = tomllib.loads(PIPE.read_text())
    st = {s["name"]: s for s in p["stage"]}
    gpu = [s for s in st.values() if s.get("experiment") == "E4.5"]
    variants = [s["args"][s["args"].index("--variant") + 1] for s in gpu]
    assert sorted(variants) == sorted(rb.VARIANTS)
    for s in gpu:
        assert set(s["needs"]) >= {"e45-check", "e45-tests", "e45-prepare"}
        assert s["args"][s["args"].index("--seeds") + 1] == "2036" and "--no-record" in s["args"]
    assert set(st["e45"]["needs"]) == {s["name"] for s in gpu} | {"e45-sweep-e44"}
    assert "{env:AZ_IN_brainmagick}" in st["e45-sweep-e44"]["command"]


def test_the_step_script_reads_e44s_state_read_only_and_sets_up_through_setup_sh():
    text = (REPO / "families/listening_meg/azure_e45.sh").read_text()
    assert "\n# az-input brainmagick\n" in text and "# az-state" not in text
    code = "\n".join(l.split("#", 1)[0] for l in text.splitlines())
    assert 'bash "$HERE/setup.sh" env E4.4' in code and "megmasc_data" in code
    assert '"$BENCH" pipeline run pipeline/pipelines/e45_brainmagick.toml' in code
    assert 'ln -sfn "$local_cache" "$cache"' in code   # linked: the state sync copies files, not links


def test_experiment_e45_runs_run_brainmagick_on_one_card():
    exps = {e["id"]: e for e in tomllib.loads((REPO / "pipeline/experiments.toml").read_text())["experiment"]}
    e = exps["E4.5"]
    assert (e["module"], e["gpus"], e["methods"], e["issue"]) == (
        "families.listening_meg.run_brainmagick", 1, [rb.CONTROLS_METHOD, "megxl_word_retrieval_controls"], 170)
    # `synaptext run E4.5` gates on every listed dataset's manifest, and the node holds MEG-MASC only (job
    # silly_angle_ps1lf9qy5j stopped at that gate when libribrain was listed for the MEG-XL side's record)
    assert e["datasets"] == ["gwilliams2022"] and e["gpu_mem_mib"] == 40960


# ---- bm_launch sweep, in brainmagick's env (the node) ----------------------------------------------------------

_SWEEP_FIXTURE = r"""
import sys, numpy as np, pandas as pd, torch
d, n_seg, n = sys.argv[1], 150, 300
g = torch.Generator().manual_seed(0)
vocab = (torch.arange(n_seg) + 10 ** 12) * 7919
pos = torch.arange(n) % n_seg
logits = torch.randn(n, n_seg, generator=g)
right = torch.rand(n, generator=g) < 0.8
logits[torch.arange(n)[right], pos[right]] += 10
torch.save(torch.softmax(logits, 1), d + "/probs_segment.pth")
torch.save(vocab, d + "/vocab_segment.pth")
pd.DataFrame({"segment_hashes": vocab[pos], "subject_id": torch.arange(n) % 3,
              "subject_uid": np.array(["01-02"] * n)}).to_csv(d + "/metadata.csv")
print(float((logits.argmax(1) == pos).float().mean()))
"""


def test_bm_launch_sweep_on_files_written_as_run_eval_probs_writes_them(tmp_path):
    def has_torch(p):
        return p.exists() and subprocess.run([str(p), "-c", "import torch, pandas"], capture_output=True).returncode == 0
    if not has_torch(_BM_PY):
        if os.environ.get("SYNAPTEXT_REQUIRE_BM_CLONE") == "1":
            pytest.fail(f"{_BM_PY} has no torch")
        pytest.skip("needs envs/listening_meg_bm (torch, pandas): the E4.5 node runs it")
    exp = float(subprocess.run([str(_BM_PY), "-c", _SWEEP_FIXTURE, str(tmp_path)], capture_output=True, text=True,
                               check=True).stdout)
    out = subprocess.run([str(_BM_PY), str(REPO / "families/listening_meg/bm_launch.py"), "sweep", str(tmp_path),
                          "50,100,150,200", "20", "30", "2036"], cwd=tmp_path, capture_output=True, text=True,
                         check=True).stdout
    res = json.loads(out.strip().splitlines()[-1])
    assert res["upstream_topk"]["top1"] == pytest.approx(exp, abs=1e-6) and exp > 0.7
    assert res["full"]["top1"] == pytest.approx(exp, abs=1e-6) and res["full"]["n_candidates"] == 150
    assert res["full"]["null"]["top1"]["p"] == pytest.approx(1 / 31)
    assert [r["N"] for r in res["sizes"]] == [50, 100, 150, 200] and "skipped" in res["sizes"][3]
    assert sorted(res["groups"]) == ["0", "1", "2"]


def test_every_gpu_stage_of_the_e45_pipeline_gates_on_megmasc_only():
    """Each `experiment` stage of pipeline/pipelines/e45_brainmagick.toml runs `synaptext run <experiment>`, whose data
    gate checks the manifest of every dataset that experiment lists. The node holds MEG-MASC only, so every such stage
    must gate on gwilliams2022 alone (job silly_angle_ps1lf9qy5j's five trainings were refused when E4.5 also listed
    libribrain). `synaptext pipeline check` does not print the datasets; this reads what the gate reads."""
    pipe = tomllib.loads((REPO / "pipeline/pipelines/e45_brainmagick.toml").read_text())
    exps = {e["id"]: e for e in tomllib.loads((REPO / "pipeline/experiments.toml").read_text())["experiment"]}
    gpu = [s for s in pipe["stage"] if "experiment" in s]
    assert len(gpu) == 5
    assert {s["name"]: exps[s["experiment"]]["datasets"] for s in gpu} == {s["name"]: ["gwilliams2022"] for s in gpu}
