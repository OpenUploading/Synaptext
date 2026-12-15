"""E4.3 resume logic of run_megxl: completion markers, the per-seed skip / resume / restart decision,
one-seed invocations, and the CPU aggregate pass over finished seeds. No GPU, no dataset, no torch: upstream is
replaced by a fake that writes its output files, and the checkpoint probe by a stub."""
import platform
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from families.listening_meg import run_megxl as rx

sys.path.insert(0, os.path.dirname(__file__))
import megxl_fixtures  # noqa: E402

RUN = "20261208T000000Z-megxl"


def _fake_outputs(out, rng_seed, signal=0.8):
    """The files upstream leaves in a seed directory at the end of training: final_results.txt prints the recomputed
    metric, and the log saves best_test_predictions.npz in that best epoch (megxl_fixtures)."""
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(rng_seed)
    vocab = rng.normal(size=(70, 8)).astype(np.float32)
    labels = rng.integers(0, 70, 500)
    pred = (vocab[labels] + signal * rng.normal(size=(500, 8))).astype(np.float32)
    np.savez(out / "target_embeddings.npz", words=np.array([f"w{i}" for i in range(70)]), target_embeddings=vocab)
    np.savez(out / "best_test_predictions.npz", predicted_embeddings=pred, word_label=labels)
    np.savez(out / "best_test_random_noise_predictions.npz", word_label=labels,
             predicted_embeddings=rng.normal(size=(500, 8)).astype(np.float32))
    value = rx.balanced_topk(pred, labels, vocab)
    final, log = megxl_fixtures.upstream_text(pred, labels, vocab, out=str(out))
    (out / "final_results.txt").write_text(final)
    with open(out / "log", "a") as f:
        f.write("  Train: 790 segments (79.0%)\n  Test: 98 segments (9.8%)\n" + log +
                "hpo_launch: peak CUDA memory allocated 1000 MiB, reserved 1200 MiB\n")
    return value


def _trained(raw, pct, seed, rng_seed=None):
    """A seed upstream finished (upstream.done written), not yet summarised."""
    out = raw / rx.seed_key(pct, seed)
    value = _fake_outputs(out, seed if rng_seed is None else rng_seed)
    rx.write_atomic(out / rx.UPSTREAM_DONE, json.dumps({"secs": 123, "checkpoint": "meg-xl-med", "grad_ckpt": False,
                                                        "workers": 3, "smoke": False}))
    return out, value


def _cut_off(out, mtime_ns=2_000_000_000_000_000_000):
    """A seed cut off mid-training in a consistent state: best-epoch outputs, then checkpoint_latest.pt last."""
    out.mkdir(parents=True, exist_ok=True)
    for f in rx.BEST_FILES:
        (out / f).write_bytes(b"x")
        os.utime(out / f, ns=(mtime_ns - 10, mtime_ns - 10))
    (out / rx.LATEST).write_bytes(b"x")
    os.utime(out / rx.LATEST, ns=(mtime_ns, mtime_ns))


def _probe(epoch=6, patience_counter=2, seed=42, pct=1.0, ckpt="meg-xl-med"):
    info = {"epoch": epoch, "patience_counter": patience_counter, "best_val_epoch": 5, "patience": 10,
            "num_epochs": 50, "seed": seed, "train_pct": pct, "criss_cross_checkpoint": f"/hf/snap/{ckpt}.ckpt"}
    return lambda path: dict(info)


@pytest.fixture
def bench_env(tmp_path, monkeypatch):
    """SYNAPTEXT_* pointing into tmp_path, no bench grant, records written under tmp_path/results, and any subprocess
    (upstream, the checkpoint probe) refused unless a test installs a fake."""
    for k in ("SYNAPTEXT_JOB_ID", "SYNAPTEXT_GPU_GRANTED", "SYNAPTEXT_GPU_MEM_MIB", "SYNAPTEXT_CPU_STAGE"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("SYNAPTEXT_ROOT", str(tmp_path / "root"))
    monkeypatch.setenv("SYNAPTEXT_RUNS", str(tmp_path / "runs"))
    monkeypatch.setenv("SYNAPTEXT_DATA", str(tmp_path / "data"))
    real = rx.write_record
    monkeypatch.setattr(rx, "write_record", lambda f, m, r, p: real(f, m, r, p, root=tmp_path / "results"))

    platform.platform()   # synaptext.records.environment() reads it; on Linux the first call runs `uname -p` and caches it

    def no_subprocess(*a, **k):
        raise AssertionError(f"no subprocess may start here: {a[0] if a else k}")
    monkeypatch.setattr(rx.subprocess, "run", no_subprocess)
    return tmp_path


def _raw(tmp_path, run=RUN):
    return tmp_path / "runs" / rx.FAMILY / rx.METHOD / run


def _main(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["run_megxl", *argv])
    return rx.main()


def _record(tmp_path, run=RUN):
    return json.loads((tmp_path / "results" / rx.FAMILY / rx.METHOD / f"{run}.json").read_text())


# ---- markers ----

def test_write_atomic_replaces_the_whole_file_and_leaves_no_temporary(tmp_path):
    p = tmp_path / "m.json"
    rx.write_atomic(p, "old")
    rx.write_atomic(p, "new")
    assert p.read_text() == "new" and [x.name for x in tmp_path.iterdir()] == ["m.json"]


def test_write_atomic_cut_off_before_the_rename_keeps_the_old_file(tmp_path, monkeypatch):
    p = tmp_path / "m.json"
    rx.write_atomic(p, "old")

    class Killed(BaseException):
        pass

    def killed(*a):
        raise Killed  # the process dies between writing the temporary file and the rename
    monkeypatch.setattr(rx.os, "replace", killed)
    with pytest.raises(Killed):
        rx.write_atomic(p, "new")
    assert p.read_text() == "old" and [x.name for x in tmp_path.iterdir()] == ["m.json"]


def test_seed_status_counts_only_a_complete_summary_as_finished(tmp_path):
    out = tmp_path / "pct1_seed42"
    out.mkdir()
    assert rx.seed_status(out) == "train"
    (out / rx.SEED_DONE).write_text('{"complete": true, "' + rx.METRIC + '": 0.6')  # cut off mid-write
    assert rx.seed_status(out) == "train"
    (out / rx.SEED_DONE).write_text(json.dumps({rx.METRIC: 0.6}))  # no completion flag
    assert rx.seed_status(out) == "train"
    (out / rx.SEED_DONE).unlink()
    (out / f".{rx.SEED_DONE}.tmp.123").write_text(json.dumps({"complete": True, rx.METRIC: 0.6}))  # never renamed
    assert rx.seed_status(out) == "train"
    (out / rx.UPSTREAM_DONE).write_text("{}")
    assert rx.seed_status(out) == "train", "upstream.done without final_results.txt is not a finished upstream run"
    (out / "final_results.txt").write_text(f"{rx.METRIC}: 0.6000\n")
    assert rx.seed_status(out) == "trained"
    rx.write_atomic(out / rx.SEED_DONE, json.dumps({"complete": True, rx.METRIC: 0.6}))
    assert rx.seed_status(out) == "done"


def test_finish_seed_writes_the_marker_and_its_null_does_not_depend_on_other_seeds(tmp_path):
    out, value = _trained(tmp_path, 1.0, 43)
    a = rx.finish_seed(out, 1.0, 43, 50)
    assert rx.seed_status(out) == "done" and rx.load_seed_summary(out)[rx.METRIC] == pytest.approx(value)
    assert a["secs"] == 123 and a["config"]["checkpoint"] == "meg-xl-med" and a["resumed"] is False
    assert a["peak_cuda"] == {"allocated_mib": 1000, "reserved_mib": 1200}
    other, _ = _trained(tmp_path, 1.0, 42)
    rx.finish_seed(other, 1.0, 42, 50)  # another seed summarised in between
    b = rx.finish_seed(out, 1.0, 43, 50)
    assert b["label_permutation_null"] == a["label_permutation_null"]


def test_a_seed_summarised_under_the_old_tolerance_has_its_provenance_checked(tmp_path):
    raw = tmp_path / "run"
    out, _ = _trained(raw, 1.0, 43)
    rx.finish_seed(out, 1.0, 43, 20)
    summary = rx.load_seed_summary(out)  # as stored on disk
    prov = summary.pop("provenance")
    rx.write_atomic(out / rx.SEED_DONE, json.dumps(summary))  # the layout of a seed summarised under 0.002
    runs, missing = rx.collect_seeds(raw, [1.0], [43], 20)
    assert missing == [] and runs[rx.seed_key(1.0, 43)]["provenance"] == prov and prov["same_epoch"]
    with open(out / "log", "a") as f:  # a later epoch that saved the npz and was not the one final_results prints
        f.write("Epoch 9/50\n[x][__main__][INFO] - Saved prediction embeddings artifact: "
                f"{out}/best_test_predictions.npz\n")
    with pytest.raises(SystemExit, match="saved last in epoch 9"):
        rx.collect_seeds(raw, [1.0], [43], 20)


def test_attempts_in_the_seed_summary_name_no_machine(tmp_path):
    out, _ = _trained(tmp_path, 1.0, 44)
    rx.log_attempt(out, {"mode": "fresh", "host": "node-1", "pid": 7})
    assert rx.finish_seed(out, 1.0, 44, 20)["attempts"] == [{"mode": "fresh", "pid": 7}]


def test_peak_cuda_is_the_maximum_over_the_attempts_of_a_resumed_seed(tmp_path):
    (tmp_path / "log").write_text("hpo_launch: peak CUDA memory allocated 5000 MiB, reserved 6000 MiB\n=== resume\n"
                                  "hpo_launch: peak CUDA memory allocated 4000 MiB, reserved 6500 MiB\n")
    assert rx.peak_cuda(tmp_path / "log") == {"allocated_mib": 5000, "reserved_mib": 6500}


# ---- the per-seed decision ----

def test_resume_plan_restarts_without_a_checkpoint(tmp_path):
    plan = rx.resume_plan(tmp_path, 42, 1.0, "meg-xl-med.ckpt", probe=lambda p: pytest.fail("no probe"))
    assert plan["mode"] == "fresh"


def test_resume_plan_resumes_mid_training_from_a_consistent_checkpoint(tmp_path):
    _cut_off(tmp_path)
    plan = rx.resume_plan(tmp_path, 42, 1.0, "meg-xl-med.ckpt", probe=_probe(epoch=6, patience_counter=2))
    assert plan["mode"] == "resume" and plan["next_epoch"] == 7 and plan["finished"] is False
    assert plan["epochs"] is None and plan["checkpoint"] == str(tmp_path / rx.LATEST)


@pytest.mark.parametrize("probe,epochs", [(_probe(epoch=17, patience_counter=10), 18),  # early stopping reached
                                          (_probe(epoch=49, patience_counter=3), 50)],  # last epoch done
                         ids=["early-stopped", "last-epoch"])
def test_resume_plan_trains_no_further_epoch_when_training_had_ended(tmp_path, probe, epochs):
    _cut_off(tmp_path)
    plan = rx.resume_plan(tmp_path, 42, 1.0, "meg-xl-med.ckpt", probe=probe)
    assert plan["mode"] == "resume" and plan["finished"] is True and plan["epochs"] == epochs


def test_resume_plan_restarts_when_cut_off_while_saving_a_new_best_epoch(tmp_path):
    _cut_off(tmp_path)
    t = (tmp_path / rx.LATEST).stat().st_mtime_ns
    os.utime(tmp_path / "best_test_predictions.npz", ns=(t + 10, t + 10))
    plan = rx.resume_plan(tmp_path, 42, 1.0, "meg-xl-med.ckpt", probe=lambda p: pytest.fail("no probe"))
    assert plan["mode"] == "fresh" and "best_test_predictions.npz" in plan["reason"]


def test_resume_plan_restarts_when_best_outputs_are_missing_or_the_checkpoint_does_not_load(tmp_path):
    _cut_off(tmp_path)
    assert rx.resume_plan(tmp_path, 42, 1.0, "meg-xl-med.ckpt", probe=lambda p: None)["mode"] == "fresh"
    (tmp_path / "best_test_random_noise_predictions.npz").unlink()
    plan = rx.resume_plan(tmp_path, 42, 1.0, "meg-xl-med.ckpt", probe=lambda p: pytest.fail("no probe"))
    assert plan["mode"] == "fresh" and "missing" in plan["reason"]


@pytest.mark.parametrize("probe", [_probe(seed=43), _probe(pct=0.13), _probe(ckpt="meg-xl-med-v2")],
                         ids=["seed", "train_pct", "checkpoint"])
def test_resume_plan_refuses_a_checkpoint_of_another_run(tmp_path, probe):
    _cut_off(tmp_path)
    with pytest.raises(SystemExit, match="refusing to resume"):
        rx.resume_plan(tmp_path, 42, 1.0, "meg-xl-med.ckpt", probe=probe)


def test_fresh_start_removes_stale_outputs_and_keeps_old_logs(tmp_path):
    _cut_off(tmp_path)
    for n in ("final_results.txt", rx.UPSTREAM_DONE, "target_embeddings.npz"):
        (tmp_path / n).write_text("stale")
    (tmp_path / "log").write_text("first")
    (tmp_path / "log.attempt1").write_text("zeroth")
    (tmp_path / rx.ATTEMPTS).write_text('{"mode": "fresh"}\n')
    removed = rx.fresh_start(tmp_path)
    assert set(removed) == {rx.LATEST, *rx.BEST_FILES, "final_results.txt", rx.UPSTREAM_DONE, "target_embeddings.npz"}
    assert sorted(p.name for p in tmp_path.iterdir()) == [rx.ATTEMPTS, "log.attempt1", "log.attempt2"]
    assert (tmp_path / "log.attempt2").read_text() == "first"


def test_read_attempts_skips_a_line_cut_off_by_a_preemption(tmp_path):
    rx.log_attempt(tmp_path, {"mode": "fresh"})
    with open(tmp_path / rx.ATTEMPTS, "a") as f:
        f.write('{"mode": "res')
    assert rx.read_attempts(tmp_path) == [{"mode": "fresh"}]


def test_overrides_pass_upstream_resume_checkpoint():
    args = (rx.Path("/d"), rx.Path("/r/out"), rx.Path("/r/cache"), rx.Path("/c/meg-xl-med.ckpt"), rx.Path("/u/t.pt"),
            42, 1.0, "cuda", 3, False)
    assert not any("resume_checkpoint" in o for o in rx.overrides(*args))
    o = rx.overrides(*args, epochs=18, resume_checkpoint=rx.Path("/r/out/checkpoint_latest.pt"))
    assert "++training.resume_checkpoint=/r/out/checkpoint_latest.pt" in o and "training.num_epochs=18" in o


def test_manifest_pins_the_pretrained_checkpoint_of_the_run(tmp_path):
    want = {"checkpoint": "meg-xl-med", "smoke": False}
    assert rx.ensure_manifest(tmp_path, want) == want
    assert rx.ensure_manifest(tmp_path, want) == want  # a second invocation of the same run
    with pytest.raises(SystemExit, match="other settings"):
        rx.ensure_manifest(tmp_path, {"checkpoint": "meg-xl-med-v2", "smoke": False})
    assert rx.ensure_manifest(tmp_path / "absent", want, create=False) is None


def test_lock_seed_refuses_a_second_trainer_and_is_released_on_close(tmp_path):
    held = rx.lock_seed(tmp_path)
    with pytest.raises(SystemExit, match="another process"):
        rx.lock_seed(tmp_path)
    held.close()
    rx.lock_seed(tmp_path).close()


# ---- aggregate over seeds ----

def test_condition_summary_is_the_mean_and_sd_over_the_seeds(tmp_path):
    raw = tmp_path / "run"
    values = [_trained(raw, 1.0, s)[1] for s in rx.SEEDS]
    runs, missing = rx.collect_seeds(raw, [1.0], list(rx.SEEDS), 30)
    assert missing == [] and sorted(runs) == [rx.seed_key(1.0, s) for s in rx.SEEDS]
    got = rx.condition_summary(runs, [1.0], list(rx.SEEDS))["train100"]
    assert got[rx.METRIC] == pytest.approx(np.mean(values), abs=1e-6)  # recomputed values, within 4-decimal rounding
    assert got[f"{rx.METRIC}_seed_sd"] == pytest.approx(np.std([runs[k][rx.METRIC] for k in runs], ddof=1))


def test_aggregate_pass_writes_one_record_from_finished_seeds_without_training(bench_env, monkeypatch):
    raw = _raw(bench_env)
    raw.mkdir(parents=True)
    rx.ensure_manifest(raw, {"checkpoint": "meg-xl-med", "smoke": False})
    out42, _ = _trained(raw, 1.0, 42)
    rx.finish_seed(out42, 1.0, 42, 30)  # summarised by its GPU invocation
    for s in (43, 44):
        _trained(raw, 1.0, s)  # cut off after upstream finished: the aggregate pass summarises these
    _main(monkeypatch, "--device", "cpu", "--resume", RUN, "--perm", "30")
    rec = _record(bench_env)
    assert rec["seeds"] == [42, 43, 44] and rec["n_seeds"] == 3 and rec["record_written_on"] == "cpu"
    assert sorted(rec["per_run"]) == [rx.seed_key(1.0, s) for s in rx.SEEDS]
    assert [r["target_id"] for r in rec["comparison"]] == ["megxl-libribrain-w100"]
    assert rec["resumed_seeds"] == [] and rec["implementation_deviations"] == []
    assert all(rx.seed_status(raw / rx.seed_key(1.0, s)) == "done" for s in rx.SEEDS)


def test_aggregate_pass_refuses_while_a_seed_is_not_finished(bench_env, monkeypatch):
    raw = _raw(bench_env)
    for s in (42, 43):
        _trained(raw, 1.0, s)
    _cut_off(raw / rx.seed_key(1.0, 44))  # mid-training: a checkpoint but no upstream.done
    with pytest.raises(SystemExit, match=r"refusing to aggregate.*pct1_seed44") as e:
        _main(monkeypatch, "--device", "cpu", "--resume", RUN, "--perm", "30")
    assert "pct1_seed42" not in str(e.value)
    assert not (bench_env / "results").exists(), "no record from an incomplete run"


def test_aggregate_pass_refuses_an_unknown_run_without_creating_it(bench_env, monkeypatch):
    with pytest.raises(SystemExit, match="no run directory"):
        _main(monkeypatch, "--device", "cpu", "--resume", RUN)
    assert not (bench_env / "runs").exists()
    with pytest.raises(SystemExit, match="not a run_id"):
        _main(monkeypatch, "--device", "cpu", "--resume", "../elsewhere")


def test_cpu_train_without_resume_is_still_refused(bench_env, monkeypatch):
    with pytest.raises(SystemExit, match="no model training on CPU"):
        _main(monkeypatch, "--device", "cpu", "--seeds", "42")
    assert not (bench_env / "runs").exists()


# ---- GPU invocations (bench grant simulated; upstream replaced by a fake) ----

@pytest.fixture
def gpu_env(bench_env, monkeypatch):
    """A bench GPU grant (no nvidia-smi needed) and the files run_megxl checks before starting."""
    monkeypatch.setenv("SYNAPTEXT_JOB_ID", "job-test")
    monkeypatch.setenv("SYNAPTEXT_GPU_GRANTED", "0")
    root, data = bench_env / "root", bench_env / "data" / "libribrain"
    # rx.upstream_dir(): the patched tree run_megxl runs from (upstream/_patched/..., megxl_resume_rope.diff)
    for p in (root / "envs" / "listening_meg_xl" / "bin" / "python", rx.checkpoint_path("meg-xl-med"),
              rx.upstream_dir() / "brainstorm" / "neuro_tokenizers" / "biocodec_ckpt.pt", data / rx.SENSORS):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("")
    (data / "serialized").mkdir(parents=True)
    return bench_env


def _fake_upstream(calls, rng_seed):
    def run(cmd, cwd=None, env=None, stdout=None, stderr=None, **k):
        calls.append(cmd)
        _fake_outputs(cwd, rng_seed)
        return subprocess.CompletedProcess(cmd, 0)
    return run


def test_one_seed_invocation_trains_only_its_seed_and_writes_no_record(gpu_env, monkeypatch):
    cache = gpu_env / "runs" / rx.FAMILY / "megxl_cache"
    with pytest.raises(SystemExit, match="share the caches"):  # prepare stage first
        _main(monkeypatch, "--seeds", "43", "--resume", RUN)
    (cache / "preproc").mkdir(parents=True)
    (cache / "preproc" / "a.h5").write_text("")
    (cache / "t5").mkdir(parents=True)
    (cache / "t5" / "e.pt").write_text("")
    calls = []
    monkeypatch.setattr(rx.subprocess, "run", _fake_upstream(calls, 7))
    _main(monkeypatch, "--seeds", "43", "--resume", RUN, "--perm", "30")
    raw = _raw(gpu_env)
    assert len(calls) == 1 and "seed=43" in calls[0] and not any("resume_checkpoint" in c for c in calls[0])
    assert rx.seed_status(raw / rx.seed_key(1.0, 43)) == "done"
    assert not (raw / rx.seed_key(1.0, 42)).exists() and not (gpu_env / "results").exists()
    assert (raw / "pid.s43").exists() and json.loads((raw / rx.MANIFEST).read_text())["checkpoint"] == "meg-xl-med"
    calls.clear()
    _main(monkeypatch, "--seeds", "43", "--resume", RUN, "--perm", "30")  # rerun: finished, skipped
    assert calls == []


def test_resumed_run_skips_finished_seeds_and_continues_a_cut_off_one(gpu_env, monkeypatch):
    raw = _raw(gpu_env)
    raw.mkdir(parents=True)
    rx.ensure_manifest(raw, {"checkpoint": "meg-xl-med", "smoke": False})
    rx.finish_seed(_trained(raw, 1.0, 42)[0], 1.0, 42, 30)  # finished
    _trained(raw, 1.0, 43)  # upstream finished, summary missing
    _cut_off(raw / rx.seed_key(1.0, 44))  # cut off after epoch 7
    monkeypatch.setattr(rx, "probe_checkpoint", _probe(epoch=6, seed=44))
    calls = []
    monkeypatch.setattr(rx.subprocess, "run", _fake_upstream(calls, 9))
    _main(monkeypatch, "--resume", RUN, "--perm", "30")
    assert len(calls) == 1 and "seed=44" in calls[0]
    assert f"++training.resume_checkpoint={raw / rx.seed_key(1.0, 44) / rx.LATEST}" in calls[0]
    assert not any(c.startswith("training.num_epochs") for c in calls[0])  # mid-training: the YAML's 50 epochs
    rec = _record(gpu_env)
    assert rec["n_seeds"] == 3 and rec["resumed_seeds"] == ["pct1_seed44"]
    assert rec["implementation_deviations"] == [rx.RESUME_NOTE]
    assert [a["mode"] for a in rec["per_run"]["pct1_seed44"]["attempts"]] == ["resume"]


def test_no_epoch_resume_restarts_a_cut_off_seed_from_zero(gpu_env, monkeypatch):
    raw = _raw(gpu_env)
    _cut_off(raw / rx.seed_key(0.01, 42))
    monkeypatch.setattr(rx, "probe_checkpoint", lambda p: pytest.fail("no probe with --no-epoch-resume"))
    calls = []
    monkeypatch.setattr(rx.subprocess, "run", _fake_upstream(calls, 3))
    _main(monkeypatch, "--smoke", "--resume", RUN, "--no-epoch-resume", "--perm", "30")
    assert len(calls) == 1 and "training.num_epochs=1" in calls[0]
    assert not any("resume_checkpoint" in c for c in calls[0])
    assert not (raw / rx.seed_key(0.01, 42) / rx.LATEST).exists()  # the stale checkpoint was removed


# ---- --plan and --resume-only (a resubmission that must continue its checkpoints) ----

def _tree_state(root):
    return {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in sorted(root.rglob("*")) if p.is_file()}


def test_plan_reports_every_seed_and_changes_nothing(bench_env, monkeypatch, capsys):
    raw = _raw(bench_env)
    raw.mkdir(parents=True)
    rx.ensure_manifest(raw, {"checkpoint": "meg-xl-med", "smoke": False})
    rx.finish_seed(_trained(raw, 1.0, 42)[0], 1.0, 42, 30)  # finished
    _cut_off(raw / rx.seed_key(1.0, 43))  # cut off after epoch 7, consistent
    monkeypatch.setattr(rx, "probe_checkpoint", _probe(epoch=6, patience_counter=2, seed=43))
    before = _tree_state(bench_env)
    with pytest.raises(SystemExit) as e:
        _main(monkeypatch, "--plan", "--seeds", "42,43", "--resume", RUN)
    assert e.value.code == 0
    out = capsys.readouterr().out
    assert "pct1_seed42: done" in out
    assert "pct1_seed43: resuming from checkpoint_latest.pt (epoch 7 of 50 done, patience 2/10)" in out
    assert _tree_state(bench_env) == before  # no file written, removed or touched


def test_plan_exits_3_when_a_seed_would_restart_from_zero(bench_env, monkeypatch, capsys):
    raw = _raw(bench_env)
    _cut_off(raw / rx.seed_key(1.0, 44))
    monkeypatch.setattr(rx, "probe_checkpoint", lambda p: None)  # the checkpoint does not load
    before = _tree_state(bench_env)
    with pytest.raises(SystemExit) as e:
        _main(monkeypatch, "--plan", "--seeds", "44", "--resume", RUN)
    assert e.value.code == 3
    assert "pct1_seed44: would restart from epoch 0 (checkpoint_latest.pt does not load" in capsys.readouterr().out
    assert _tree_state(bench_env) == before


def test_plan_needs_an_existing_run(bench_env, monkeypatch):
    with pytest.raises(SystemExit, match="--plan needs --resume"):
        _main(monkeypatch, "--plan")
    with pytest.raises(SystemExit, match="no run directory"):
        _main(monkeypatch, "--plan", "--resume", RUN)


def test_resume_only_refuses_to_restart_a_seed_with_an_earlier_attempt(gpu_env, monkeypatch):
    raw = _raw(gpu_env)
    out = raw / rx.seed_key(1.0, 44)
    _cut_off(out)
    for f in ("preproc/a.h5", "t5/e.pt"):  # the prepare stage ran: a one-seed invocation may start
        (gpu_env / "runs" / rx.FAMILY / "megxl_cache" / f).parent.mkdir(parents=True, exist_ok=True)
        (gpu_env / "runs" / rx.FAMILY / "megxl_cache" / f).write_text("")
    rx.log_attempt(out, {"mode": "fresh", "reason": "no checkpoint_latest.pt", "next_epoch": 0})
    attempts = (out / rx.ATTEMPTS).read_text()
    monkeypatch.setattr(rx, "probe_checkpoint", lambda p: None)  # e.g. a copy cut off while being written
    calls = []
    monkeypatch.setattr(rx.subprocess, "run", _fake_upstream(calls, 9))
    with pytest.raises(SystemExit, match="--resume-only: refusing to restart from epoch 0"):
        _main(monkeypatch, "--seeds", "44", "--resume", RUN, "--resume-only", "--perm", "30")
    assert calls == []
    assert (out / rx.LATEST).exists() and all((out / f).exists() for f in rx.BEST_FILES)  # nothing removed
    assert (out / rx.ATTEMPTS).read_text() == attempts  # and no attempt logged


def test_resume_only_lets_a_seed_without_an_earlier_attempt_start(gpu_env, monkeypatch):
    calls = []
    monkeypatch.setattr(rx.subprocess, "run", _fake_upstream(calls, 9))
    monkeypatch.setattr(rx, "probe_checkpoint", lambda p: pytest.fail("no checkpoint, no probe"))
    _main(monkeypatch, "--smoke", "--resume", RUN, "--resume-only", "--perm", "30")
    assert len(calls) == 1 and not any("resume_checkpoint" in c for c in calls[0])


def test_resume_only_and_no_epoch_resume_contradict(gpu_env, monkeypatch):
    with pytest.raises(SystemExit, match="contradict"):
        _main(monkeypatch, "--resume", RUN, "--resume-only", "--no-epoch-resume")


def test_the_azure_aggregate_and_plan_take_e43_extra_so_another_training_level_reads_its_own_seeds():
    """The 13% column runs the pipeline with E43_EXTRA="--train-pct 0.13" (azure_megxl.sh). The seeds then train in
    pct0.13_seed<s>, so the aggregate stage and the resume plan must get the same words, or they read the 100% ones."""
    try:
        import tomllib
    except ModuleNotFoundError:  # Python 3.10 (the core env)
        tomllib = pytest.importorskip("tomli")
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    stages = {s["name"]: s for s in tomllib.loads((root / "pipeline/pipelines/megxl.toml").read_text())["stage"]}
    assert {n: stages[n].get("extra_args_env") for n in ("e43-seed42", "e43-seed43", "e43-seed44", "e43")} == \
        dict.fromkeys(("e43-seed42", "e43-seed43", "e43-seed44", "e43"), "E43_EXTRA")
    assert "${E43_EXTRA:-}" in (root / "families/listening_meg/azure_megxl_resume.sh").read_text()
    assert rx.seed_key(0.13, 42) == "pct0.13_seed42" and rx.condition(0.13) == "train13"
