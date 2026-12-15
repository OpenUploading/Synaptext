"""megxl_backup: the backup of E4.3's resume files and the fallback to it. No torch and no subprocess:
the checkpoints are JSON stand-ins read by stub probes; the npz files are real."""
import json
import os
import sys

import numpy as np
import pytest

from families.listening_meg import megxl_backup as mb
from families.listening_meg import run_megxl as rx

CKPT = "meg-xl-med.ckpt"
T0 = 1_900_000_000_000_000_000


def _probe(path):
    """Stand-in for run_megxl.probe_checkpoint: the fake checkpoint_latest.pt is JSON; cut off, it does not load."""
    try:
        c = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return {"epoch": c["epoch"], "patience_counter": 1, "best_val_epoch": c["best_val_epoch"], "patience": 10,
            "num_epochs": 50, "seed": c["seed"], "train_pct": 1.0, "criss_cross_checkpoint": f"/hf/snap/{CKPT}"}


def _probe_b(path):
    """Stand-in for megxl_backup.probe_best."""
    try:
        c = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return {"epoch": c["best_val_epoch"] - 1, "best_val_epoch": c["best_val_epoch"]}


P = {"probe": _probe, "probe_b": _probe_b}


def _seed(d, seed, epoch, best=None, t0=T0, skip=()):
    """A seed directory after epoch `epoch` (0-based) whose best epoch (1-based) is `best`, its files written in
    upstream's order one microsecond apart (checkpoint_latest.pt last)."""
    best = epoch + 1 if best is None else best
    d.mkdir(parents=True, exist_ok=True)
    t = t0
    for f in mb.WRITE_ORDER:
        if f in skip:
            continue
        if f == rx.LATEST:
            (d / f).write_text(json.dumps({"epoch": epoch, "best_val_epoch": best, "seed": seed}))
        elif f == "checkpoint_best.pt":
            (d / f).write_text(json.dumps({"best_val_epoch": best, "seed": seed}))
        else:
            np.savez(d / f, x=np.arange(1000) + best)
        os.utime(d / f, ns=(t, t))
        t += 1000
    return d


def _cut(path):
    """Cut a file off mid-write, keeping its mtime."""
    st = path.stat()
    path.write_bytes(path.read_bytes()[: st.st_size // 2])
    os.utime(path, ns=(st.st_mtime_ns, st.st_mtime_ns))


def _finished(d):
    d.mkdir(parents=True, exist_ok=True)
    (d / rx.SEED_DONE).write_text(json.dumps({"complete": True, rx.METRIC: 0.4}))


def _files(root):
    return {str(p.relative_to(root)): (p.read_bytes(), p.stat().st_mtime_ns) for p in sorted(root.rglob("*"))
            if p.is_file()}


def _verified(bk, stamp, seeds, failed=()):
    (bk / stamp).mkdir(parents=True, exist_ok=True)
    (bk / stamp / mb.VERIFIED).write_text(json.dumps({"stamp": stamp, "seeds": {s: {} for s in seeds},
                                                      "failed": list(failed)}))


@pytest.fixture(autouse=True)
def no_subprocess(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError(f"no subprocess may start here: {a[0] if a else k}")
    monkeypatch.setattr(mb.subprocess, "run", refuse)


def _no_sleep(s):
    raise AssertionError("no second copy was needed")


def test_backup_copies_each_unfinished_seed_and_marks_it_verified(tmp_path, capsys):
    run = tmp_path / "run"
    _seed(run / "pct1_seed42", 42, 5)
    _seed(run / "pct1_seed43", 43, 6, best=5)
    _finished(run / "pct1_seed44")
    source = _files(run)
    done = mb.backup(run, tmp_path / "bk", tmp_path / "stage", [42, 43, 44], [1.0], CKPT, stamp="20261210T040000Z",
                     sleep=_no_sleep, **P)
    out = tmp_path / "bk" / "20261210T040000Z"
    assert done["failed"] == [] and sorted(done["seeds"]) == ["pct1_seed42", "pct1_seed43"]
    assert done["seeds"]["pct1_seed42"]["epoch"] == 6 and done["seeds"]["pct1_seed43"]["epoch"] == 7
    assert json.loads((out / mb.VERIFIED).read_text()) == done
    for name in ("pct1_seed42", "pct1_seed43"):   # same bytes as the source; checkpoint_latest.pt written last
        assert {f: b for f, (b, _) in _files(out / name).items()} == {f: b for f, (b, _) in _files(run / name).items()}
        t = {f: m for f, (_, m) in _files(out / name).items()}
        assert t[rx.LATEST] == max(t.values())
    assert not (out / "pct1_seed44").exists()
    assert not (tmp_path / "stage" / "20261210T040000Z").exists()   # the staging copy is removed
    assert _files(run) == source                  # the source is only read
    assert not list(out.rglob(".*"))               # no temporary file left
    text = capsys.readouterr().out
    assert "pct1_seed44: done (upstream finished), nothing to back up" in text
    assert "pct1_seed43: backed up, epoch 7 of 50 done, patience 1/10" in text


def test_backup_copies_a_seed_again_after_a_cut_off_copy(tmp_path, capsys):
    run = tmp_path / "run"
    _seed(run / "pct1_seed42", 42, 5)
    _cut(run / "pct1_seed42" / rx.LATEST)          # the training job's state sync is writing it
    waits = []

    def next_sync(s):                              # the sync ends: the whole checkpoint is there
        waits.append(s)
        _seed(run / "pct1_seed42", 42, 5)

    done = mb.backup(run, tmp_path / "bk", tmp_path / "stage", [42], [1.0], CKPT, tries=3, retry_s=5, stamp="s",
                     sleep=next_sync, **P)
    assert waits == [5] and done["seeds"]["pct1_seed42"]["copy"] == 2 and done["failed"] == []
    assert "copy 1 of 3 would not continue (checkpoint_latest.pt does not load" in capsys.readouterr().out


def test_backup_reports_a_seed_no_copy_of_which_passes(tmp_path):
    run = tmp_path / "run"
    _seed(run / "pct1_seed42", 42, 5)
    _cut(run / "pct1_seed42" / "best_test_predictions.npz")
    done = mb.backup(run, tmp_path / "bk", tmp_path / "stage", [42], [1.0], CKPT, tries=2, stamp="s",
                     sleep=lambda s: None, **P)
    assert done["failed"] == ["pct1_seed42"] and done["seeds"] == {}
    assert mb.verified_backups(tmp_path / "bk") == [("s", done)]


def test_backup_catches_a_sync_of_a_new_best_epoch_during_the_copy(tmp_path, monkeypatch):
    """A state sync writes a new best epoch while the backup copies: the copy holds the old checkpoint_latest.pt and
    some newer best-epoch files, which the check refuses; the next copy is whole."""
    run = tmp_path / "run"
    _seed(run / "pct1_seed42", 42, 5)
    real, calls = mb.copy_atomic, []

    def copy_during_sync(src, dst, keep_mtime):
        calls.append(src.name)
        if len(calls) == 2:                        # checkpoint_latest.pt is copied; now the sync of epoch 6 runs
            _seed(run / "pct1_seed42", 42, 6, t0=T0 + 10 ** 9)
        real(src, dst, keep_mtime)

    monkeypatch.setattr(mb, "copy_atomic", copy_during_sync)
    done = mb.backup(run, tmp_path / "bk", tmp_path / "stage", [42], [1.0], CKPT, tries=2, stamp="s",
                     sleep=lambda s: None, **P)
    assert calls[0] == rx.LATEST                   # newest first
    assert done["seeds"]["pct1_seed42"]["copy"] == 2 and done["seeds"]["pct1_seed42"]["epoch"] == 7


def test_backup_checks_the_copy_where_it_was_written(tmp_path, monkeypatch, capsys):
    """The staging copy passes, but the copy written to the backups folder comes out cut off: that try fails, and the
    next one writes it whole."""
    run = tmp_path / "run"
    _seed(run / "pct1_seed42", 42, 5)
    real, bad = mb.copy_atomic, []

    def flaky_write(src, dst, keep_mtime):
        real(src, dst, keep_mtime)
        if not keep_mtime and dst.name == rx.LATEST and not bad:
            bad.append(dst)
            _cut(dst)

    monkeypatch.setattr(mb, "copy_atomic", flaky_write)
    done = mb.backup(run, tmp_path / "bk", tmp_path / "stage", [42], [1.0], CKPT, tries=2, stamp="s",
                     sleep=lambda s: None, **P)
    assert len(bad) == 1 and done["seeds"]["pct1_seed42"]["copy"] == 2
    assert "copy 1 of 2 would not continue (the copy in" in capsys.readouterr().out
    assert mb.check(tmp_path / "bk" / "s" / "pct1_seed42", 42, 1.0, CKPT, **P)["ok"]


@pytest.mark.parametrize("damage, reason", [
    ("best", "checkpoint_best.pt is the best of epoch 9, but checkpoint_latest.pt names epoch 6"),
    ("npz", "does not load: best_subject_embeddings.npz"),
    ("best_cut", "checkpoint_best.pt does not load"),
])
def test_check_refuses_best_epoch_files_that_do_not_go_with_the_checkpoint(tmp_path, damage, reason):
    d = _seed(tmp_path / "pct1_seed42", 42, 5)
    if damage == "best":
        t = (d / "checkpoint_best.pt").stat().st_mtime_ns
        (d / "checkpoint_best.pt").write_text(json.dumps({"best_val_epoch": 9, "seed": 42}))
        os.utime(d / "checkpoint_best.pt", ns=(t, t))
    elif damage == "npz":
        _cut(d / "best_subject_embeddings.npz")
    else:
        _cut(d / "checkpoint_best.pt")
    c = mb.check(d, 42, 1.0, CKPT, **P)
    assert not c["ok"] and reason in c["reason"]


def _restore_setup(tmp_path):
    """Own files: seed 42 ahead of every backup, 43 cut off, 44 behind, 45 finished. Backups: A (older) has 42-44 at
    epoch 5; B (newer) has 42 and 44 at epoch 6, and failed 43; C has no verified.done."""
    run, bk = tmp_path / "run", tmp_path / "bk"
    _seed(run / "pct1_seed42", 42, 7)
    _seed(run / "pct1_seed43", 43, 6)
    _cut(run / "pct1_seed43" / rx.LATEST)
    _seed(run / "pct1_seed44", 44, 3, best=4)
    _finished(run / "pct1_seed45")
    for s in (42, 43, 44):
        _seed(bk / "20261210T030000Z" / f"pct1_seed{s}", s, 4, best=3, skip=("best_val_predictions.npz",))
    _verified(bk, "20261210T030000Z", ["pct1_seed42", "pct1_seed43", "pct1_seed44"])
    for s in (42, 44):
        _seed(bk / "20261210T040000Z" / f"pct1_seed{s}", s, 5)
    _seed(bk / "20261210T040000Z" / "pct1_seed43", 43, 5)
    _cut(bk / "20261210T040000Z" / "pct1_seed43" / rx.LATEST)
    _verified(bk, "20261210T040000Z", ["pct1_seed42", "pct1_seed44"], failed=["pct1_seed43"])
    _seed(bk / "20261210T050000Z" / "pct1_seed43", 43, 9)
    return run, bk


def test_restore_replaces_only_damaged_or_older_seeds_from_the_newest_usable_backup(tmp_path, capsys):
    run, bk = _restore_setup(tmp_path)
    kept, backups = _files(run / "pct1_seed42"), _files(bk)
    res = mb.restore(run, bk, [42, 43, 44, 45], [1.0], CKPT, **P)
    assert res["pct1_seed42"]["action"] == "kept" and _files(run / "pct1_seed42") == kept
    assert res["pct1_seed43"] == {"action": "restored", "backup": "20261210T030000Z", "epoch": 5,
                                  "why": "checkpoint_latest.pt does not load (cut off while being written?)"}
    assert res["pct1_seed44"] == {"action": "restored", "backup": "20261210T040000Z", "epoch": 6,
                                  "why": "own files continue from epoch 4, the backup from epoch 6"}
    assert res["pct1_seed45"]["action"] == "none"
    assert _files(bk) == backups                   # backups are only read
    for s, epoch in ((43, 5), (44, 6)):
        out = run / f"pct1_seed{s}"
        assert mb.check(out, s, 1.0, CKPT, **P) == {"ok": True, "epoch": epoch,
                                                     "reason": f"epoch {epoch} of 50 done, patience 1/10"}
        assert rx.resume_plan(out, s, 1.0, CKPT, probe=_probe)["mode"] == "resume"
        assert rx.read_attempts(out)[-1]["mode"] == "restored" and rx.read_attempts(out)[-1]["next_epoch"] == epoch
    assert not (run / "pct1_seed43" / "best_val_predictions.npz").exists()   # not in that backup: no later file left
    assert not list(run.glob(".restore-*"))
    text = capsys.readouterr().out
    assert "pct1_seed43: restored from backup 20261210T030000Z (epoch 5 of 50 done, patience 1/10)" in text
    assert "backups in " in text and "20261210T050000Z" not in text.splitlines()[0]


def test_restore_leaves_a_seed_no_backup_can_replace(tmp_path, capsys):
    run, bk = tmp_path / "run", tmp_path / "bk"
    _seed(run / "pct1_seed43", 43, 6)
    _cut(run / "pct1_seed43" / rx.LATEST)
    own = _files(run)
    assert mb.restore(run, bk, [43], [1.0], CKPT, **P)["pct1_seed43"]["action"] == "none"
    _seed(bk / "s1" / "pct1_seed43", 43, 5)
    _cut(bk / "s1" / "pct1_seed43" / "checkpoint_best.pt")
    _verified(bk, "s1", ["pct1_seed43"])
    assert mb.restore(run, bk, [43], [1.0], CKPT, **P)["pct1_seed43"]["action"] == "none"
    assert _files(run) == own
    text = capsys.readouterr().out
    assert "backup s1 no longer passes (checkpoint_best.pt does not load)" in text
    assert "pct1_seed43: own files would not continue" in text


def test_restore_command_reads_the_run_under_bench_runs(tmp_path, monkeypatch, capsys):
    run_id = "20261208T233757Z-megxl"
    run = tmp_path / "runs" / rx.FAMILY / rx.METHOD / run_id
    _seed(run / "pct1_seed42", 42, 3)
    _seed(tmp_path / "bk" / "s1" / "pct1_seed42", 42, 5)
    _verified(tmp_path / "bk", "s1", ["pct1_seed42"])
    monkeypatch.setenv("SYNAPTEXT_RUNS", str(tmp_path / "runs"))
    monkeypatch.setattr(rx, "probe_checkpoint", _probe)
    monkeypatch.setattr(mb, "probe_best", _probe_b)
    monkeypatch.setattr(sys, "argv", ["megxl_backup", "restore", "--resume", run_id, "--backups",
                                      str(tmp_path / "bk"), "--seeds", "42", "--json"])
    with pytest.raises(SystemExit) as e:
        mb.main()
    assert e.value.code == 0
    out = capsys.readouterr().out
    assert json.loads(out[out.index("{"):])["pct1_seed42"]["action"] == "restored"
