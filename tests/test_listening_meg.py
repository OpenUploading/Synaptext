"""Pure parts of the listening-MEG scripts: metrics and nulls (run_libribrain), the read-only guards (run_libribrain,
hpo_launch), range bookkeeping and path checks (fetch_megmasc), and the HF git-blob hash (build_libribrain_tree).
Two tests need a built family workspace (envs/listening_meg_pnpl and the frozen-pnpl clones; a torch env for bm_launch) and are skipped
elsewhere. Also the brainmagick orchestration (run_brainmagick overrides, acc.csv parsing, metric recomputation) and
bm_launch's permutation null."""
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from families.listening_meg import build_libribrain_tree as tree_mod
from families.listening_meg import fetch_megmasc as fm
from families.listening_meg import hpo_launch
from families.listening_meg import run_libribrain as rl


def test_f1_speech_class_and_micro_match_definitions():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    p = np.where(rng.random(500) < 0.8, y, 1 - y)
    tp, fp, fn = np.sum((p == 1) & (y == 1)), np.sum((p == 1) & (y == 0)), np.sum((p == 0) & (y == 1))
    assert rl.f1_class(1)(y, p) == pytest.approx(2 * tp / (2 * tp + fp + fn))
    assert rl.f1_micro(y, p) == pytest.approx(np.mean(y == p))
    assert rl.f1_class(1)(np.zeros(5, int), np.zeros(5, int)) == 0.0  # no positives anywhere


def test_circular_null_keeps_offsets_away_from_zero_and_sits_below_a_good_predictor():
    rng = np.random.default_rng(4)  # blocks of random length: autocorrelated labels like speech/silence, not periodic
    y = np.concatenate([np.full(rng.integers(5, 40), i % 2) for i in range(100)])
    p = y.copy()
    p[::7] = 1 - p[::7]
    obs, null = rl.circular_null(y, p, rl.f1_micro, 200, np.random.default_rng(1))
    assert obs == pytest.approx(np.mean(y == p))
    assert len(null) == 200 and null.max() < obs


def _fake_results(y, p, f1_speech):
    return {"targets": y.tolist(), "preds": p.tolist(), "val_class_1_f1": f1_speech, "val_class_1_naive_f1": 0.7,
            "val_f1_macro": 0.6, "val_naive_f1_macro": 0.5, "val_f1_micro": float(np.mean(y == p)),
            "val_bal_acc": 0.6, "val_naive_bal_acc": 0.5, "val_random_acc": 0.5}


def test_summarise_seed_refuses_a_metric_that_disagrees_with_the_saved_predictions():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 300)
    p = np.where(rng.random(300) < 0.7, y, 1 - y)
    good = rl.summarise_seed("speech", _fake_results(y, p, rl.f1_class(1)(y, p)), np.random.default_rng(3), 50)
    assert good["n_test_windows"] == 300 and 0 < good["circular_null"]["p"] <= 1
    with pytest.raises(SystemExit):
        rl.summarise_seed("speech", _fake_results(y, p, 0.99), np.random.default_rng(3), 50)


def test_constant_baseline_is_always_speech_or_the_majority_phoneme():
    y = np.array([1] * 2176 + [0] * 656)  # E4.1's test session: 76.8% speech
    c = rl.constant_baseline("speech", y)
    assert c["class"] == 1 and c["value"] == pytest.approx(2 * 2176 / (2 * 2176 + 656)) and round(c["value"], 3) == 0.869
    y = np.array([3] * 50 + [7] * 120 + [0] * 30)
    c = rl.constant_baseline("phoneme", y)
    assert (c["class"], c["share"], c["value"]) == (7, 0.6, 0.6)
    assert all(rl.f1_micro(y, np.full_like(y, k)) <= c["value"] for k in range(8))  # no constant does better
    s = rl.summarise_seed("speech", _fake_results(y % 2, y % 2, 1.0), np.random.default_rng(3), 20)
    assert s["f1_speech_constant"]["value"] == pytest.approx(rl.f1_class(1)(y % 2, np.ones_like(y)))


def _seed_jobs(tmp_path, codes):
    jobs = []
    for k, code in enumerate(codes):
        out = tmp_path / f"seed{k}"
        out.mkdir()
        jobs.append((k, out, [sys.executable, "-c", code]))
    return jobs


def test_split_cap_divides_the_memory_cap_evenly():
    assert rl.split_cap({"SYNAPTEXT_GPU_MEM_MIB": "6144", "X": "1"}, 3) == {"SYNAPTEXT_GPU_MEM_MIB": "2048", "X": "1"}
    assert rl.split_cap({"SYNAPTEXT_GPU_MEM_MIB": "1000"}, 3)["SYNAPTEXT_GPU_MEM_MIB"] == "333"
    assert rl.split_cap({"SYNAPTEXT_GPU_MEM_MIB": "2048"}, 1)["SYNAPTEXT_GPU_MEM_MIB"] == "2048"
    assert "SYNAPTEXT_GPU_MEM_MIB" not in rl.split_cap({"X": "1"}, 3)


def test_run_seeds_trains_them_at_once_each_with_its_share_of_the_cap(tmp_path):
    # every child waits until all three have started, so a sequential runner would time the first one out
    code = ("import os, pathlib, sys, time\n"
            "pathlib.Path('cap').write_text(os.environ.get('SYNAPTEXT_GPU_MEM_MIB', ''))\n"
            f"d = pathlib.Path({str(tmp_path)!r})\n"
            "(d / ('started_' + pathlib.Path.cwd().name)).touch()\n"
            "t = time.time()\n"
            "while len(list(d.glob('started_*'))) < 3:\n"
            "    if time.time() - t > 20: sys.exit(3)\n"
            "    time.sleep(0.02)\n"
            "print('done', pathlib.Path.cwd().name)\n")
    jobs = _seed_jobs(tmp_path, [code] * 3)
    secs = rl.run_seeds(jobs, {**os.environ, "SYNAPTEXT_GPU_MEM_MIB": "6144"}, at_once=3, poll_secs=0.05)
    assert sorted(secs) == [0, 1, 2]
    for k, out, _ in jobs:
        assert (out / "cap").read_text() == "2048"
        assert (out / "log").read_text().strip() == f"done seed{k}"


def test_run_seeds_one_at_a_time_keeps_the_sequential_order(tmp_path):
    first = "import pathlib, time; time.sleep(0.3); pathlib.Path('../first_done').touch()"
    second = "import pathlib, sys; sys.exit(0 if pathlib.Path('../first_done').exists() else 4)"
    secs = rl.run_seeds(_seed_jobs(tmp_path, [first, second]), dict(os.environ), at_once=1, poll_secs=0.05)
    assert sorted(secs) == [0, 1]


def test_run_seeds_stops_the_others_when_one_fails(tmp_path):
    slow = "import pathlib, time; time.sleep(60); pathlib.Path('finished').touch()"
    jobs = _seed_jobs(tmp_path, [slow, "import sys; sys.exit(5)"])
    t = time.time()
    with pytest.raises(SystemExit, match=r"seed 1: hpo.py exited 5; .*stopping seeds \[0\]"):
        rl.run_seeds(jobs, dict(os.environ), at_once=2, poll_secs=0.05)
    assert time.time() - t < 30 and not (jobs[0][1] / "finished").exists()


def test_snapshot_sees_a_change_to_a_link_target(tmp_path):
    other = tmp_path / "other.h5"
    other.write_bytes(b"x" * 10)
    d = tmp_path / "tree" / "Sherlock1" / "derivatives" / "serialised"
    d.mkdir(parents=True)
    (d / "a.h5").symlink_to(other)
    before = rl.snapshot(tmp_path / "tree")
    assert list(before) == ["Sherlock1/derivatives/serialised/a.h5"]
    other.write_bytes(b"y" * 11)
    after = rl.snapshot(tmp_path / "tree")
    assert after != before


@pytest.mark.parametrize("bad", ["", "/abs", "../up", "a//b", "a/./b", "a/../b", "tab\tname"])
def test_safe_rel_rejects_unsafe_osf_paths(bad):
    with pytest.raises(SystemExit):
        fm.safe_rel(bad)


def test_safe_rel_accepts_a_bids_path():
    assert fm.safe_rel("sub-01/ses-0/meg/sub-01_ses-0_task-0_meg.con") == "sub-01/ses-0/meg/sub-01_ses-0_task-0_meg.con"


def test_open_file_splits_into_ranges_and_resumes_only_unrecorded_ones(tmp_path):
    mib = 1 << 20
    f = {"path": "x.con", "size": 2 * mib + 5, "md5": "", "sha256": "", "url": ""}
    full = str(tmp_path / "x.con")
    o = fm.OpenFile(f, full, mib)
    assert o.todo == [(0, mib), (mib, 2 * mib), (2 * mib, 2 * mib + 5)]
    assert os.path.getsize(full + ".part") == f["size"]  # sparse, full length
    assert not o.mark_done((0, mib)) and not o.mark_done((2 * mib, 2 * mib + 5))
    again = fm.OpenFile(f, full, mib)  # a restart reads the .ranges record
    assert again.todo == [(mib, 2 * mib)] and again.remaining == mib
    empty = fm.OpenFile({**f, "path": "e.json", "size": 0}, str(tmp_path / "e.json"), mib)
    assert empty.todo == [(0, 0)]


def test_git_blob_sha1_matches_git_hash_object():
    # `printf 'hello\n' | git hash-object --stdin`
    assert tree_mod.hash_bytes("gitsha1", b"hello\n") == "ce013625030ba8dba906f756967f9e9ca394464a"


class _FakeH5py:
    class File:
        def __init__(self, name, mode="r", **kwargs):
            self.name, self.mode = name, mode


def test_readonly_h5_refuses_every_mode_but_r():
    fake = _FakeH5py()
    hpo_launch.readonly_h5(fake)
    assert fake.File("a.h5", "r").mode == "r" and fake.File("a.h5").mode == "r"
    for mode in ("r+", "a", "w", "w-", "x"):
        with pytest.raises(PermissionError):
            fake.File("a.h5", mode)
        with pytest.raises(PermissionError):
            fake.File("a.h5", mode=mode)
    assert hpo_launch.readonly_h5(fake) is fake.File  # installing twice keeps one wrapper


def test_readonly_h5_writes_only_inside_listed_dirs_judged_on_the_real_path(tmp_path):
    cache, copy = tmp_path / "cache", tmp_path / "copy"
    cache.mkdir()
    copy.mkdir()
    (copy / "rec.h5").write_bytes(b"x")
    (cache / "link.h5").symlink_to(copy / "rec.h5")  # a link in the writable dir that points into the copy
    fake = _FakeH5py()
    hpo_launch.readonly_h5(fake, [cache])
    assert fake.File(cache / "new.h5", "w").mode == "w" and fake.File(str(cache / "sub" / "x.h5"), "a").mode == "a"
    for name in (copy / "rec.h5", cache / "link.h5", str(cache) + "-other/x.h5", cache / ".." / "copy" / "rec.h5"):
        with pytest.raises(PermissionError):
            fake.File(name, "r+")
    with pytest.raises(PermissionError):
        fake.File(object(), "w")  # file-like objects are never writable through the guard
    assert fake.File(copy / "rec.h5").mode == "r"


_BENCH_ROOT = Path(os.environ.get("SYNAPTEXT_ROOT", "/nonexistent"))
_PNPL_PY = _BENCH_ROOT / "envs" / "listening_meg_pnpl" / "bin" / "python"
_REPO = Path(__file__).resolve().parents[1]
_H5_NAME = "sub-0_ses-1_task-Sherlock1_run-1_proc-bads+headpos+sss+notch+bp+ds_meg.h5"
# Runs frozen-pnpl's standardisation (the code that wrote "r+" upstream) on a 4-channel fixture under the guard.
_STATS_SNIPPET = r"""
import os, sys
import numpy as np, h5py
clone, root = sys.argv[1], sys.argv[2]
h5 = os.path.join(root, "Sherlock1", "derivatives", "serialised", sys.argv[3])
os.makedirs(os.path.dirname(h5))
with h5py.File(h5, "w") as f:  # fixture, written before the guard is installed
    f.create_dataset("data", data=np.random.default_rng(0).standard_normal((4, 1000)).astype("float32"))
    f.attrs["sample_frequency"] = 250
print("FIXTURE", flush=True)
sys.stdin.readline()  # the test hashes the fixture first
sys.path.insert(0, clone)
from families.listening_meg.hpo_launch import readonly_h5
readonly_h5(h5py)
from pnpl.datasets.libribrain2025.base import LibriBrainBase
ds = LibriBrainBase.__new__(LibriBrainBase)
ds.data_path, ds.preprocessing_str, ds.points_per_sample = root, "bads+headpos+sss+notch+bp+ds", 125
ds.run_keys = [("0", "1", "Sherlock1", "1")]
try:
    ds._calculate_standardization_params()
except PermissionError as e:
    print("REFUSED", e)
    sys.exit(3)
print("OK", ds.channel_means.shape)
"""


@pytest.mark.skipif(not _PNPL_PY.exists() or not (_BENCH_ROOT / "upstream" / "_patched").exists(),
                    reason="needs envs/listening_meg_pnpl and the frozen-pnpl clones")
@pytest.mark.parametrize("clone, refused", [("_patched/neural-processing-lab__frozen-pnpl", False),
                                            ("neural-processing-lab__frozen-pnpl", True)])
def test_frozen_pnpl_standardisation_opens_h5_read_only(tmp_path, clone, refused):
    """Patched frozen-pnpl computes the statistics without opening any H5 writable; the pristine clone (which writes
    them back with "r+") is stopped by the guard before it writes. Either way the H5 bytes are unchanged."""
    root = tmp_path / "tree"
    cmd = [str(_PNPL_PY), "-c", _STATS_SNIPPET, str(_BENCH_ROOT / "upstream" / clone), str(root), _H5_NAME]
    env = {**os.environ, "PYTHONPATH": str(_REPO), "CUDA_VISIBLE_DEVICES": ""}
    proc = subprocess.Popen(cmd, cwd=_REPO, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)
    first = proc.stdout.readline()
    assert first.strip() == "FIXTURE", first + proc.stdout.read()
    h5 = root / "Sherlock1" / "derivatives" / "serialised" / _H5_NAME
    before = hashlib.sha256(h5.read_bytes()).hexdigest()
    proc.stdin.write("go\n")
    proc.stdin.close()
    out = first + proc.stdout.read()
    rc = proc.wait(timeout=300)
    assert hashlib.sha256(h5.read_bytes()).hexdigest() == before, out
    if refused:
        assert rc == 3 and "REFUSED" in out and "'r+'" in out, out
    else:
        assert rc == 0 and "OK (4,)" in out, out
        assert (root / ".pnpl_channel_stats" / (_H5_NAME + ".npz")).exists()


def test_brainmagick_overrides_emulate_two_gpus_and_smoke_limits():
    from families.listening_meg import run_brainmagick as rb
    full = rb.overrides(Path("/d/gwilliams2022"), Path("/r/bm_cache"), 5, "cuda", False)
    assert {"model=clip_conv", "dset.selections=[gwilliams2022]", "optim.emulate_gpus=2",
            "study_paths.default.gwilliams2022=/d/gwilliams2022", "cache=/r/bm_cache"} <= set(full)
    assert not any(o.startswith(("optim.epochs", "optim.max_batches", "dset.n_recordings")) for o in full)
    smoke = rb.overrides(Path("/d/gwilliams2022"), Path("/r/bm_cache"), 2, "cuda", True)
    assert {"optim.epochs=1", "optim.max_batches=5", "dset.n_recordings=2", "device=cuda"} <= set(smoke)


def test_read_acc_parses_run_eval_probs_outputs(tmp_path):
    from families.listening_meg import run_brainmagick as rb
    (tmp_path / "acc.csv").write_text("topk,acc_segment\n1,0.413\n5,0.6\n10,0.707\n")
    (tmp_path / "negative_stats.csv").write_text(",0\nn_test_samples,5000\nn_test_vocab,800\nn_test_segments,1363\n"
                                                  "n_neg_samples,5000\nn_neg_segments,1363\n")  # pd.Series.to_csv
    assert rb.read_acc(tmp_path) == {"top1": 0.413, "top5": 0.6, "top10": 0.707, "n_test_samples": 5000,
                                     "n_candidates": 1363}


def test_check_recomputed_refuses_a_metric_that_disagrees_with_the_saved_probabilities():
    from families.listening_meg import run_brainmagick as rb
    acc = {"top1": 0.413, "top5": 0.6, "top10": 0.707, "n_test_samples": 5000, "n_candidates": 1363}
    nul = {"n_samples": 5000, "n_candidates": 1363, "top1": {"observed": 0.413}, "top10": {"observed": 0.707}}
    rb.check_recomputed(acc, nul)
    with pytest.raises(SystemExit, match="top1"):
        rb.check_recomputed(acc, {**nul, "top1": {"observed": 0.40}})
    with pytest.raises(SystemExit, match="candidates"):
        rb.check_recomputed(acc, {**nul, "n_candidates": 1300})


_BM_PY = _BENCH_ROOT / "envs" / "listening_meg_bm" / "bin" / "python"

# Writes the three files run_eval_probs.py saves, the way it saves them (metadata from a dict holding a torch tensor),
# and prints the top-1 accuracy computed by argmax over candidate positions (not through the hash vocabulary).
_NULL_FIXTURE = r"""
import sys, numpy as np, pandas as pd, torch
d, n_seg, n = sys.argv[1], 150, 300
g = torch.Generator().manual_seed(0)
vocab = (torch.arange(n_seg) + 10 ** 12) * 7919          # int64 segment hashes
pos = torch.arange(n) % n_seg                            # each segment is heard twice
logits = torch.randn(n, n_seg, generator=g)
right = torch.rand(n, generator=g) < 0.8
logits[torch.arange(n)[right], pos[right]] += 10
torch.save(torch.softmax(logits, 1), d + "/probs_segment.pth")
torch.save(vocab, d + "/vocab_segment.pth")
pd.DataFrame({"segment_hashes": vocab[pos], "study": np.array(["gwilliams2022"] * n)}).to_csv(d + "/metadata.csv")
print(float((logits.argmax(1) == pos).float().mean()))
"""


def test_bm_launch_null_recomputes_top1_and_shuffled_pairs_fall_to_chance(tmp_path):
    def has_torch(p):
        return p.exists() and subprocess.run([str(p), "-c", "import torch, pandas"], capture_output=True).returncode == 0
    py = next((p for p in (_BM_PY, _PNPL_PY) if has_torch(p)), None)  # bm_launch runs in envs/listening_meg_bm
    if py is None:
        pytest.skip("needs envs/listening_meg_bm or envs/listening_meg_pnpl (torch, pandas)")
    exp = float(subprocess.run([str(py), "-c", _NULL_FIXTURE, str(tmp_path)], capture_output=True, text=True,
                               check=True).stdout)
    out = subprocess.run([str(py), str(_REPO / "families/listening_meg/bm_launch.py"), "null", str(tmp_path), "200",
                          "0"], cwd=tmp_path, capture_output=True, text=True, check=True).stdout
    res = json.loads(out.strip().splitlines()[-1])
    assert (res["n_samples"], res["n_candidates"]) == (300, 150)
    assert res["top1"]["observed"] == pytest.approx(exp, abs=1e-9) and exp > 0.7
    assert res["top1"]["p"] == pytest.approx(1 / 201)
    assert res["top1"]["null_mean"] == pytest.approx(1 / 150, abs=0.01)
    assert res["top10"]["null_mean"] == pytest.approx(10 / 150, abs=0.02)


# ---- E4.3: MEG-XL (hf_fetch, make_sensor_info, run_megxl, hpo_launch peak report) ----

from families.listening_meg import hf_fetch
from families.listening_meg import make_sensor_info as msi
from families.listening_meg import run_megxl as rx

sys.path.insert(0, str(Path(__file__).parent))
import megxl_fixtures  # noqa: E402

_XL_PY = _BENCH_ROOT / "envs" / "listening_meg_xl" / "bin" / "python"
_MEGXL = _BENCH_ROOT / "upstream" / "neural-processing-lab__MEG-XL"


def test_hf_fetch_dataset_urls_and_cache_layout(monkeypatch, tmp_path):
    rev = "a" * 40
    assert hf_fetch.resolve_url("pnpl/LibriBrain", rev, "S1/x.fif", "dataset").endswith(
        f"/datasets/pnpl/LibriBrain/resolve/{rev}/S1/x.fif")
    assert hf_fetch.resolve_url("pnpl/MEG-XL", rev, "m.ckpt").endswith(f"/pnpl/MEG-XL/resolve/{rev}/m.ckpt")
    assert "/datasets/" not in hf_fetch.resolve_url("pnpl/MEG-XL", rev, "m.ckpt")
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    assert hf_fetch.cache_root("pnpl/LibriBrain", "dataset") == str(tmp_path / "hub" / "datasets--pnpl--LibriBrain")
    assert hf_fetch.cache_root("google-t5/t5-large", cache_as="t5-large") == str(tmp_path / "hub" / "models--t5-large")


def test_hf_fetch_keeps_a_correct_link_and_downloads_nothing(monkeypatch, tmp_path):
    # the HF cache is shared by every bench env: a cached, verified file must not be re-downloaded or re-linked
    data = b"weights"
    etag = hashlib.sha256(data).hexdigest()
    rev = "b" * 40
    root = tmp_path / "models--t5-large"
    (root / "blobs").mkdir(parents=True)
    (root / "blobs" / etag).write_bytes(data)
    (root / "snapshots" / rev).mkdir(parents=True)
    link = root / "snapshots" / rev / "pytorch_model.bin"
    link.symlink_to(f"../../blobs/{etag}")
    before = os.lstat(link)
    monkeypatch.setattr(hf_fetch, "head", lambda *a, **k: (etag, len(data)))
    monkeypatch.setattr(hf_fetch.subprocess, "call", lambda *a, **k: pytest.fail("aria2c must not run"))
    assert hf_fetch.fetch("google-t5/t5-large", rev, "pytorch_model.bin", str(root)) == str(link)
    after = os.lstat(link)
    assert (after.st_ino, after.st_mtime_ns) == (before.st_ino, before.st_mtime_ns)
    link.unlink()
    link.symlink_to("../../blobs/elsewhere")  # a wrong link is replaced
    hf_fetch.fetch("google-t5/t5-large", rev, "pytorch_model.bin", str(root))
    assert os.readlink(link) == f"../../blobs/{etag}"


def test_hf_fetch_uses_curl_when_aria2c_is_missing_and_huggingface_by_default(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(hf_fetch.shutil, "which", lambda name: None)
    monkeypatch.setattr(hf_fetch.subprocess, "call", lambda cmd, **k: calls.append(cmd) or 0)
    hf_fetch.download("https://x/y", str(tmp_path / "f.incomplete"))
    assert calls[0][0] == "curl" and "-C" in calls[0] and calls[0][-1] == "https://x/y"
    monkeypatch.setattr(hf_fetch.shutil, "which", lambda name: "/usr/bin/aria2c")
    hf_fetch.download("https://x/y", str(tmp_path / "f.incomplete"))
    assert calls[1][0] == "aria2c"
    env = {k: v for k, v in os.environ.items() if k != "HF_ENDPOINT"}
    code = "from families.listening_meg import hf_fetch; print(hf_fetch.EP)"
    out = subprocess.run([sys.executable, "-c", code], env=env, cwd=Path(__file__).resolve().parent.parent, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "https://huggingface.co"


def test_hf_fetch_digest_is_sha256_for_lfs_and_git_blob_sha1_for_small_files(tmp_path):
    f = tmp_path / "x.json"
    f.write_bytes(b'{"a": 1}\n')
    git = subprocess.run(["git", "hash-object", str(f)], capture_output=True, text=True, check=True).stdout.strip()
    assert hf_fetch.digest(str(f), git) == git
    sha = hashlib.sha256(f.read_bytes()).hexdigest()
    assert hf_fetch.digest(str(f), sha) == sha


def _neuromag(mag_coil=3024):
    """306 Neuromag-style channels (MEGxxx1 magnetometer, xxx2/xxx3 gradiometers) plus a trigger channel."""
    order = [f"MEG{t:03d}{k}" for t in range(1, 103) for k in (1, 2, 3)]
    chs = [{"ch_name": n, "coil_type": mag_coil if n.endswith("1") else 3012, "coord_frame": 1,
            "loc": (np.arange(12, dtype=np.float32) + np.float32(i) / np.float32(7.0))} for i, n in enumerate(order)]
    chs.append({"ch_name": "STI101", "coil_type": 0, "coord_frame": 0, "loc": np.zeros(12, np.float32)})
    return order, {"chs": chs}


def test_sensor_entries_follow_h5_order_and_pass_the_checks():
    order, info = _neuromag()
    entries = msi.sensor_entries(info, order[::-1])
    assert [e["ch_name"] for e in entries] == order[::-1] and len(entries) == 306
    assert json.loads(json.dumps(entries)) == entries  # plain JSON types, float32 values kept exactly
    positions = [e["loc"][:3] for e in entries]
    msi.check_entries(entries, positions)
    with pytest.raises(SystemExit, match="positions differ"):
        msi.check_entries(entries, [[p[0] + 1e-6, p[1], p[2]] for p in positions])
    with pytest.raises(SystemExit, match="not in the FIF info"):
        msi.sensor_entries(info, order + ["MEG9991"])


def test_sensor_check_refuses_raw_recording_magnetometers():
    """Raw LibriBrain FIFs carry T1 magnetometers (3022); MEG-XL counts only 3024 as a magnetometer."""
    order, info = _neuromag(mag_coil=3022)
    entries = msi.sensor_entries(info, order)
    with pytest.raises(SystemExit, match="0 magnetometers"):
        msi.check_entries(entries, [e["loc"][:3] for e in entries])


def _upstream_function(path, name, ns):
    """Compile one top-level function of an upstream file (its source unchanged) into namespace ns."""
    import ast
    import typing
    fn = next(n for n in ast.parse(Path(path).read_text()).body if isinstance(n, ast.FunctionDef) and n.name == name)
    ns = {**{k: getattr(typing, k) for k in typing.__all__}, **ns}  # annotations are evaluated at def time
    exec(compile(ast.Module([fn], type_ignores=[]), str(path), "exec"), ns)
    return ns[name]


@pytest.mark.skipif(not (_MEGXL / "brainstorm" / "data" / "preprocessing.py").exists(), reason="needs the MEG-XL clone")
def test_megxl_sensor_parser_reads_our_file(tmp_path):
    order, info = _neuromag()
    entries = msi.sensor_entries(info, order)
    path = tmp_path / msi.OUT_NAME
    path.write_text(json.dumps(entries))
    load = _upstream_function(_MEGXL / "brainstorm" / "data" / "preprocessing.py", "load_libribrain_sensors",
                              {"json": json, "np": np})
    xyzdir, types = load(str(path))
    assert sum(types.values()) == 102 and len(types) == 306
    e = entries[1]  # a gradiometer: position + the first direction vector (loc[3:6])
    assert np.array_equal(xyzdir[e["ch_name"]], np.array(e["loc"][:6]))


_TOPK_FIXTURE = r"""
import ast, json, sys
import numpy as np, torch, torch.nn.functional as F
src, out = sys.argv[1], sys.argv[2]
name = "compute_balanced_top_k_accuracy_with_retrieval_set"
fn = next(n for n in ast.parse(open(src).read()).body if isinstance(n, ast.FunctionDef) and n.name == name)
ns = {"torch": torch, "F": F}
exec(compile(ast.Module([fn], type_ignores=[]), src, "exec"), ns)
rng = np.random.default_rng(0)
vocab = rng.normal(size=(80, 16)).astype(np.float32)
labels = rng.integers(0, 80, 600)
pred = rng.normal(size=(600, 16)).astype(np.float32)
pred[:300] += 1.5 * vocab[labels[:300]]
np.savez(out, pred=pred, labels=labels, vocab=vocab)
print(json.dumps({k: ns[name](torch.tensor(pred), torch.tensor(labels), torch.tensor(vocab), k, 10) for k in (50, 20)}))
"""


def test_megxl_balanced_topk_matches_the_upstream_function(tmp_path):
    def has_torch(p):
        return p.exists() and subprocess.run([str(p), "-c", "import torch"], capture_output=True).returncode == 0
    py = next((p for p in (_XL_PY, _PNPL_PY) if has_torch(p)), None)
    src = _MEGXL / "brainstorm" / "evaluate_criss_cross_word_classification.py"
    if py is None or not src.exists():
        pytest.skip("needs the MEG-XL clone and a torch env")
    up = json.loads(subprocess.run([str(py), "-c", _TOPK_FIXTURE, str(src), str(tmp_path / "d.npz")],
                                   capture_output=True, text=True, check=True).stdout)
    d = np.load(tmp_path / "d.npz")
    for size in (50, 20):
        assert rx.balanced_topk(d["pred"], d["labels"], d["vocab"], size=size) == pytest.approx(up[str(size)], abs=1e-6)
    assert 0.4 < up["50"] < 0.95  # the fixture has signal, so a broken comparison cannot pass at chance


def test_megxl_permutation_null_sits_at_chance_and_p_is_floored():
    rng = np.random.default_rng(1)
    vocab = rng.normal(size=(60, 32))
    labels = np.repeat(np.arange(60), 8)
    pred = vocab[labels] + 0.1 * rng.normal(size=(len(labels), 32))
    res = rx.permutation_null(pred, labels, vocab, 200, rng)
    assert res["observed"] == pytest.approx(1.0)
    assert res["mean"] == pytest.approx(rx.K / rx.RETRIEVAL, abs=0.03)
    assert res["p"] == pytest.approx(1 / 201)


def test_megxl_reads_upstream_final_results_and_split_log(tmp_path):
    f = tmp_path / "final_results.txt"
    f.write_text("CrissCross Word Classification - Test Results at Best Validation Epoch\n" + "=" * 60 + "\n\n"
                 "loss: 12.3456\nbalanced_top10_accuracy_retrieval50: 0.5730\nn_samples_retrieval50: 4321\n")
    assert rx.read_final_results(f) == {"loss": 12.3456, "balanced_top10_accuracy_retrieval50": 0.573,
                                        "n_samples_retrieval50": 4321.0}
    pre = "2026-12-04 12:00:00,000 - __main__ - INFO - "
    log = "".join(pre + line + "\n" for line in [
        "Total segments across all sessions: 1000", "Split sizes before train subsampling:",
        "  Train: 790 segments (79.0%)", "  Val: 105 segments (10.5%)", "  Test: 98 segments (9.8%)",
        "  Skipped incomplete train segments: 7", "  Original: 790 segments", "  Subsampled: 197 segments",
        "  Total unique words (vocabulary size): 12345"])
    assert rx.split_stats(log) == {"segments_total": 1000, "train_segments": 790, "val_segments": 105,
                                   "test_segments": 98, "train_incomplete_skipped": 7, "train_subsampled": 197,
                                   "vocabulary_size": 12345, "train_fraction_of_all_segments": 0.197}


def test_megxl_overrides_full_prepare_and_smoke():
    args = (Path("/d/libribrain"), Path("/r/out"), Path("/r/cache"), Path("/c/meg-xl-med.ckpt"),
            Path("/u/biocodec_ckpt.pt"), 43, 1.0, "cuda", 3, True)
    full = rx.overrides(*args)
    assert {"--config-name=eval_criss_cross_word_classification_libribrain", "data.root=/d/libribrain",
            "data.train_pct=1.0", "seed=43", "model.use_gradient_checkpointing=true",
            "+evaluation.random_noise_test.enabled=true", "logging.save_dir=/r/out",
            "model.criss_cross_checkpoint=/c/meg-xl-med.ckpt", "data.cache_dir=/r/cache/preproc"} <= set(full)
    assert not any(o.startswith("training.num_epochs") for o in full)
    assert "training.num_epochs=0" in rx.overrides(*args, epochs=0)
    assert "training.num_epochs=1" in rx.overrides(*args, epochs=1)


def _megxl_outputs(d, metric, noise=True, **log_kw):
    """A finished seed directory: the npz files, and final_results.txt and the log as upstream writes them, with
    `metric` printed for the best epoch in place of the value of these predictions when given."""
    rng = np.random.default_rng(2)
    vocab = rng.normal(size=(70, 8)).astype(np.float32)
    labels = rng.integers(0, 70, 500)
    pred = (vocab[labels] + 0.8 * rng.normal(size=(500, 8))).astype(np.float32)
    np.savez(d / "target_embeddings.npz", words=np.array([f"w{i}" for i in range(70)]), target_embeddings=vocab)
    np.savez(d / "best_test_predictions.npz", predicted_embeddings=pred, word_label=labels)
    if noise:
        np.savez(d / "best_test_random_noise_predictions.npz", word_label=labels,
                 predicted_embeddings=rng.normal(size=(500, 8)).astype(np.float32))
    final, log = megxl_fixtures.upstream_text(pred, labels, vocab, metric, out=str(d), **log_kw)
    (d / "final_results.txt").write_text(final)
    (d / "log").write_text(log)
    return rx.balanced_topk(pred, labels, vocab) if metric is None else metric


def test_megxl_summarise_run_keeps_both_values_and_the_epoch_each_comes_from(tmp_path):
    value = _megxl_outputs(tmp_path, None)
    s = rx.summarise_run(tmp_path, np.random.default_rng(0), 50)
    assert s[rx.METRIC] == pytest.approx(value) and abs(s["recompute_minus_upstream"]) <= 5e-5
    assert s["n_test_words"] == 500 and s["chance"] == 0.2
    assert s["random_noise_input"][rx.METRIC] == pytest.approx(0.2, abs=0.1)
    p = s["provenance"]
    assert (p["npz_epoch"], p["npz_saves_in_log"], p["final_results_epochs_in_log"]) == (3, [1, 2, 3], [3])
    assert p["same_epoch"] and p["same_test_samples"]
    c = p["test_counts"]
    assert c["npz_rows"] == 500 and c["npz_retrieval50"] == c["n_samples_retrieval50"]
    assert c["n_samples_retrieval50"] + c["n_skipped_retrieval50"] == 500 and c["npz_retrieval250"] == 500


def test_megxl_a_difference_alone_does_not_refuse_a_seed_but_is_recorded(tmp_path):
    """Upstream's two passes over the same weights are separate random draws (eval-mode attention dropout), so the
    printed and recomputed values are not held to a tolerance; they are tied to one epoch instead."""
    value = _megxl_outputs(tmp_path, None)
    _megxl_outputs(tmp_path, value - 0.0021)  # the best epoch printed a different draw, as seed 42 did
    s = rx.summarise_run(tmp_path, np.random.default_rng(0), 20)
    assert s[rx.METRIC] == pytest.approx(value)
    assert s["recompute_minus_upstream"] == pytest.approx(value - round(value - 0.0021, 4), abs=1e-6)
    assert s["upstream_final_results"][rx.METRIC] == pytest.approx(round(value - 0.0021, 4))
    assert s["provenance"]["same_epoch"]


def test_megxl_refuses_an_npz_saved_in_another_epoch_than_final_results(tmp_path):
    # epoch 4's save was cut off before checkpoint_latest.pt; the resumed run never beat epoch 3 again
    _megxl_outputs(tmp_path, None, extra_npz_epoch=4)
    p = rx.provenance(tmp_path, np.load(tmp_path / "best_test_predictions.npz")["word_label"])
    assert (p["npz_epoch"], p["final_results_epochs_in_log"], p["same_epoch"]) == (4, [3], False)
    with pytest.raises(SystemExit, match="saved last in epoch 4, but final_results.txt prints the test accuracies of "
                                         r"epoch\(s\) \[3\]"):
        rx.summarise_run(tmp_path, np.random.default_rng(0), 20)


def test_megxl_refuses_an_npz_the_log_does_not_tie_to_an_epoch(tmp_path):
    _megxl_outputs(tmp_path, None)
    log = (tmp_path / "log").read_text()
    (tmp_path / "log").write_text("".join(l + "\n" for l in log.splitlines() if "best_test_predictions.npz" not in l))
    with pytest.raises(SystemExit, match="no save of best_test_predictions.npz"):
        rx.summarise_run(tmp_path, np.random.default_rng(0), 20)
    (tmp_path / "log").unlink()
    with pytest.raises(SystemExit, match="no save of best_test_predictions.npz"):
        rx.summarise_run(tmp_path, np.random.default_rng(0), 20)


def test_megxl_refuses_an_npz_with_other_test_samples_than_final_results(tmp_path):
    _megxl_outputs(tmp_path, None)
    f = tmp_path / "final_results.txt"
    n = rx.read_final_results(f)["n_samples_retrieval50"]
    f.write_text(f.read_text().replace(f"n_samples_retrieval50: {n:.4f}", f"n_samples_retrieval50: {n + 1:.4f}"))
    with pytest.raises(SystemExit, match="does not hold the test samples"):
        rx.summarise_run(tmp_path, np.random.default_rng(0), 20)


def test_megxl_log_epochs_reads_upstream_lines_across_a_resume():
    pre = "[2026-12-09 22:51:55,287][__main__][INFO] - "
    text = "\n".join([
        pre, "Epoch 6/50", f"{pre}  [Retrieval 50] Test top-10: 0.6244, balanced: 0.6060",
        f"{pre}  [Retrieval 50] Test/Sherlock1 top-10: 0.1000, balanced: 0.1000 (n=3)",
        f"{pre}  [datafit50] Test top-10: 0.2000, balanced: 0.2000 (n=9)",
        f"{pre}  [Retrieval 250] Test top-10: 0.4115, balanced: 0.2373",
        f"{pre}Saved prediction embeddings artifact: /r/pct1_seed42/best_test_random_noise_predictions.npz",
        pre, "Epoch 7/50", "Training:  40%|####      | 2400/6016",  # cut off by a preemption
        "", "=== run_megxl attempt: resume (epoch 6 of 50 done, patience 2/10) 2026-12-09T22:49:30Z ===",
        pre, "Epoch 7/50", f"{pre}  [Retrieval 50] Test top-10: 0.5893, balanced: 0.5721",
        f"{pre}Saved prediction embeddings artifact: /r/pct1_seed42/best_test_predictions.npz"])
    b = rx.log_epochs(text)
    assert [x["epoch"] for x in b] == [6, 7, 7] and [x["npz_saved"] for x in b] == [False, False, True]
    assert b[0]["test"] == {"top10_accuracy_retrieval50": "0.6244", rx.METRIC: "0.6060",
                            "top10_accuracy_retrieval250": "0.4115", "balanced_top10_accuracy_retrieval250": "0.2373"}
    assert b[1]["test"] == {} and b[2]["test"] == {"top10_accuracy_retrieval50": "0.5893", rx.METRIC: "0.5721"}


def test_hpo_launch_peak_report_round_trips_through_run_megxl(monkeypatch, capsys, tmp_path):
    import sys
    import types
    monkeypatch.setitem(sys.modules, "torch", None)
    assert hpo_launch.report_peak() is None  # torch never imported: no line, no error
    cuda = types.SimpleNamespace(is_initialized=lambda: True, max_memory_allocated=lambda: 21 << 30,
                                 max_memory_reserved=lambda: (23 << 30) + 5)
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=cuda))
    assert hpo_launch.report_peak() == (21504, 23552)
    (tmp_path / "log").write_text("noise\n" + capsys.readouterr().out)
    assert rx.peak_cuda(tmp_path / "log") == {"allocated_mib": 21504, "reserved_mib": 23552}


def test_megxl_conditions_have_no_dots_for_targets_lookup():
    assert [rx.condition(p) for p in (1.0, 0.13, 0.25, 0.01)] == ["train100", "train13", "train25", "train1"]
    from synaptext.targets import lookup
    summary = {rx.condition(1.0): {rx.METRIC: 0.63}}
    assert lookup(summary, "train100", rx.METRIC) == 0.63


# ---- No model training on CPU: cpu_rule, the three runners, both launchers ----

from families.listening_meg import bm_launch

_GPU_ENV = ("SYNAPTEXT_GPU_GRANTED", "SYNAPTEXT_GPU_MEM_MIB", "SYNAPTEXT_JOB_ID", "SYNAPTEXT_CPU_STAGE", "CUDA_VISIBLE_DEVICES")


def _env_without_a_card(**extra):
    """This environment minus bench's grant and any card choice, plus extra."""
    return {**{k: v for k, v in os.environ.items() if k not in _GPU_ENV}, **extra}


def _has(py, mods):
    return py.exists() and subprocess.run([str(py), "-c", f"import {mods}"], capture_output=True).returncode == 0


def test_cpu_is_only_for_the_prepare_and_aggregate_stages():
    from families.listening_meg import cpu_rule  # imported here, so a checkout without it fails only these tests
    assert cpu_rule.cpu_stage_env("cuda") == {} and cpu_rule.cpu_stage_env("cuda", "train") == {}
    assert cpu_rule.cpu_stage_env("cpu", "prepare") == {"CUDA_VISIBLE_DEVICES": "", "SYNAPTEXT_CPU_STAGE": "prepare"}
    assert cpu_rule.cpu_stage_env("cpu", "aggregate") == {"CUDA_VISIBLE_DEVICES": "", "SYNAPTEXT_CPU_STAGE": "aggregate"}
    for stage in (None, "train", "eval", "all"):
        with pytest.raises(SystemExit, match="no model training on CPU"):
            cpu_rule.cpu_stage_env("cpu", stage)
    assert hpo_launch.CPU_STAGE_ENV == bm_launch.CPU_STAGE_ENV == cpu_rule.CPU_STAGE_ENV  # runners and launchers agree


@pytest.mark.parametrize("launcher", [hpo_launch, bm_launch], ids=["hpo_launch", "bm_launch"])
def test_launchers_refuse_to_start_without_cuda_unless_the_runner_declared_prepare(launcher):
    # an aggregate pass starts no launcher that trains, so a launcher refuses it like any undeclared stage
    for env in ({}, {"SYNAPTEXT_CPU_STAGE": ""}, {"SYNAPTEXT_CPU_STAGE": "train"}, {"SYNAPTEXT_CPU_STAGE": "aggregate"}):
        with pytest.raises(SystemExit, match="refusing to train on CPU"):
            launcher.require_cuda(env, cuda_available=False)
    assert launcher.require_cuda({"SYNAPTEXT_CPU_STAGE": "prepare"}, cuda_available=False) == "cpu (stage prepare)"
    assert launcher.require_cuda({}, cuda_available=True) == "cuda"


@pytest.mark.parametrize("argv", [
    ["run_libribrain", "--task", "speech", "--smoke", "--device", "cpu"],
    ["run_megxl", "--smoke", "--device", "cpu"],
    ["run_brainmagick", "--smoke", "--device", "cpu"],
], ids=["run_libribrain", "run_megxl", "run_brainmagick"])
def test_runners_refuse_a_cpu_smoke_run_before_writing_anything(tmp_path, argv):
    # A smoke run trains (1 epoch of a few batches), so it is refused on CPU like any training run.
    env = _env_without_a_card(SYNAPTEXT_ROOT=str(tmp_path / "root"), SYNAPTEXT_RUNS=str(tmp_path / "runs"),
                              SYNAPTEXT_DATA=str(tmp_path / "data"))
    r = subprocess.run([sys.executable, "-m", f"families.listening_meg.{argv[0]}", *argv[1:]], cwd=_REPO, env=env,
                       capture_output=True, text=True, timeout=300)
    assert r.returncode != 0 and "no model training on CPU" in r.stderr, r.stderr[-1500:]
    assert not (tmp_path / "runs").exists(), "refused before creating a run directory"


def test_hpo_launch_never_starts_the_training_script_on_cpu(tmp_path):
    if not _has(_PNPL_PY, "torch, h5py"):
        pytest.skip("needs envs/listening_meg_pnpl (torch, h5py)")
    script = tmp_path / "train.py"
    script.write_text("import pathlib, sys\npathlib.Path(sys.argv[1]).write_text('trained')\n")
    env = _env_without_a_card(CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(_REPO))  # no card visible: CUDA unavailable
    cmd = [str(_PNPL_PY), "-m", "families.listening_meg.hpo_launch", str(script), str(tmp_path / "ran")]
    r = subprocess.run(cmd, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode != 0 and "refusing to train on CPU" in r.stderr, r.stderr[-1500:]
    assert not (tmp_path / "ran").exists()
    r = subprocess.run(cmd, cwd=tmp_path, env={**env, "SYNAPTEXT_CPU_STAGE": "prepare"}, capture_output=True, text=True,
                       timeout=300)
    assert r.returncode == 0 and (tmp_path / "ran").read_text() == "trained", r.stderr[-1500:]
    assert "hpo_launch: device cpu (stage prepare)" in r.stdout


def test_bm_launch_never_starts_brainmagick_training_on_cpu(tmp_path):
    py = next((p for p in (_BM_PY, _PNPL_PY) if _has(p, "torch")), None)  # bm_launch runs in envs/listening_meg_bm
    if py is None:
        pytest.skip("needs envs/listening_meg_bm or envs/listening_meg_pnpl (torch)")
    env = _env_without_a_card(CUDA_VISIBLE_DEVICES="")
    cmd = [str(py), str(_REPO / "families/listening_meg/bm_launch.py"), "train", "dset.n_recordings=2"]
    r = subprocess.run(cmd, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode != 0 and "refusing to train on CPU" in r.stderr, r.stderr[-1500:]
    assert "bm_launch: device" not in r.stdout
    # Declared prepare passes the guard (bm.train itself is not importable from tmp_path, so it stops right after).
    r = subprocess.run(cmd, cwd=tmp_path, env={**env, "SYNAPTEXT_CPU_STAGE": "prepare"}, capture_output=True, text=True,
                       timeout=300)
    assert "bm_launch: device cpu (stage prepare)" in r.stdout, r.stdout[-1500:] + r.stderr[-1500:]


# ---- One seed per card: --resume, --no-record and the CPU aggregate pass (run_libribrain, run_brainmagick) ----

def _libribrain_run(raw, name, seeds, rng):
    """Saved outputs of finished seeds, as hpo.py (results.json) and run_libribrain (train.json) leave them."""
    for k in seeds:
        out = raw / f"seed{k}"
        y = rng.integers(0, 2, 400)
        p = np.where(rng.random(400) < 0.8, y, 1 - y)
        test, val = rl.result_files(out, name, k)
        for f in (test, val):
            f.parent.mkdir(parents=True)
        test.write_text(json.dumps(_fake_results(y, p, rl.f1_class(1)(y, p))))
        val.write_text(json.dumps(_fake_results(y, p, 0.5)))
        (out / "train.json").write_text(json.dumps({
            "seed": k, "secs": 100 + k, "start": 1000.0 + k, "end": 2000.0 + 10 * k, "start_utc": "s", "end_utc": "e",
            "device": "cuda", "gpu": {"bench_granted": [k]}, "seeds_at_once": 1, "workers": 2, "smoke": False}))
        (out / "readonly_guard.json").write_text(json.dumps({"n_files": 0, "changed": []}))


def _capture(monkeypatch, module, tmp_path):
    written = {}

    def fake(family, method, run_id, payload):
        written.update(payload)
        return tmp_path / "record.json"
    monkeypatch.setattr(module, "write_record", fake)
    return written


def test_libribrain_aggregate_writes_the_record_a_single_invocation_would(tmp_path, monkeypatch):
    run_id, seeds = "20261208T000000Z-speech", [0, 1, 2]
    raw, name = tmp_path / run_id, f"{run_id}-speech"
    _libribrain_run(raw, name, seeds, np.random.default_rng(5))
    written = _capture(monkeypatch, rl, tmp_path)
    rl.aggregate("speech", "libribrain_speech", run_id, raw, seeds, 50)
    # A single invocation summarises the same saved outputs with the same two functions, after its seeds finish.
    summary, rows = rl.summarise_all("speech", "libribrain_speech", seeds,
                                     rl.summarise_run("speech", raw, name, seeds, 50), False)
    assert written["summary"] == summary and written["comparison"] == rows and rows
    assert [r["target_id"] for r in rows] == ["libribrain-speech-f1"]
    # The nulls come from one generator in seed order: seed 1's is drawn after seed 0's, not from a fresh generator.
    alone = rl.summarise_run("speech", raw, name, [1], 50)[1]["circular_null"]
    assert written["summary"]["per_seed"][1]["circular_null"] != alone
    assert written["summary"]["per_seed"][2]["secs"] == 102
    assert written["seeds"] == seeds and written["device"] == "cuda" and written["seeds_at_once"] == 1
    assert written["gpu"] == {"0": {"bench_granted": [0]}, "1": {"bench_granted": [1]}, "2": {"bench_granted": [2]}}
    assert written["wall_secs"] == 1020  # first seed's start (1000) to the last seed's end (2020)
    assert written["readonly_guard"] == {"n_files": 0, "changed": []}
    assert written["aggregate"]["device"] == "cpu" and written["split_units"]["test"].startswith("session")


def test_libribrain_aggregate_refuses_a_run_with_an_unfinished_seed(tmp_path, monkeypatch):
    run_id = "20261208T000000Z-speech"
    raw, name = tmp_path / run_id, f"{run_id}-speech"
    _libribrain_run(raw, name, [0, 1, 2], np.random.default_rng(5))
    (raw / "seed1" / "train.json").unlink()  # seed 1 was cut off: results may exist, train.json does not
    written = _capture(monkeypatch, rl, tmp_path)
    assert not rl.seed_done(raw, name, 1) and rl.seed_done(raw, name, 0)
    with pytest.raises(SystemExit, match=r"seeds \[1\] have not finished"):
        rl.aggregate("speech", "libribrain_speech", run_id, raw, [0, 1, 2], 50)
    assert not written


def test_libribrain_clear_partial_drops_the_cut_off_attempt_and_keeps_its_log(tmp_path):
    out = tmp_path / "seed0"
    (out / "checkpoints").mkdir(parents=True)
    (out / "checkpoints" / "epoch=3.ckpt").write_text("x")
    (out / "results" / "test-best-r-hpo-0").mkdir(parents=True)
    (out / "config.yaml").write_text("c")
    (out / "log").write_text("first")
    rl.clear_partial(out)
    assert not (out / "checkpoints").exists() and not (out / "results").exists()
    assert (out / "log.1").read_text() == "first" and (out / "config.yaml").exists()
    (out / "log").write_text("second")
    rl.clear_partial(out)
    assert (out / "log.1").read_text() == "first" and (out / "log.2").read_text() == "second"


def test_brainmagick_aggregate_reads_each_seeds_result_and_writes_one_record(tmp_path, monkeypatch):
    from families.listening_meg import run_brainmagick as rb
    seeds, raw = [2036, 2037, 2038], tmp_path / "20261208T000000Z-all"
    for i, s in enumerate(seeds):
        d = rb.seed_dir(raw, s)
        d.mkdir(parents=True)
        r = {"top1": 0.40 + i / 100, "top5": 0.6, "top10": 0.70, "n_test_samples": 5000, "n_candidates": 1363,
             "null": {"top1": {"p": 0.001}, "top10": {"p": 0.001}}, "sig": f"sig{s}"}
        gpu = {"bench_granted": [i]}
        (d / "train.json").write_text(json.dumps({
            "seed": s, "sig": f"sig{s}", "train_secs": 10, "start": 100.0 + i, "end": 200.0, "start_utc": "a",
            "end_utc": "b", "device": "cuda", "gpu": gpu, "overrides": ["model=clip_conv"], "workers": 5,
            "smoke": False}))
        (d / "result.json").write_text(json.dumps({"result": r, "end": 300.0 + i, "end_utc": "c", "device": "cuda",
                                                   "gpu": gpu}))
    written = _capture(monkeypatch, rb, tmp_path)
    rb.aggregate(raw.name, raw, seeds)
    per_seed = {s: json.loads((rb.seed_dir(raw, s) / "result.json").read_text())["result"] for s in seeds}
    assert written["summary"] == rb.summarise(seeds, per_seed, False)[0]  # what the eval stage's record holds
    assert written["summary"]["all"]["top1"] == pytest.approx(0.41)
    assert written["summary"]["all"]["candidates_match_paper"] is True
    assert sorted(r["target_id"] for r in written["comparison"]) == ["gwilliams-bm-top1", "gwilliams-bm-top10"]
    assert written["wall_secs"] == 202  # first training start (100) to the last eval end (302)
    assert written["gpu"]["2038"] == {"train": {"bench_granted": [2]}, "eval": {"bench_granted": [2]}}
    assert written["overrides"] == ["model=clip_conv"] and written["device"] == "cuda" and written["n_seeds"] == 3
    (rb.seed_dir(raw, 2037) / "result.json").unlink()
    written.clear()
    with pytest.raises(SystemExit, match=r"seeds \[2037\] have no result.json"):
        rb.aggregate(raw.name, raw, seeds)
    assert not written


@pytest.mark.parametrize("argv, msg", [
    (["run_libribrain", "--task", "phoneme", "--no-record", "--device", "cuda"], "--no-record needs --resume"),
    (["run_libribrain", "--task", "phoneme", "--device", "cpu", "--resume", "20261208T000000Z-phoneme"],
     "does not exist"),
    (["run_libribrain", "--task", "phoneme", "--device", "cpu", "--resume", "r", "--no-record"],
     "no model training on CPU"),
    (["run_brainmagick", "--stage", "aggregate", "--device", "cpu"], "need --resume"),
    (["run_brainmagick", "--stage", "aggregate", "--device", "cuda", "--resume", "r"], "runs on CPU"),
    (["run_brainmagick", "--stage", "aggregate", "--device", "cpu", "--resume", "r"], "does not exist"),
    (["run_brainmagick", "--no-record", "--device", "cpu", "--resume", "r"], "no model training on CPU"),
], ids=["lb-no-record-without-resume", "lb-aggregate-unknown-run", "lb-no-record-on-cpu",
        "bm-aggregate-without-resume", "bm-aggregate-on-cuda", "bm-aggregate-unknown-run", "bm-no-record-on-cpu"])
def test_per_seed_options_refuse_bad_combinations_before_writing_anything(tmp_path, argv, msg):
    env = _env_without_a_card(SYNAPTEXT_ROOT=str(tmp_path / "root"), SYNAPTEXT_RUNS=str(tmp_path / "runs"),
                              SYNAPTEXT_DATA=str(tmp_path / "data"))
    r = subprocess.run([sys.executable, "-m", f"families.listening_meg.{argv[0]}", *argv[1:]], cwd=_REPO, env=env,
                       capture_output=True, text=True, timeout=300)
    assert r.returncode != 0 and msg in r.stderr, r.stderr[-1500:]
    assert not (tmp_path / "runs").exists(), "refused before creating a run directory"
