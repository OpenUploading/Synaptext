import pytest

from synaptext.gpu import (SHARED_HEADROOM_MIB, SHARED_MAX_UTIL_PCT, SHARED_MIN_FREE_MIB, GpuRefused, bench_device,
                       bench_grant, check, guard_reserved, shared_allowed)

FILE = """notes
GUARD_RESERVED: 3 5 6 7   # old line
prose mentioning GUARD_RESERVED: 1 inside text is ignored
GUARD_RESERVED: 0 1 2 3 4 5 6 7 # latest wins
"""
IDLE = {"index": 4, "memory_used_mib": 0, "n_procs": 0}


def test_last_guard_line_wins():
    assert guard_reserved(FILE) == set(range(8))
    assert guard_reserved("no guard here") == set()


def test_refuses_unapproved_card_even_if_idle():
    with pytest.raises(GpuRefused, match="not in SYNAPTEXT_GPU_APPROVED"):
        check(4, IDLE, guard_reserved(FILE), ok=set())


def test_refuses_busy_card_even_if_approved():
    with pytest.raises(GpuRefused, match="busy"):
        check(4, {"index": 4, "memory_used_mib": 70000, "n_procs": 1}, set(), ok={4})
    with pytest.raises(GpuRefused, match="busy"):
        check(4, {"index": 4, "memory_used_mib": 0, "n_procs": 1}, set(), ok={4})


def test_allows_approved_idle_card():
    check(4, IDLE, guard_reserved(FILE), ok={4})
    assert check(4, IDLE, set(), ok={4}, shared={4}) is False  # idle card: not marked shared even if allowed


# a card held by a paused foreign process: 47 GB used of 80 GB, about 33 GB free
HELD = {"index": 0, "memory_used_mib": 47131, "memory_total_mib": 81920, "n_procs": 1, "util_pct": 0.0,
        "procs": [{"pid": 12345, "used_mib": 47120}]}


def test_shared_override_passes_busy_card_with_enough_free_memory():
    assert check(0, HELD, set(), ok={0}, shared={0}) is True


def test_shared_override_needs_the_card_to_be_approved_too():
    with pytest.raises(GpuRefused, match="not in SYNAPTEXT_GPU_APPROVED"):
        check(0, HELD, set(), ok=set(), shared={0})


def test_shared_override_is_per_card():
    with pytest.raises(GpuRefused, match="busy"):
        check(0, HELD, set(), ok={0, 1}, shared={1})


def test_shared_override_refuses_when_free_memory_is_short():
    tight = {**HELD, "memory_used_mib": HELD["memory_total_mib"] - SHARED_MIN_FREE_MIB + 1}
    with pytest.raises(GpuRefused, match="MiB free"):
        check(0, tight, set(), ok={0}, shared={0})
    exact = {**HELD, "memory_used_mib": HELD["memory_total_mib"] - SHARED_MIN_FREE_MIB}
    assert check(0, exact, set(), ok={0}, shared={0}) is True



def test_shared_card_needs_the_jobs_peak_plus_headroom():
    free = HELD["memory_total_mib"] - HELD["memory_used_mib"]  # 34789 MiB
    assert check(0, HELD, set(), ok={0}, shared={0}, need_mib=free - SHARED_HEADROOM_MIB) is True
    with pytest.raises(GpuRefused, match="expected peak"):
        check(0, HELD, set(), ok={0}, shared={0}, need_mib=free - SHARED_HEADROOM_MIB + 1)


def test_shared_card_is_full_above_the_utilization_cap():
    with pytest.raises(GpuRefused, match="mean utilization 100%"):
        check(0, {**HELD, "util_pct": 100.0}, set(), ok={0}, shared={0})
    assert check(0, {**HELD, "util_pct": float(SHARED_MAX_UTIL_PCT)}, set(), ok={0}, shared={0}) is True


def test_busy_card_without_a_utilization_sample_is_refused():
    with pytest.raises(GpuRefused, match="not sampled"):
        check(0, {k: v for k, v in HELD.items() if k != "util_pct"}, set(), ok={0}, shared={0})


def test_a_card_without_a_reading_does_not_refuse_the_others(monkeypatch):
    """Card 1 is in MIG mode (no utilization), card 2 gives no memory: each is judged by itself, card 0 as usual."""
    from synaptext import gpu
    rows = {
        "--query-gpu=index,utilization.gpu": [["0", "40"], ["1", "[N/A]"], ["2", "0"]],
        "--query-gpu=index,pci.bus_id,memory.used,memory.total": [
            ["0", "00000000:26:00.0", "3", "81920"], ["1", "00000000:2B:00.0", "3", "81920"],
            ["2", "00000000:A3:00.0", "[N/A]", "[Not Supported]"]],
        "--query-compute-apps=gpu_bus_id,pid,used_memory": [["00000000:2B:00.0", "7", "[N/A]"]],
    }
    monkeypatch.setattr(gpu, "_smi", lambda *query: rows[query[0]])
    assert gpu.gpu_state(0)["memory_used_mib"] == 3
    assert gpu.sample_util(0, n=2, interval=0) == 40
    assert check(0, gpu.gpu_state(0), set(), ok={0, 1, 2}) is False
    # in use, and its utilization is unknown
    used = {**gpu.gpu_state(1), "util_pct": gpu.sample_util(1, n=2, interval=0)}
    assert (used["n_procs"], used["util_pct"]) == (1, None)
    with pytest.raises(GpuRefused, match="nvidia-smi gives none"):
        check(1, used, set(), ok={0, 1, 2}, shared={1})
    with pytest.raises(GpuRefused, match="GPU 2: nvidia-smi gives no memory reading"):
        gpu.gpu_state(2)


def test_every_approved_card_is_shareable_unless_narrowed(monkeypatch):
    monkeypatch.setenv("SYNAPTEXT_GPU_APPROVED", "0,1,2")
    monkeypatch.delenv("SYNAPTEXT_GPU_SHARED", raising=False)
    assert shared_allowed() == {0, 1, 2}
    monkeypatch.setenv("SYNAPTEXT_GPU_SHARED", "1")
    assert shared_allowed() == {1}

# Under the Rust `synaptext run` supervisor (SYNAPTEXT_JOB_ID set), bench has already gated the card and noted it.


def test_bench_grant_is_none_outside_bench():
    assert bench_grant({}) is None
    assert bench_grant({"SYNAPTEXT_JOB_ID": "", "SYNAPTEXT_GPU_GRANTED": "4"}) is None


def test_bench_grant_lists_the_granted_cards():
    assert bench_grant({"SYNAPTEXT_JOB_ID": "J1", "SYNAPTEXT_GPU_GRANTED": ""}) == []
    assert bench_grant({"SYNAPTEXT_JOB_ID": "J1", "SYNAPTEXT_GPU_GRANTED": "4,5"}) == [4, 5]


def test_bench_grant_refuses_a_bench_without_the_grant_variable():
    with pytest.raises(GpuRefused, match="SYNAPTEXT_GPU_GRANTED"):
        bench_grant({"SYNAPTEXT_JOB_ID": "J1"})


def test_under_bench_the_script_does_not_pick_the_card():
    with pytest.raises(GpuRefused, match="synaptext run .*--gpu"):
        bench_device("cuda", 3, [4])
    with pytest.raises(GpuRefused, match="synaptext run .*--gpu"):
        bench_device("cpu", 3, [])


def test_under_bench_cuda_needs_a_gpu_job():
    with pytest.raises(GpuRefused, match="GPU job"):
        bench_device("cuda", None, [])


def test_under_bench_a_granted_card_is_not_left_idle():
    with pytest.raises(GpuRefused, match="--device cuda"):
        bench_device("cpu", None, [4])


def test_under_bench_device_follows_the_grant():
    assert bench_device("cpu", None, []) == "cpu"
    assert bench_device("cuda", None, [4]) == "cuda"


def test_reservation_notes_go_to_the_workspace_unless_a_site_names_its_file(tmp_path, monkeypatch):
    from synaptext import gpu
    monkeypatch.delenv("SYNAPTEXT_GPU_RESERVATIONS", raising=False)
    monkeypatch.delenv("SYNAPTEXT_GPU_NOTE_TAG", raising=False)
    monkeypatch.setenv("SYNAPTEXT_ROOT", str(tmp_path / "ws"))
    assert gpu.reservations() == tmp_path / "ws" / "GPU_RESERVATIONS.md"
    gpu.note("took GPU 4")
    line = (tmp_path / "ws" / "GPU_RESERVATIONS.md").read_text()
    assert line.startswith("- 20") and line.endswith(" synaptext: took GPU 4\n")
    shared = tmp_path / "shared.md"
    monkeypatch.setenv("SYNAPTEXT_GPU_RESERVATIONS", str(shared))
    monkeypatch.setenv("SYNAPTEXT_GPU_NOTE_TAG", "site tag")
    gpu.note("released GPU 4")
    assert gpu.reservations() == shared and shared.read_text().endswith(" site tag: released GPU 4\n")
