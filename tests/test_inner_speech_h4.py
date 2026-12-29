"""families/inner_speech_eeg/run_h4.py (E1.6): EEGNet is fitted on a GPU or not at all (docs/protocol.md §2). No GPU, no
data, no torch: the parallel fits are replaced by a stub that says when one would start."""
import os
import sys

import pytest

from synaptext import gpu
from families.inner_speech_eeg import run_h4


class FitStarted(Exception):
    pass


@pytest.fixture
def h4(monkeypatch, tmp_path):
    """run_h4.main() with the given arguments, outside `synaptext run` unless the test sets a grant."""
    for k in [k for k in os.environ if k.startswith("SYNAPTEXT_GPU") or k == "SYNAPTEXT_JOB_ID"]:
        monkeypatch.delenv(k)
    monkeypatch.setenv("SYNAPTEXT_RUNS", str(tmp_path / "runs"))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")  # restored after the test, whatever the script sets

    def fit(*a, **k):
        raise FitStarted
    monkeypatch.setattr(run_h4, "Parallel", fit)

    def run(*argv):
        monkeypatch.setattr(sys, "argv", ["run_h4", *argv])
        return run_h4.main()
    return run


def test_a_refused_card_ends_the_run_and_no_fit_starts(h4, monkeypatch, tmp_path):
    def refuse(index, need_mib=None):
        raise gpu.GpuRefused(f"GPU {index} is busy; not starting")
    monkeypatch.setattr(gpu, "acquire", refuse)
    for argv in (["--gpu", "3"], ["--device", "cuda", "--gpu", "3"]):
        with pytest.raises(SystemExit, match="refused: GPU 3 is busy"):
            h4(*argv)
    assert not (tmp_path / "runs").exists()  # refused before the run directory is made


def test_there_is_no_cpu_device(h4, capsys):
    with pytest.raises(SystemExit) as e:
        h4("--device", "cpu")
    assert e.value.code == 2 and "--device" in capsys.readouterr().err
    with pytest.raises(SystemExit, match="needs a GPU"):  # no card named, by hand
        h4()


def test_a_bench_job_without_a_card_is_refused(h4, monkeypatch):
    monkeypatch.setenv("SYNAPTEXT_JOB_ID", "J1")
    monkeypatch.setenv("SYNAPTEXT_GPU_GRANTED", "")
    with pytest.raises(SystemExit, match="refused: .*needs a GPU job"):
        h4()


@pytest.mark.parametrize("argv", [[], ["--device", "cuda"]])
def test_a_bench_job_with_a_card_starts_with_or_without_device_cuda(h4, monkeypatch, argv):
    """`synaptext measure` passes --device cuda; it stays accepted, and it is the default."""
    monkeypatch.setenv("SYNAPTEXT_JOB_ID", "J1")
    monkeypatch.setenv("SYNAPTEXT_GPU_GRANTED", "3")
    with pytest.raises(FitStarted):
        h4(*argv)
