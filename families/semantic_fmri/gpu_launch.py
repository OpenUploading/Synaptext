"""Take one shared GPU with synaptext.gpu and run one script of the patched semantic-decoding working copy on it.

run_gpu.sh calls this. Inside a `synaptext run` job (synaptext.gpu.bench_grant() is not None) bench has already gated the
card, set CUDA_VISIBLE_DEVICES and written the take/release notes: --card must be the granted card, and only step 3
below runs (no second gate, no second notes). By hand, the GPU rule lives in synaptext/gpu.py only:
  1. synaptext.gpu.acquire(card): the share gate (decided 2026-12-04) as bench applies it -- free memory >=
     max(20 GiB, SYNAPTEXT_GPU_MEM_MIB + 10 GiB) and mean utilization <= 90% over 5 x 2 s on a busy card; refuses
     instead of waiting; sets CUDA_VISIBLE_DEVICES. Exit 4 if refused.
  2. synaptext.gpu.note(): the take note in /data/GPU_RESERVATIONS.md (card, expected peak, pid file, log, the ruling).
  3. require_cuda(): SEMDEC_DEVICE must be a CUDA device and torch must see one, else exit non-zero before the script
     starts (no model training on CPU; decoding and evaluation need the GPU too). A job
     whose card is gone fails here instead of falling back to CPU. Then synaptext.gpu.cap_memory():
     torch.cuda.set_per_process_memory_fraction at SYNAPTEXT_GPU_MEM_MIB.
  4. The script runs in this process (so the pid file is the job), then the release note, with the peak memory
     torch allocated. SIGTERM also releases; if the process dies without releasing, run_gpu.sh writes the note.

Usage: python gpu_launch.py --card N --label TEXT --run-dir DIR <script.py> [args...]
"""
import argparse
import os
import runpy
import signal
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.append(str(REPO))
from synaptext import gpu  # noqa: E402


def bench_mode(card, env=os.environ):
    """True inside a bench run job that was granted exactly this card; exit 4 if bench granted another one."""
    grant = gpu.bench_grant(env)
    if grant is None:
        return False
    if grant != [card]:
        print(f"[gpu_launch] refused: bench job {env.get('SYNAPTEXT_JOB_ID')} was granted {grant}, not card {card}", flush=True)
        sys.exit(4)
    return True


def require_cuda(environ=None, cuda_available=None):
    """"cuda" when SEMDEC_DEVICE is a CUDA device and torch sees one; otherwise SystemExit (exit 1), so the script
    never starts on CPU. cuda_available defaults to torch.cuda.is_available(). Every script this launches trains,
    decodes or evaluates; CPU stages (record, data checks) do not go through it."""
    environ = os.environ if environ is None else environ
    device = environ.get("SEMDEC_DEVICE", "")
    if cuda_available is None:
        import torch
        cuda_available = torch.cuda.is_available()
    if not device.startswith("cuda") or not cuda_available:
        raise SystemExit(f"[gpu_launch] refusing to run on CPU: SEMDEC_DEVICE="
                         f"{device or 'unset'}, CUDA available: {cuda_available}, CUDA_VISIBLE_DEVICES="
                         f"{environ.get('CUDA_VISIBLE_DEVICES', 'unset')!r}")
    return "cuda"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--card", type=int, required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("script")
    ap.add_argument("args", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    peak = int(os.environ["SYNAPTEXT_GPU_MEM_MIB"])
    by_bench = bench_mode(a.card)
    if by_bench:
        print(f"[gpu_launch] bench job {os.environ['SYNAPTEXT_JOB_ID']}: card {a.card} gated and noted by bench; "
              f"capping at {peak} MiB only", flush=True)
    else:
        try:
            info = gpu.acquire(a.card, peak)
        except gpu.GpuRefused as e:
            print(f"[gpu_launch] refused: {e}", flush=True)
            sys.exit(4)
        others = ", ".join(f"pid {p['pid']} {p['used_mib']} MiB" for p in info["foreign_procs"]) or "none"
        util = info["util_pct_at_launch"]
        free = info["memory_total_mib"] - info["memory_used_mib_at_launch"]
        print(f"[gpu_launch] {info}", flush=True)
        gpu.note(f"took GPU {a.card} for {a.label} (phase 5 semantic_fmri)"
                 f"{', shared under the share gate' if info['shared'] else ', idle'}; "
                 f"at launch {free} MiB free, utilization {'-' if util is None else f'{util:.0f}%'}, other processes "
                 f"{others}; expected peak {peak} MiB (capped); pid file {a.run_dir / 'pid'}; log {a.run_dir / 'log'}; "
                 f"one-shot, no restart")
        (a.run_dir / "gpu_taken").write_text(f"{a.card}\n")
    taken = a.run_dir / "gpu_taken"

    def on_term(signum, frame):
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, on_term)

    rc, peak_txt = 1, ""
    try:
        require_cuda()
        frac = gpu.cap_memory(0)
        import torch
        print(f"[gpu_launch] device cuda: {torch.cuda.get_device_name(0)} "
              f"(CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']}), "
              f"cap {peak} MiB = {frac:.4f} of the card, torch {torch.__version__} (CUDA {torch.version.cuda})", flush=True)
        script = os.path.realpath(a.script)
        sys.argv = [script] + a.args
        sys.path.insert(0, os.path.dirname(script))
        try:
            runpy.run_path(script, run_name="__main__")
            rc = 0
        except SystemExit as e:
            rc = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
        peak_txt = f", peak allocated {torch.cuda.max_memory_allocated(0) / 2**20:.0f} MiB"
        print(f"[gpu_launch] exit {rc}{peak_txt}, peak reserved {torch.cuda.max_memory_reserved(0) / 2**20:.0f} MiB",
              flush=True)
    finally:
        if not by_bench:  # under synaptext run, bench writes the release note when the job ends
            gpu.note(f"released GPU {a.card} ({a.label} ended, exit {rc}{peak_txt})")
            taken.unlink(missing_ok=True)
    sys.exit(rc)


if __name__ == "__main__":
    main()
