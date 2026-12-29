"""GPU guard for run scripts started outside `synaptext run` (docs/protocol.md §2; the same rules as
crates/bench-cli/src/gpu.rs).

A run may take a GPU only when all of these hold:
  1. the index is in SYNAPTEXT_GPU_APPROVED (comma-separated);
  2. the card is idle (no compute process, less than IDLE_MIB in use), or it is not full: a card other processes are
     on passes when it has at least max(SHARED_MIN_FREE_MIB, the job's expected peak + SHARED_HEADROOM_MIB) free
     and its mean utilization over a 10 s sample is at most SHARED_MAX_UTIL_PCT.
The last `GUARD_RESERVED:` line of the reservations file (reservations()) is reported, and a reserved card is refused
unless it is also in SYNAPTEXT_GPU_APPROVED. The guard never waits for a card and never touches other users'
processes: if the card is busy, the run does not start. nvidia-smi gives no number for some values ([N/A]: the utilization
of a card in MIG mode): a card whose memory it does not give is refused, and so is a card in use whose utilization it does
not give. The other cards are judged as usual.

The reservations file is SYNAPTEXT_GPU_RESERVATIONS, else GPU_RESERVATIONS.md in the workspace (SYNAPTEXT_ROOT, default
~/.synaptext): a shared machine's env file names the file its users share. Notes start with SYNAPTEXT_GPU_NOTE_TAG
(default "synaptext").

Every approved card may be shared when it is not full; SYNAPTEXT_GPU_SHARED, when set, narrows sharing to the cards it
lists. The job's expected peak comes from SYNAPTEXT_GPU_MEM_MIB (bench sets it from the experiment's gpu_mem_mib), and
a job on a shared card should cap itself with cap_memory().

Usage in a run script:   dev = require_gpu(int(os.environ["SYNAPTEXT_GPU"]))   # sets CUDA_VISIBLE_DEVICES

Under the Rust `synaptext run` supervisor (SYNAPTEXT_JOB_ID set), bench owns the GPU decision: it has already gated the card,
set CUDA_VISIBLE_DEVICES, written the reservation notes and registered the job. A script launched that way must not
check or note a card itself, which would take a card outside bench's job registry. It uses bench_grant() and
bench_device() instead.
"""
import os
import re
import subprocess
import time
from pathlib import Path

IDLE_MIB = 1000
SHARED_MIN_FREE_MIB = 20 * 1024  # never share a card with less than this free (gpu.share.min_free_mib of a site profile)
SHARED_HEADROOM_MIB = 10 * 1024  # added to the job's expected peak
SHARED_MAX_UTIL_PCT = 90         # a card above this mean utilization is full
UTIL_SAMPLES, UTIL_INTERVAL_S = 5, 2.0


class GpuRefused(RuntimeError):
    pass


def reservations() -> Path:
    """SYNAPTEXT_GPU_RESERVATIONS, else GPU_RESERVATIONS.md in the workspace."""
    p = os.environ.get("SYNAPTEXT_GPU_RESERVATIONS", "").strip()
    if p:
        return Path(p)
    from .paths import workspace_root
    return workspace_root() / "GPU_RESERVATIONS.md"


def note_tag() -> str:
    return os.environ.get("SYNAPTEXT_GPU_NOTE_TAG", "").strip() or "synaptext"


def guard_reserved(text: str) -> set[int]:
    """Indices on the last `GUARD_RESERVED:` line (the convention other tenants' guards read)."""
    lines = re.findall(r"^GUARD_RESERVED:([^#\n]*)", text, flags=re.M)
    return {int(t) for t in lines[-1].split()} if lines else set()


def _indices(var: str) -> set[int]:
    return {int(t) for t in os.environ.get(var, "").replace(",", " ").split()}


def approved() -> set[int]:
    return _indices("SYNAPTEXT_GPU_APPROVED")


def shared_allowed() -> set[int]:
    """Cards that may be shared: every approved card, unless SYNAPTEXT_GPU_SHARED narrows it."""
    if os.environ.get("SYNAPTEXT_GPU_SHARED", "").strip():
        return _indices("SYNAPTEXT_GPU_SHARED")
    return approved()


def share_need_mib(need_mib: int = 0) -> int:
    """Free memory a shared card needs for a job expecting need_mib at peak."""
    return max(SHARED_MIN_FREE_MIB, need_mib + SHARED_HEADROOM_MIB)


def _smi(*query: str) -> list[list[str]]:
    out = subprocess.run(["nvidia-smi", *query, "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout
    return [[c.strip() for c in line.split(",")] for line in out.strip().splitlines() if line.strip()]


def _number(text: str) -> int | None:
    """A value of nvidia-smi; None where it gives no number ([N/A], [Not Supported])."""
    return int(text) if text.isdecimal() else None


def sample_util(index: int, n: int = UTIL_SAMPLES, interval: float = UTIL_INTERVAL_S) -> float | None:
    """Mean utilization of one card over n readings, interval seconds apart; None when nvidia-smi gives none."""
    readings = []
    for k in range(n):
        if k:
            time.sleep(interval)
        rows = {int(i): _number(u) for i, u in _smi("--query-gpu=index,utilization.gpu")}
        if rows[index] is None:
            return None
        readings.append(rows[index])
    return sum(readings) / len(readings)


def gpu_state(index: int) -> dict:
    gpus = {int(i): (bus, _number(mem), _number(tot))
            for i, bus, mem, tot in _smi("--query-gpu=index,pci.bus_id,memory.used,memory.total")}
    if index not in gpus:
        raise GpuRefused(f"GPU {index} does not exist")
    bus, mem, tot = gpus[index]
    if mem is None or tot is None:
        raise GpuRefused(f"GPU {index}: nvidia-smi gives no memory reading for this card; not starting")
    procs = [{"pid": int(p[1]), "used_mib": int(p[2]) if p[2].isdigit() else None}
             for p in _smi("--query-compute-apps=gpu_bus_id,pid,used_memory") if p and p[0].lower() == bus.lower()]
    return {"index": index, "memory_used_mib": mem, "memory_total_mib": tot, "n_procs": len(procs), "procs": procs}


def check(index: int, state: dict, reserved: set[int], ok: set[int], shared: set[int] = frozenset(),
          need_mib: int = 0) -> bool:
    """Pure decision, separated for tests. Returns True if the card is taken shared; raises GpuRefused with the reason.

    A busy card needs `util_pct` in state (the mean of a launch sample) to pass."""
    if index not in ok:
        why = " (on the GUARD_RESERVED line)" if index in reserved else ""
        raise GpuRefused(f"GPU {index} is not in SYNAPTEXT_GPU_APPROVED{why}; not starting")
    busy = state["n_procs"] or state["memory_used_mib"] >= IDLE_MIB
    if not busy:
        return False
    what = f"{state['n_procs']} processes, {state['memory_used_mib']} MiB"
    if index not in shared:
        raise GpuRefused(f"GPU {index} is busy ({what}); not starting")
    free = state.get("memory_total_mib", 0) - state["memory_used_mib"]
    need = share_need_mib(need_mib)
    if free < need:
        raise GpuRefused(f"GPU {index} is busy ({what}) and has {free} MiB free, under the {need} MiB needed to share it "
                         f"(max({SHARED_MIN_FREE_MIB}, expected peak {need_mib} + headroom {SHARED_HEADROOM_MIB})); "
                         f"not starting")
    util = state.get("util_pct")
    if util is None:
        raise GpuRefused(f"GPU {index} is busy ({what}) and its utilization was not sampled, or nvidia-smi gives none; "
                         f"not starting")
    if util > SHARED_MAX_UTIL_PCT:
        raise GpuRefused(f"GPU {index} is full ({what}, mean utilization {util:.0f}% above {SHARED_MAX_UTIL_PCT}%); "
                         f"not starting")
    return True


def acquire(index: int, need_mib: int | None = None) -> dict:
    """Check the card and set CUDA_VISIBLE_DEVICES for this process and its children. Returns what was checked.

    need_mib is the job's expected peak (default: SYNAPTEXT_GPU_MEM_MIB, else 0)."""
    if need_mib is None:
        need_mib = int(os.environ.get("SYNAPTEXT_GPU_MEM_MIB", "0") or 0)
    res = reservations()
    reserved = guard_reserved(res.read_text()) if res.exists() else set()
    state = gpu_state(index)
    if state["n_procs"] or state["memory_used_mib"] >= IDLE_MIB:
        state["util_pct"] = sample_util(index)
    shared = check(index, state, reserved, approved(), shared_allowed(), need_mib)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(index)
    return {"index": index, "shared": shared, "memory_used_mib_at_launch": state["memory_used_mib"],
            "memory_total_mib": state["memory_total_mib"], "util_pct_at_launch": state.get("util_pct"),
            "expected_peak_mib": need_mib, "foreign_procs": state["procs"]}


def cap_memory(device: int = 0) -> float | None:
    """Cap this process's CUDA memory at SYNAPTEXT_GPU_MEM_MIB (the experiment's gpu_mem_mib), so a job on a shared card
    cannot grow into the other users' memory. Returns the fraction set, or None when no cap is configured."""
    raw = os.environ.get("SYNAPTEXT_GPU_MEM_MIB", "").strip()
    if not raw:
        return None
    import torch
    total_mib = torch.cuda.get_device_properties(device).total_memory / 2**20
    frac = min(1.0, int(raw) / total_mib)
    torch.cuda.set_per_process_memory_fraction(frac, device)
    return frac


def bench_grant(env=os.environ) -> list[int] | None:
    """The cards `synaptext run` granted this job, or None when the script was not launched by bench.

    SYNAPTEXT_GPU_GRANTED lists the physical indices ("" for a CPU job); CUDA_VISIBLE_DEVICES already matches it.
    """
    if not env.get("SYNAPTEXT_JOB_ID"):
        return None
    raw = env.get("SYNAPTEXT_GPU_GRANTED")
    if raw is None:
        raise GpuRefused("SYNAPTEXT_JOB_ID is set but SYNAPTEXT_GPU_GRANTED is not: rebuild bench, or run the script directly")
    return [int(x) for x in raw.split(",") if x.strip()]


def bench_device(device: str, gpu: int | None, grant: list[int]) -> str:
    """Check a script's --device / --gpu against bench's grant; returns "cuda" or "cpu"."""
    if gpu is not None:
        raise GpuRefused("launched by bench: pick the card with `synaptext run <id> --gpu <index>`, not the script's --gpu")
    if device == "cuda" and not grant:
        raise GpuRefused("--device cuda under bench needs a GPU job (`synaptext run <id> --gpu <index>`)")
    if device == "cpu" and grant:
        raise GpuRefused(f"bench granted GPU {grant} to this job: pass --device cuda, or launch the job without --gpu")
    return "cuda" if grant else "cpu"


def require_gpu(index: int) -> str:
    acquire(index)
    return "cuda:0"


def note(text: str) -> None:
    """Append one UTC-stamped line to the reservations file (taking or releasing a card)."""
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    res = reservations()
    res.parent.mkdir(parents=True, exist_ok=True)
    with res.open("a") as f:
        f.write(f"- {stamp} {note_tag()}: {text}\n")
