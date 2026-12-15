"""Run an upstream training script inside three guards. run_libribrain.py (hpo.py) and run_megxl.py (MEG-XL's
evaluate_criss_cross_word_classification.py) start every training run this way:

    python -m families.listening_meg.hpo_launch [--dev-spec <spec.json>] <path/to/script.py> [script arguments...]

1. Read-only H5. h5py.File refuses every mode except "r". frozen-pnpl at dc85ce0 writes per-run channel statistics
   back into the H5 files ("r+"). Our H5 files are links into another project's read-only copy
   (/data/libribrain-word-20261110). patches/frozen_pnpl_readonly_stats.diff removes that write; this guard makes any
   other write raise instead of changing the copy. File permissions cannot do this where jobs run as root.
   The one exception is a directory the caller lists in SYNAPTEXT_H5_WRITABLE (os.pathsep-separated), for upstream code
   that writes its own caches (MEG-XL writes re-preprocessed H5 files to data.cache_dir under $SYNAPTEXT_RUNS). The test
   is on the real path, with every link resolved, so a link that points into the copy is still refused.
   The guard is installed before upstream code is imported, so every `h5py.File(...)` call goes through it. DataLoader
   workers are forked on Linux and inherit it.
2. GPU memory cap. When bench granted a shared card it sets SYNAPTEXT_GPU_MEM_MIB (the experiment's gpu_mem_mib), and
   synaptext.gpu.cap_memory() limits this process's CUDA allocator to that much, so the job cannot grow into the other
   users' memory (the share gate for shared cards).
3. No model training on CPU (cpu_rule.py). The script does not start without a usable
   CUDA device, unless the runner declared its CPU prepare stage in SYNAPTEXT_CPU_STAGE (run_megxl --stage prepare,
   upstream with training.num_epochs=0, which trains nothing). Upstream would otherwise fall back to CPU by
   itself: libribrain-experiments builds its Trainer with accelerator="auto".
4. Dev mode, only when the dev layer asks: `--dev-spec <spec.json>` before the script path installs
   families/listening_meg/dev/runtime.py (the run attests its training run keys and validation windows; M4a).
   Without it that module is never imported, so the measurement runs' invocations are unchanged.
At exit it prints the peak CUDA memory the process allocated and reserved (torch.cuda.max_memory_*), when torch
was imported and CUDA initialised, so the measured peak can replace an estimated gpu_mem_mib.
"""
import atexit
import os
import runpy
import sys

READ_ONLY_MODES = frozenset({"r"})
WRITABLE_ENV = "SYNAPTEXT_H5_WRITABLE"
CPU_STAGE_ENV = "SYNAPTEXT_CPU_STAGE"  # = cpu_rule.CPU_STAGE_ENV, set by a runner for --stage prepare only


def inside(name, roots) -> bool:
    """True if name is a file path whose real path (links resolved) lies inside one of the real paths in roots."""
    if not roots or not isinstance(name, (str, bytes, os.PathLike)):
        return False
    real = os.path.realpath(os.fsdecode(os.fspath(name)))
    return any(real == r or real.startswith(r.rstrip(os.sep) + os.sep) for r in roots)


def readonly_h5(h5py_module, writable=()):
    """Replace h5py_module.File with a subclass that raises PermissionError for any mode but "r", unless the file's
    real path is inside one of the `writable` directories. Idempotent (a second call keeps the first wrapper)."""
    orig = h5py_module.File
    if getattr(orig, "_bench_readonly", False):
        return orig
    roots = tuple(os.path.realpath(os.fspath(r)) for r in writable)

    class ReadOnlyFile(orig):
        _bench_readonly = True

        def __init__(self, name, mode="r", *args, **kwargs):
            if mode not in READ_ONLY_MODES and not inside(name, roots):
                raise PermissionError(f"read-only guard (families/listening_meg/hpo_launch.py): h5py.File({name!r}, "
                                      f"mode={mode!r}) refused; LibriBrain H5 files are links into another project's "
                                      f"read-only copy")
            super().__init__(name, mode, *args, **kwargs)

    ReadOnlyFile.__name__ = ReadOnlyFile.__qualname__ = orig.__name__
    h5py_module.File = ReadOnlyFile
    return ReadOnlyFile


def require_cuda(environ=None, cuda_available=None):
    """Guard 3: "cuda", or "cpu (stage prepare)" when the runner declared that stage; otherwise SystemExit, so
    upstream never trains on CPU. cuda_available defaults to torch.cuda.is_available()."""
    environ = os.environ if environ is None else environ
    if environ.get(CPU_STAGE_ENV, "") == "prepare":
        return "cpu (stage prepare)"
    if cuda_available is None:
        import torch
        cuda_available = torch.cuda.is_available()
    if not cuda_available:
        raise SystemExit("hpo_launch: no usable CUDA device; refusing to train on CPU. "
                         "Train under `synaptext run <id> --gpu <card>`; only a runner's --stage prepare runs on CPU.")
    return "cuda"


def cap_gpu_memory():
    """synaptext.gpu.cap_memory() on the one visible card, when bench set a cap and a card is visible. Returns the fraction."""
    if not os.environ.get("SYNAPTEXT_GPU_MEM_MIB", "").strip():
        return None
    if os.environ.get("CUDA_VISIBLE_DEVICES", "").strip() in ("", "-1"):
        return None
    import torch
    if not torch.cuda.is_available():
        return None
    from synaptext.gpu import cap_memory
    return cap_memory(0)


PEAK_LINE = "hpo_launch: peak CUDA memory allocated {alloc} MiB, reserved {res} MiB"


def report_peak():
    """Print the peak CUDA memory of this process, if torch was imported and CUDA initialised. Never raises."""
    torch = sys.modules.get("torch")
    try:
        if torch is None or not torch.cuda.is_initialized():
            return None
        alloc, res = torch.cuda.max_memory_allocated() >> 20, torch.cuda.max_memory_reserved() >> 20
    except Exception:
        return None
    print(PEAK_LINE.format(alloc=alloc, res=res), flush=True)
    return alloc, res


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    dev_spec = None
    if argv[:1] == ["--dev-spec"]:
        if len(argv) < 2:
            raise SystemExit("--dev-spec needs a spec file")
        dev_spec, argv = argv[1], argv[2:]
    if not argv:
        raise SystemExit("usage: python -m families.listening_meg.hpo_launch [--dev-spec <spec.json>] <hpo.py> "
                         "[args...]")
    hpo = os.path.abspath(argv[0])
    device = require_cuda()
    import h5py
    writable = [d for d in os.environ.get(WRITABLE_ENV, "").split(os.pathsep) if d]
    readonly_h5(h5py, writable)
    frac = cap_gpu_memory()
    cap = "none" if frac is None else "%.4f of the card (SYNAPTEXT_GPU_MEM_MIB=%s)" % (frac, os.environ["SYNAPTEXT_GPU_MEM_MIB"])
    where = f" except under {', '.join(writable)}" if writable else ""
    print(f"hpo_launch: device {device}; h5py.File read-only{where}; CUDA memory cap {cap}", flush=True)
    atexit.register(report_peak)
    sys.argv = [hpo, *argv[1:]]
    sys.path.insert(0, os.path.dirname(hpo))  # what `python hpo.py` puts first on sys.path
    if dev_spec is not None:
        from families.listening_meg.dev import runtime
        runtime.install(dev_spec)
        print(f"hpo_launch: dev spec {dev_spec}", flush=True)
    runpy.run_path(hpo, run_name="__main__")


if __name__ == "__main__":
    main()
