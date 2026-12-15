"""For every phase: no model training on CPU, at all. CPU is only for light checks, I/O,
recomputes and unit tests; a run that trains needs a gated GPU, and when no card passes the gate it does not start.

Phase 4 enforces this at both ends:
  - the runners (run_libribrain, run_megxl, run_brainmagick) accept --device cpu only for two stages that train
    nothing: "prepare" (run_megxl, run_brainmagick: caches) and "aggregate" (run_libribrain --resume, run_brainmagick
    --stage aggregate --resume: read the saved per-seed outputs of a run whose seeds were trained in separate GPU
    invocations, and write its one record). Smoke tests train too, so they need a GPU like any other training run;
  - the launchers (hpo_launch, and bm_launch train/eval) refuse to start upstream without a usable CUDA device unless
    the runner declared "prepare" in CPU_STAGE_ENV (an aggregate pass starts no launcher that trains). Without this
    check upstream would fall back to CPU by itself: libribrain-experiments builds its Trainer with
    accelerator="auto", and our hpo.py patch moves the best model to "cpu" when no card is visible.
The launchers keep their own copy of the check (bm_launch runs in a Python 3.8 env without this package on its path);
tests/test_listening_meg.py checks that all three agree on CPU_STAGE_ENV.
"""
CPU_STAGE_ENV = "SYNAPTEXT_CPU_STAGE"
CPU_STAGES = ("prepare", "aggregate")


def cpu_stage_env(device, stage=None):
    """Runner side, after bench's grant is applied. {} for cuda. For cpu, the variables that hide every card and
    declare the stage to the launcher; SystemExit unless the stage trains nothing."""
    if device != "cpu":
        return {}
    if stage not in CPU_STAGES:
        raise SystemExit("no model training on CPU: --device cpu is only for "
                         "--stage prepare and the aggregate pass of a finished run (--resume <run_id>); smoke tests "
                         "and training run on a gated GPU (`synaptext run <id> --gpu <card>`, or --gpu <card>)")
    return {"CUDA_VISIBLE_DEVICES": "", CPU_STAGE_ENV: stage}
