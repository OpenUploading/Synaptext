"""Train and evaluate the upstream EEG-To-Text models from the core env (E2.2, E2.4, E2.5).

The upstream code needs Python 3.8 / torch 1.9 (envs/reading_eeg_wang); synaptext/records.py needs the core env. So
the run scripts (core env) call families/reading_eeg/upstream_shim.py in the wang env as subprocesses, one per
training run and one per evaluation, and parse the files the upstream scripts write:

  Wang      results/<task>-<model>[-teacher_forcing][-intput_noise]-all_decoding_results.{txt,json}
            json: torchmetrics BLEUScore (fractions), ROUGE (percent), WER (fraction); plus bleu*_nltk_bpe:
            NeuSpeech's NLTK corpus_bleu on BART subword tokens, from the ids the shim records
            (decode_ids_<mode>.jsonl), via bleu_matched.py (bleu_nltk_bpe_<mode>.json)
  NeuSpeech score_results/<task>-<model>[-<train>_<test>].txt: NLTK corpus BLEU on subword tokens (fractions),
            `rouge` package ROUGE (fractions), WER (fraction); each line is `name = <python literal>`

Layout of one run: $SYNAPTEXT_RUNS/reading_eeg/<method>/<run_id>/<model>_<train_input>_s<seed>/
  train.log, checkpoints/decoding/{best,last}/<name>.pt (deleted after evaluation), config/decoding/<name>.json,
  eval_<variant>/{results,score_results}/..., eval_<variant>[_tf|_ar].log, eval_shuffled/pairs.json
Every step is skipped when its output already exists, so `--resume <run_id>` continues an interrupted run;
the record's `invocations` keeps every invocation that wrote it (invocations()).
No model training or decoding on CPU: train and eval steps start only on CUDA
(shim(), and upstream_shim.py again inside); --device cpu is only the aggregate stage (cpu_stage()).
"""
import ast
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

from synaptext.paths import REPO, results_root, runs_root
from synaptext.records import bench_commit

FAMILY = "reading_eeg"
HERE = REPO / "families" / "reading_eeg"
SHIM = HERE / "upstream_shim.py"
TASK_DIRS = {"task1": "task1-SR", "task2": "task2-NR", "task3": "task3-TSR", "taskNRv2": "task2-NR-2.0"}
VARIANTS = ("eeg", "noise", "zero", "shuffled")
SEEDS = (312, 1312, 2312)  # k = 0 is the seed both upstream train scripts hard-code


def bench_root() -> Path:
    return Path(os.environ["SYNAPTEXT_ROOT"])


def upstream_src(repo: str) -> Path:
    sub = {"wang": "MikeWangWZHL__EEG-To-Text", "neuspeech": "NeuSpeech__EEG-To-Text"}[repo]
    return bench_root() / "upstream" / sub


def tasks_of(task_name: str) -> list[str]:
    return [t for t in TASK_DIRS if re.search(rf"(^|_){t}($|_)", task_name)]


def make_home(home: Path, pickle_root: Path, task_name: str) -> Path:
    """A stand-in HOME with datasets/ZuCo/<task>/pickle/<task>-dataset.pickle linked from pickle_root."""
    for t in tasks_of(task_name):
        d = TASK_DIRS[t]
        src = pickle_root / d / "pickle" / f"{d}-dataset.pickle"
        if not src.is_file():
            raise SystemExit(f"missing {src}: run families/reading_eeg/preprocess.sh first")
        link = home / "datasets" / "ZuCo" / d / "pickle" / f"{d}-dataset.pickle"
        link.parent.mkdir(parents=True, exist_ok=True)
        if link.is_symlink() or link.exists():
            if link.resolve() == src.resolve():
                continue
            link.unlink()
        link.symlink_to(src)
    return home


def shim(cmd: list[str], cwd: Path, home: Path, log: Path, device: str, extra_env: dict | None = None) -> None:
    """Run upstream_shim.py in the wang env; raise with the log tail on failure.

    Every upstream train and eval step starts here, and only on CUDA: no model training or decoding on CPU (decided
    2026-12-04). A --device cpu run (cpu_stage) that reaches a step without output exits non-zero before
    any subprocess starts; the shim itself refuses again if the card is not usable."""
    if device != "cuda":
        raise SystemExit(f"refusing to start upstream {cmd[0]} on {device} (no model training or decoding on CPU): "
                         f"this step has no output yet ({log}). --device cpu only "
                         "re-aggregates a finished run; run it under `synaptext run <id> --gpu <card> -- --device cuda`")
    cwd.mkdir(parents=True, exist_ok=True)
    q = " ".join(_quote(c) for c in cmd)
    script = (f"source {_quote(str(HERE / 're_env.sh'))} wang && cd {_quote(str(cwd))} && "
              f"HOME={_quote(str(home))} exec python -u {_quote(str(SHIM))} {q}")
    env = dict(os.environ, **(extra_env or {}))
    t0 = time.time()
    with open(log, "w") as f:
        r = subprocess.run(["bash", "-c", script], cwd=cwd, env=env, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        tail = "".join(open(log, errors="replace").readlines()[-30:])
        raise RuntimeError(f"upstream step failed ({r.returncode}) after {time.time() - t0:.0f}s, log {log}:\n{tail}")


def _quote(s: str) -> str:
    return "'" + s.replace("'", "'\"'\"'") + "'"


def save_name(repo: str, model: str, task_name: str, lr1: float, lr2: float, ne1: int, ne2: int, batch: int,
              train_input: str | None) -> str:
    """The checkpoint/config file stem the upstream train script builds (skip step one, pretrained)."""
    name = f"{task_name}_finetune_{model}_skipstep1_b{batch}_{ne1}_{ne2}_{lr1}_{lr2}_unique_sent"
    return name + (f"_{train_input}" if repo == "neuspeech" else "")


def train_args(repo: str, model: str, task_name: str, seed: int, lr1: float, lr2: float, epochs: int, batch: int,
               device: str, train_input: str | None = None, ne1: int = 20, grad_ckpt: bool = False,
               src: Path | None = None, dev_spec: Path | None = None) -> list[str]:
    """upstream_shim.py train arguments. grad_ckpt reaches T5Translator only.

    src and dev_spec are the dev layer's (docs/design/dev-layer.md section 4, permitted change (a)): src is the source tree
    to run (default: the pinned clone, as every measurement runner uses), dev_spec the shim's --dev-spec file. With
    neither, the arguments are exactly the measurement runners' (tests/test_reading_eeg_wang_golden.py)."""
    args = ["train", "--src", str(src if src is not None else upstream_src(repo)), "--seed", str(seed)]
    if grad_ckpt and model == "T5Translator":
        args += ["--grad-ckpt", "t5"]
    if dev_spec is not None:
        args += ["--dev-spec", str(dev_spec)]
    args += ["--", "--model_name", model, "--task_name", task_name, "--one_step", "--pretrained",
             "--not_load_step1_checkpoint", "--num_epoch_step1", str(ne1), "--num_epoch_step2", str(epochs),
             "-lr1", str(lr1), "-lr2", str(lr2), "-b", str(batch), "-s", "./checkpoints/decoding"]
    if repo == "neuspeech":
        args += ["--train_input", train_input]
    return args + ["-cuda", "cuda:0" if device == "cuda" else "cpu"]


def train(repo: str, model: str, task_name: str, seed: int, lr1: float, lr2: float, epochs: int, batch: int,
          workdir: Path, home: Path, device: str, train_input: str | None = None, ne1: int = 20,
          grad_ckpt: bool = False, src: Path | None = None, dev_spec: Path | None = None) -> dict:
    """One upstream training run (one-step recipe: step 2 only, from pretrained weights). Returns paths.

    grad_ckpt: gradient checkpointing for T5Translator (ignored for other models). Whether a finished run used it is
    read back from its train.log, so a resumed run reports how it was trained, not the current flag.
    src, dev_spec: as train_args (the dev layer's; None in every measurement runner)."""
    name = save_name(repo, model, task_name, lr1, lr2, ne1, epochs, batch, train_input)
    ckpt = workdir / "checkpoints" / "decoding" / "best" / f"{name}.pt"
    cfg = workdir / "config" / "decoding" / f"{name}.json"
    done = workdir / "train.done"
    if not done.exists():
        args = train_args(repo, model, task_name, seed, lr1, lr2, epochs, batch, device, train_input, ne1, grad_ckpt,
                          src=src, dev_spec=dev_spec)
        t0 = time.time()
        shim(args, workdir, home, workdir / "train.log", device)
        if not ckpt.is_file() or not cfg.is_file():
            raise RuntimeError(f"training finished without {ckpt} / {cfg}")
        done.write_text(f"{time.time() - t0:.0f}\n")
    return {"name": name, "checkpoint": ckpt, "config": cfg, "train_secs": float(done.read_text().split()[0]),
            "best_dev_loss": best_dev_loss(workdir / "train.log"), "cuda_peak_mib": cuda_peak(workdir / "train.log"),
            "grad_checkpointing": grad_ckpt_used(workdir / "train.log")}


GRAD_CKPT_NOTE = (
    "T5 cells with grad_checkpointing true were trained with gradient checkpointing on the T5 stack "
    "(upstream_shim.py train --grad-ckpt t5; transformers 4.34.1 runs each T5 block through torch 1.9's reentrant "
    "torch.utils.checkpoint, RNG state kept) so t5-large at batch 32 fits a 24 GiB cap. "
    "This is an implementation deviation, not a recipe change, and numerically equivalent at float32 precision "
    "(t5_ckpt_equivalence.py on the real T5Translator + t5-large, 2 samples, dropout on, same seed; run by "
    "tests/test_reading_eeg_e2.py): loss bitwise equal (|diff| 0.0); worst per-tensor gradient difference 3.7e-6 of "
    "the tensor's largest gradient; against a float64 run (dropout 0) checkpointed and upstream gradients differ by "
    "2.8e-6 while upstream itself is 7.6e-5 from float64; checkpointed-over-upstream error vs float64 p95 1.08 "
    "(median 1.00, 583 tensors); parameters after one SGD-momentum step within 6.0e-8. All 48 T5 blocks were "
    "checkpointed and received gradients. BART and Wang cells run upstream as is.")


def grad_ckpt_used(log: Path) -> bool:
    """True when the shim turned on T5 gradient checkpointing for this training run (its train.log says so)."""
    try:
        return "[shim] gradient checkpointing on for" in log.read_text(errors="replace")
    except FileNotFoundError:
        return False


def t5_training(trains: dict) -> dict:
    """Per T5 training run: gradient checkpointing on/off, measured CUDA peak (MiB) and wall time (s), for the record."""
    return {k: {"grad_checkpointing": v.get("grad_checkpointing"), "cuda_peak_mib": v.get("cuda_peak_mib"),
                "train_secs": v.get("train_secs")}
            for k, v in trains.items() if "T5Translator" in str(v.get("name", ""))}


def best_dev_loss(log: Path) -> float | None:
    if not log.exists():
        return None
    m = re.findall(r"Best val loss: ([0-9.]+)", log.read_text(errors="replace"))
    return float(m[-1]) if m else None


def cuda_peak(log: Path) -> dict | None:
    """Peak CUDA memory the shim printed at exit (None on CPU), for setting gpu_mem_mib from a measurement."""
    if not log.exists():
        return None
    m = re.findall(r"\[shim\] CUDA peak reserved (\d+) MiB, peak allocated (\d+) MiB", log.read_text(errors="replace"))
    return {"reserved": int(m[-1][0]), "allocated": int(m[-1][1])} if m else None


def wang_result_path(evaldir: Path, task_name: str, model: str, tf: bool, noise: bool) -> Path:
    return evaldir / "results" / (f"{task_name}-{model}{'-teacher_forcing' if tf else ''}"
                                  f"{'-intput_noise' if noise else ''}-all_decoding_results.json")


def neuspeech_score_path(evaldir: Path, task_name: str, model: str, train_input: str, test_input: str) -> Path:
    tag = "" if (train_input, test_input) == ("EEG", "EEG") else f"-{train_input}_{test_input}"
    return evaldir / "score_results" / f"{task_name}-{model}{tag}.txt"


def evaluate_wang(tr: dict, task_name: str, model: str, variant: str, tf: bool, workdir: Path, home: Path,
                  device: str, src: Path | None = None, dev_spec: Path | None = None) -> dict:
    """One Wang eval cell. src, dev_spec: as train_args (the dev layer's; None in every measurement runner)."""
    ev = workdir / f"eval_{variant}"
    mode = "tf" if tf else "ar"
    out = wang_result_path(ev, task_name, model, tf, variant == "noise")
    ids = ev / f"decode_ids_{mode}.jsonl"
    if not out.exists():
        (ev / "results").mkdir(parents=True, exist_ok=True)
        args = ["eval", "--src", str(src if src is not None else upstream_src("wang")), "--variant", variant]
        if variant == "shuffled":
            args += ["--pairs-out", str(ev / "pairs.json")]
        if dev_spec is not None:
            args += ["--dev-spec", str(dev_spec)]
        args += ["--", "--checkpoint_path", str(tr["checkpoint"]), "--config_path", str(tr["config"]),
                 "-cuda", "cuda:0" if device == "cuda" else "cpu", "-tf", str(tf), "-n", str(variant == "noise")]
        shim(args, ev, home, workdir / f"eval_{variant}_{mode}.log", device,
             extra_env={"SYNAPTEXT_DECODE_IDS_OUT": str(ids)})
    res = parse_wang(out)
    res.update(decoded_stats(out.with_suffix(".txt"), "wang"))
    res.update(matched_bleu(out.with_suffix(".txt"), mode, ids, ev / f"bleu_nltk_bpe_{mode}.json",
                            workdir / f"bleu_nltk_bpe_{variant}_{mode}.log"))
    return res


def matched_bleu(txt: Path, mode: str, ids: Path, out: Path, log: Path) -> dict:
    """NeuSpeech's BLEU on a Wang eval output (bleu_matched.py, wang env, CPU); kept in out, so resumable.

    A scoring failure does not stop a GPU run: the cell gets None values and nltk_bpe_error, and --resume
    scores it again (the eval output and the recorded ids stay on disk)."""
    import json
    if not out.exists():
        cmd = ["score", "--txt", str(txt), "--mode", mode, "--out", str(out)]
        if ids.exists():
            cmd += ["--ids", str(ids)]
        script = (f"source {_quote(str(HERE / 're_env.sh'))} wang && exec python -u "
                  f"{_quote(str(HERE / 'bleu_matched.py'))} {' '.join(_quote(c) for c in cmd)}")
        with open(log, "w") as f:
            r = subprocess.run(["bash", "-c", script], env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
                               stdout=f, stderr=subprocess.STDOUT)
        if r.returncode != 0 or not out.exists():
            err = f"bleu_matched.py failed ({r.returncode}), log {log}"
            print(f"  WARNING {err}:\n{log.read_text()[-1500:]}", flush=True)
            return {"bleu1_nltk_bpe": None, "bleu2_nltk_bpe": None, "bleu3_nltk_bpe": None,
                    "bleu4_nltk_bpe": None, "nltk_bpe_error": err}
    m = json.loads(out.read_text())
    return {"bleu1_nltk_bpe": m["bleu1"], "bleu2_nltk_bpe": m["bleu2"], "bleu3_nltk_bpe": m["bleu3"],
            "bleu4_nltk_bpe": m["bleu4"], "nltk_bpe_targets_from": m["targets_from"],
            "nltk_bpe_predictions_from": m["predictions_from"], "nltk_bpe_impl": m["impl"]}


def cross_task_overlap(pickle_root: Path, task_name: str, out: Path, log: Path) -> dict:
    """Test sentences that are also in a training split, per task (cross_task_overlap.py, wang env, CPU).

    The pickles hold numpy 1.x objects, so the count runs in the wang env. Kept in out, so --resume reads it back.
    A failure does not stop a GPU run: the record gets {"error": ...}, and --resume computes it again."""
    import json
    if not out.exists():
        script = (f"source {_quote(str(HERE / 're_env.sh'))} wang && exec python -u "
                  f"{_quote(str(HERE / 'cross_task_overlap.py'))} --pickle-root {_quote(str(pickle_root))} "
                  f"--task-name {_quote(task_name)} --out {_quote(str(out))}")
        with open(log, "w") as f:
            r = subprocess.run(["bash", "-c", script], env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
                               stdout=f, stderr=subprocess.STDOUT)
        if r.returncode != 0 or not out.exists():
            err = f"cross_task_overlap.py failed ({r.returncode}), log {log}"
            print(f"  WARNING {err}:\n{log.read_text()[-1500:]}", flush=True)
            return {"error": err}
    return json.loads(out.read_text())


def evaluate_neuspeech(tr: dict, task_name: str, model: str, train_input: str, variant: str, workdir: Path,
                       home: Path, device: str) -> dict:
    """One NeuSpeech eval pass: it scores teacher-forced and generate() outputs together."""
    ev = workdir / f"eval_{variant}"
    test_input = "noise" if variant == "noise" else "EEG"
    out = neuspeech_score_path(ev, task_name, model, train_input, test_input)
    if not out.exists():
        (ev / "results").mkdir(parents=True, exist_ok=True)
        (ev / "score_results").mkdir(parents=True, exist_ok=True)
        args = ["eval", "--src", str(upstream_src("neuspeech")), "--variant", variant]
        if variant == "shuffled":
            args += ["--pairs-out", str(ev / "pairs.json")]
        args += ["--", "--checkpoint_path", str(tr["checkpoint"]), "--config_path", str(tr["config"]),
                 "--train_input", train_input, "--test_input", test_input, "-cuda", "cuda:0"]
        shim(args, ev, home, workdir / f"eval_{variant}.log", device)
    res = parse_neuspeech(out)
    txt = out.parent.parent / "results" / out.name.replace(".txt", "-all_decoding_results.txt")
    for mode, stats in decoded_stats(txt, "neuspeech").items():
        res[mode].update(stats)
    return res


def parse_wang(path: Path) -> dict:
    import json
    m = json.loads(path.read_text())
    return {"bleu1": m["bleu-1"], "bleu2": m["bleu-2"], "bleu3": m["bleu-3"], "bleu4": m["bleu-4"],
            "rouge1_f": m["rouge1_fmeasure"] / 100, "rouge1_p": m["rouge1_precision"] / 100,
            "rouge1_r": m["rouge1_recall"] / 100, "wer": m["wer"],
            "metric_impl": "torchmetrics BLEUScore (cumulative, words) / rouge_score / WordErrorRate"}


def parse_score_lines(text: str) -> dict:
    out = {}
    for line in text.splitlines():
        if " = " not in line:
            continue
        k, v = line.split(" = ", 1)
        try:
            out[k.strip()] = ast.literal_eval(v.strip())
        except (ValueError, SyntaxError):
            out[k.strip()] = v.strip()
    return out


def parse_neuspeech(path: Path) -> dict:
    s = parse_score_lines(path.read_text())

    def one(suffix):
        b = s[f"corpus_bleu_score{suffix}"]
        r = s[f"rouge_scores{suffix}"]
        r1 = r.get("rouge-1", {}) if isinstance(r, dict) else {}
        sacre = s[f"sacre_blue_score{suffix}"]
        return {"bleu1": b[0], "bleu2": b[1], "bleu3": b[2], "bleu4": b[3],
                "rouge1_f": r1.get("f"), "rouge1_p": r1.get("p"), "rouge1_r": r1.get("r"),
                "wer": s[f"wer_scores{suffix}"], "cer": s[f"cer_scores{suffix}"],
                "sacrebleu": sacre.get("score") if isinstance(sacre, dict) else None,
                "metric_impl": "NLTK corpus_bleu on subword tokens / rouge (pip) / evaluate wer, cer, sacrebleu"}

    return {"ar": one(""), "tf": one("_with_tf")}


def decoded_stats(path: Path, repo: str) -> dict:
    """Test-set size and how many distinct strings the model produced (a collapsed decoder repeats a few)."""
    if not path.exists():
        return {}
    lines = path.read_text(errors="replace").splitlines()
    if repo == "wang":
        pred = [l[len("Predicted: "):] for l in lines if l.startswith("Predicted: ")]
        true = [l[len("True: "):] for l in lines if l.startswith("True: ")]
        return {"n_test": len(true), "n_distinct_predictions": len(set(pred)),
                "n_distinct_targets": len(set(true))}
    true = [l[len("target string: "):] for l in lines if l.startswith("target string: ")]
    ar = [l[len("predicted string: "):] for l in lines if l.startswith("predicted string: ")]
    tf = [l[len("predicted string with tf: "):] for l in lines if l.startswith("predicted string with tf: ")]
    base = {"n_test": len(true), "n_distinct_targets": len(set(true))}
    return {"ar": {**base, "n_distinct_predictions": len(set(ar))},
            "tf": {**base, "n_distinct_predictions": len(set(tf))}}


def drop_checkpoints(workdir: Path) -> None:
    """Checkpoints are 1.6 GB (BART) or 3 GB (T5) each, x2 (best, last); only the metrics are kept."""
    shutil.rmtree(workdir / "checkpoints", ignore_errors=True)


def mean_sd(xs: list[float]) -> tuple[float | None, float | None]:
    xs = [x for x in xs if x is not None]
    if not xs:
        return None, None
    m = sum(xs) / len(xs)
    if len(xs) < 2:
        return m, None
    return m, (sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5


METRICS = ("bleu1", "bleu2", "bleu3", "bleu4", "rouge1_f", "wer",
           "bleu1_nltk_bpe", "bleu2_nltk_bpe", "bleu3_nltk_bpe", "bleu4_nltk_bpe")  # *_nltk_bpe: Wang-eval cells


def summarise_cells(per_seed: dict[int, dict[str, dict]]) -> dict:
    """per_seed[seed][cell] = metrics -> summary[cell] = {metric: mean, metric_seed_sd, metric_seeds, n_test...}."""
    cells = sorted({c for v in per_seed.values() for c in v})
    seeds = sorted(per_seed)
    out = {}
    for c in cells:
        have = [s for s in seeds if c in per_seed[s]]
        d = {"seeds": have}
        for m in METRICS:
            vals = [per_seed[s][c].get(m) for s in have]
            mu, sd = mean_sd(vals)
            d[m], d[f"{m}_seed_sd"], d[f"{m}_seeds"] = mu, sd, vals
        for k in ("n_test", "n_distinct_predictions", "n_distinct_targets"):
            vals = [per_seed[s][c].get(k) for s in have if per_seed[s][c].get(k) is not None]
            if vals:
                d[k] = vals if len(set(vals)) > 1 or k == "n_distinct_predictions" else vals[0]
        out[c] = d
    return out


def paired_gaps(per_seed: dict[int, dict[str, dict]], pairs: list[tuple[str, str, str]]) -> dict:
    """gap[name] = per-seed difference a - b (same seed, same checkpoint), with mean and SD across seeds."""
    out = {}
    for name, a, b in pairs:
        have = [s for s in sorted(per_seed) if a in per_seed[s] and b in per_seed[s]]
        if not have:
            continue
        d = {"a": a, "b": b, "seeds": have}
        for m in METRICS:
            diffs = [per_seed[s][a][m] - per_seed[s][b][m] for s in have
                     if per_seed[s][a].get(m) is not None and per_seed[s][b].get(m) is not None]
            mu, sd = mean_sd(diffs)
            d[m], d[f"{m}_seed_sd"], d[f"{m}_seeds"] = mu, sd, diffs
        out[name] = d
    return out


def compare_rows(family: str, method: str, summary: dict, path: Path | None = None) -> list[dict]:
    """Rows of pipeline/published/targets.csv for this method: measured, gap in points, and the seed SD in points."""
    import csv
    rows = []
    with open(path or REPO / "pipeline" / "published" / "targets.csv") as f:
        for t in csv.DictReader(f):
            if t["family"] != family or t["method"] != method:
                continue
            cond, key = t["condition"], t["metric_key"]
            if cond not in summary or summary[cond].get(key) is None:
                continue
            m, pub = summary[cond][key], float(t["value"])
            sd = summary[cond].get(f"{key}_seed_sd")
            rows.append({"target_id": t["target_id"], "condition": cond, "metric": key, "split_unit": t["split_unit"],
                         "published": pub, "measured": round(m, 4), "gap_points": round(100 * (m - pub), 2),
                         "seed_sd_points": None if sd is None else round(100 * sd, 2), "source": t["source"]})
    return rows


def device_from_bench(device: str, gpu_arg) -> tuple[str, dict | None]:
    """Resolve --device under `synaptext run` (which gates, notes and registers the card); refuse a bare GPU run."""
    from synaptext import gpu as guard
    try:
        grant = guard.bench_grant()
        if grant is not None:
            return guard.bench_device(device, gpu_arg, grant), (
                {"bench_granted": grant, "bench_job": os.environ.get("SYNAPTEXT_JOB_ID"),
                 "gpu_mem_mib_cap": os.environ.get("SYNAPTEXT_GPU_MEM_MIB")} if grant else None)
    except guard.GpuRefused as e:
        raise SystemExit(f"refused: {e}")
    if device == "cuda":
        raise SystemExit("GPU runs go through `synaptext run <id> --gpu <card> -- --device cuda` (gate, note, release)")
    return "cpu", None


CPU_STAGE = "aggregate"


def cpu_stage(device: str, resume: str | None) -> str | None:
    """The runners' one CPU stage (no model training on CPU), declared by
    --device cpu --resume <run_id>: re-read a run's finished train and eval outputs, re-score them (bleu_matched.py,
    cross_task_overlap.py, CPU recomputes) and rewrite the record. A step that would still start upstream refuses in
    shim(). Returns "aggregate" on CPU, None on CUDA; SystemExit for a CPU run without --resume (smoke tests train,
    so they run on a gated GPU like any other run)."""
    if device == "cuda":
        return None
    if not resume:
        raise SystemExit("no model training on CPU: --device cpu is only for "
                         "--resume <run_id> of a finished run (re-scoring and the record). Training, decoding and "
                         "smoke tests run under `synaptext run <id> --gpu <card> -- --device cuda`")
    return CPU_STAGE


def record_path(method: str, run_id: str, raw: Path, smoke: bool) -> Path:
    """Where a runner writes its record: results/<family>/<method>/<run_id>.json, or the raw directory with --smoke."""
    return raw / f"{run_id}.json" if smoke else results_root() / FAMILY / method / f"{run_id}.json"


def _cap(v) -> int | None:
    return int(v) if v not in (None, "") else None


def invocation_of(rec: dict) -> dict:
    """The invocation that wrote an existing record, from its top-level fields (records without `invocations`)."""
    g = rec.get("gpu") or {}
    return {"bench_job": g.get("bench_job"), "gpu_granted": g.get("bench_granted"),
            "gpu_mem_mib_cap": _cap(g.get("gpu_mem_mib_cap")), "device": rec.get("device"),
            "wall_secs": rec.get("wall_secs"), "written_utc": rec.get("written_utc"),
            "bench_commit": rec.get("bench_commit")}


def job_commit(job: str | None) -> str | None:
    """The launch commit that `synaptext run` wrote to $SYNAPTEXT_RUNS/_jobs/<job>/job.json, or None without one.
    synaptext.records._job_commit reads the same field, but only for the current process's own job."""
    import json
    if not job:
        return None
    try:
        c = json.loads((runs_root() / "_jobs" / job / "job.json").read_text()).get("commit")
    except (OSError, ValueError, AttributeError, RuntimeError):
        return None
    return c.strip() if isinstance(c, str) and c.strip() else None


def invocations(record: Path, raw: Path, device: str, gpu: dict | None, wall_secs: int) -> list[dict]:
    """Every invocation that has written this run's record, oldest first, this one last (record field `invocations`).

    A --resume rewrites the record, and its top-level gpu / wall_secs / written_utc then describe the resume only.
    Earlier invocations come from the record being replaced: its own `invocations` if it has
    them; otherwise one entry each from <raw>/record_before_resume.json (a by-hand copy of an older record) and the
    record itself, the same invocation counted once. bench_job is null for a run started outside `synaptext run` (a
    CPU-only resume: bench refuses a GPU experiment without --gpu), and gpu_granted is null on CPU.
    bench_commit of an entry with a bench_job is that job's launch commit from its job.json (a record names the
    commit its tree had when it was written, and a tree re-synced mid-run names the wrong one); entries without
    a job, or whose job.json is gone, keep the commit their record named.
    """
    import json
    prev = json.loads(record.read_text()) if record.exists() else None
    if prev is not None and prev.get("invocations"):
        out = list(prev["invocations"])
    else:
        out = []
        for p in (raw / "record_before_resume.json", record):
            if p.exists():
                e = invocation_of(json.loads(p.read_text()))
                if e not in out:
                    out.append(e)
    g = gpu or {}
    out.append({"bench_job": os.environ.get("SYNAPTEXT_JOB_ID") or None, "gpu_granted": g.get("bench_granted"),
                "gpu_mem_mib_cap": _cap(g.get("gpu_mem_mib_cap")), "device": device, "wall_secs": wall_secs,
                "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "bench_commit": bench_commit()})
    for e in out:
        e["bench_commit"] = job_commit(e.get("bench_job")) or e.get("bench_commit")
    return out
