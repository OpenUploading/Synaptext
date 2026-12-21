"""brainmagick entry points, run in envs/listening_meg_bm (Python 3.8) by run_brainmagick.py.

    python bm_launch.py train <hydra overrides...>     bm.train (dora + hydra), as `dora run` would
    python bm_launch.py eval <sig> [key=value ...]     scripts/run_eval_probs.py for one XP signature
    python bm_launch.py eval-control <sig> <control> <seed>
        the same evaluation of a saved XP with its test input replaced (input_controls.py): upstream's
        run_eval_probs.py and model unchanged; the solver's ScaleReject step, which scales the MEG and drops outlier
        segments, hands the model the controlled MEG of the segments it kept. The caller points _BM_TEST_PATH at a
        folder of its own whose xps/ links to the XP's dora folder, so the outputs land there, not next to the
        measured evaluation. <control> "real" leaves the input as it is (the re-evaluation). With
        SYNAPTEXT_BM_RECORDING_MAP set to the JSON `recording-order` wrote, each batch's recording index is mapped from this
        node's order to the training node's before ScaleReject, and back after it.
    python bm_launch.py recording-order <sig> <out.json>
        the training node's recording order of a saved XP, recovered from its checkpoint: brainmagick numbers
        the recordings by their position in the study's listing, and Brennan 2019 lists them in the node's directory
        order (bm/studies/brennan2019.py, an unsorted iterdir), so another node can number them differently, and the
        checkpoint's per-recording MEG/EEG scalers (bm/norm.py BatchScaler, keyed by that number) then scale each
        recording with another one's statistics. This fits the scalers again on this node (upstream's
        Solver._fit_scaler on the same cache) and matches each of them to the checkpoint's nearest one; it writes
        both orders, the distances and the checkpoint's sha256 to <out.json>, and exits 3 when the match is not one
        to one or not clear (RATIO), after writing the file.
    python bm_launch.py null <eval_dir> <n_perm> <seed>
        permutation null of segment top-1 / top-10 from the probabilities run_eval_probs.py saved: the true
        segments are shuffled across the test samples (brain estimate <-> segment pairing broken), n_perm times;
        prints JSON
    python bm_launch.py sweep <eval_dir> <sizes> <draws> <n_perm> <seed>
        E4.5 from the same saved probabilities (candidate_sweep.evaluate): the full set with an n_perm permutation
        null, the candidate-set sizes <sizes> (comma separated) with <draws> random subsets each, and every
        participant (metadata.csv subject_id) with its own n_perm permutations; also upstream's top-1 / top-10 on
        the full set (torch.topk, as acc.csv); prints JSON. CPU only.

Every train, eval, eval-control and recording-order logs the recording order brainmagick assigned (recording index =
position in bm.dataset._extract_recordings) on one line and in $_BM_TEST_PATH/recording_order.<cmd>.json, which
run_brainmagick.py and run_input_controls.py copy into the run's metadata.

The working directory must be the patched brainmagick checkout, with _BM_TEST_PATH set to the run's dora folder
(bm/train.py then uses it as dora.dir). Before train and eval the CUDA allocator is capped at SYNAPTEXT_GPU_MEM_MIB when
that is set and a card is visible: synaptext.gpu.cap_memory() cannot be imported here, because bench needs
Python >= 3.10. Keep this file Python 3.8 compatible.
Train and eval also refuse to start without a usable CUDA device (no model training on CPU;
cpu_rule.py), unless run_brainmagick declared its CPU prepare stage (download_only=true, which trains
nothing) in SYNAPTEXT_CPU_STAGE. null and sweep are CPU recomputes and need no card.
"""
import hashlib
import json
import os
import runpy
import sys

CPU_STAGE_ENV = "SYNAPTEXT_CPU_STAGE"  # = cpu_rule.CPU_STAGE_ENV, set by run_brainmagick for --stage prepare only


def require_cuda(environ=None, cuda_available=None):
    """"cuda", or "cpu (stage prepare)" when run_brainmagick declared that stage; otherwise SystemExit, so
    brainmagick never trains on CPU. cuda_available defaults to torch.cuda.is_available()."""
    environ = os.environ if environ is None else environ
    if environ.get(CPU_STAGE_ENV, "") == "prepare":
        return "cpu (stage prepare)"
    if cuda_available is None:
        import torch
        cuda_available = torch.cuda.is_available()
    if not cuda_available:
        raise SystemExit("bm_launch: no usable CUDA device; refusing to train on CPU. "
                         "Train under `synaptext run <id> --gpu <card>`; only --stage prepare runs on CPU.")
    return "cuda"


def cap_gpu_memory():
    mib = os.environ.get("SYNAPTEXT_GPU_MEM_MIB", "").strip()
    if not mib or os.environ.get("CUDA_VISIBLE_DEVICES", "").strip() in ("", "-1"):
        return None
    import torch
    if not torch.cuda.is_available():
        return None
    total = torch.cuda.get_device_properties(0).total_memory / 2 ** 20
    frac = min(1.0, int(mib) / total)
    torch.cuda.set_per_process_memory_fraction(frac, 0)
    return frac


def topk_hits(probs, vocab, k):
    """[n_samples, k] candidate labels ranked best first (upstream _get_accuracy_from_probs, kept per sample)."""
    idx = probs.topk(k, dim=1).indices
    return vocab[idx.reshape(-1)].reshape(idx.shape)


def accuracy(ranked, targets):
    return float((ranked == targets[:, None]).any(1).float().mean())


def load_eval(eval_dir):
    """probs [n_samples, n_candidates], vocab [n_candidates] (segment hashes), targets [n_samples] and the metadata
    table, as run_eval_probs.py saved them; refuses files that do not line up."""
    import pandas as pd
    import torch
    probs = torch.load(os.path.join(eval_dir, "probs_segment.pth"))
    vocab = torch.load(os.path.join(eval_dir, "vocab_segment.pth"))
    meta = pd.read_csv(os.path.join(eval_dir, "metadata.csv"))
    hashes = meta["segment_hashes"]
    if hashes.dtype.kind != "i":  # run_eval_probs writes the int64 hashes of torch.cat'ed tensors
        raise SystemExit("metadata.csv segment_hashes is %s, not integer" % hashes.dtype)
    targets = torch.as_tensor(hashes.values)
    if len(targets) != len(probs) or len(vocab) != probs.shape[1] or not torch.isin(targets, vocab).all():
        raise SystemExit("saved probabilities, vocabulary and metadata do not line up")
    return probs, vocab, targets, meta


def null(eval_dir, n_perm, seed):
    import torch
    probs, vocab, targets, _meta = load_eval(eval_dir)
    out = {"n_samples": int(len(targets)), "n_candidates": int(len(vocab)), "n_perm": n_perm, "seed": seed}
    gen = torch.Generator().manual_seed(seed)
    for k in (1, 10):
        ranked = topk_hits(probs, vocab, k)
        obs = accuracy(ranked, targets)
        nulls = [accuracy(ranked, targets[torch.randperm(len(targets), generator=gen)]) for _ in range(n_perm)]
        ge = sum(v >= obs - 1e-12 for v in nulls)
        out[f"top{k}"] = {"observed": obs, "null_mean": sum(nulls) / n_perm, "null_max": max(nulls),
                          "p": (1 + ge) / (1 + n_perm)}
    print(json.dumps(out))


def sweep(eval_dir, sizes, draws, n_perm, seed):
    import candidate_sweep  # next to this file (sys.path[0] is this file's folder)
    probs, vocab, targets, meta = load_eval(eval_dir)
    if "subject_id" not in meta or meta["subject_id"].dtype.kind != "i":
        raise SystemExit("metadata.csv has no integer subject_id column")
    out = candidate_sweep.evaluate(probs.numpy(), vocab.numpy(), targets.numpy(), sizes, draws, n_perm, seed,
                                   groups=meta["subject_id"].values)
    out["upstream_topk"] = {"top%d" % k: accuracy(topk_hits(probs, vocab, k), targets) for k in (1, 10)}
    out["eval_dir"] = eval_dir
    print(json.dumps(out))


ORDER_FILE = "recording_order.%s.json"
RATIO = 2.0   # recording-order: each recording's nearest checkpoint scaler must be at most half as far as the next one
LAST_ORDER = []


def recording_order(recordings):
    """[{index, study, subject_uid, recording_uid, subject_index}] in recording-index order."""
    out = []
    for r in recordings:
        out.append({"index": int(r.recording_index), "study": r.__class__.__name__,
                    "subject_uid": str(r.subject_uid), "recording_uid": str(getattr(r, "recording_uid", r.subject_uid)),
                    "subject_index": int(r.subject_index)})
    return sorted(out, key=lambda o: o["index"])


def install_order_log(cmd):
    """From now on bm.dataset._extract_recordings also prints the recording order it assigned and writes it to
    $_BM_TEST_PATH/recording_order.<cmd>.json (the last call wins; train and eval call it once)."""
    from bm import dataset
    orig = dataset._extract_recordings

    def _extract_recordings(*args, **kwargs):
        recordings = orig(*args, **kwargs)
        order = recording_order(recordings)
        LAST_ORDER[:] = order
        print("bm_launch: recording order (%d recordings, index = position): %s"
              % (len(order), json.dumps([o["recording_uid"] for o in order])), flush=True)
        out = os.environ.get("_BM_TEST_PATH", "")
        if out:
            with open(os.path.join(out, ORDER_FILE % cmd), "w") as f:
                json.dump({"cmd": cmd, "recordings": order}, f, indent=1)
        return recordings
    dataset._extract_recordings = _extract_recordings


def load_recording_map(path):
    """The node -> training recording-index table from a `recording-order` JSON, as a list (position = this node's
    index); refuses a file whose match was refused."""
    with open(path) as f:
        rec = json.load(f)
    if not rec.get("unique"):
        raise SystemExit("%s: the recording-order match was refused; no evaluation with it" % path)
    table = rec["node_to_training"]
    if sorted(table) != list(range(len(table))):
        raise SystemExit("%s: node_to_training is not a permutation" % path)
    return table


def install_eval_hooks(control, seed, recording_map=None):
    """From now on bm.play.get_solver_from_sig (run_eval_probs.Evaluator.load_solver) returns a solver whose
    scale_reject (1) with recording_map, scales each segment with the checkpoint's scaler of the same recording
    (training index), and (2) with a control other than "real", hands back the controlled MEG of the kept segments.
    Rejection is computed on the real MEG, so the controls score exactly the segments the real input scored."""
    import torch
    import input_controls  # next to this file (sys.path[0] is this file's folder)
    from bm import play
    fn = None if control == "real" else input_controls.make(control, seed)
    to_train = None if recording_map is None else torch.tensor(recording_map, dtype=torch.long)
    to_node = None if to_train is None else torch.argsort(to_train)
    orig = play.get_solver_from_sig

    def get_solver_from_sig(sig, override_cfg=None):
        solver = orig(sig, override_cfg=override_cfg)
        sr = solver.scale_reject
        if sr is None:
            raise SystemExit("eval-control: the solver of %s has no scale_reject step to hand the control to" % sig)
        if to_train is not None and len(to_train) != len(solver.scaler.meg_scalers):
            raise SystemExit("eval-control: the recording map has %d recordings, the checkpoint's scaler %d"
                             % (len(to_train), len(solver.scaler.meg_scalers)))

        def scale_reject(batch):
            if to_train is not None:
                ri = batch.recording_index
                batch = batch.replace(recording_index=to_train.to(ri.device)[ri])
            batch, keep = sr(batch)
            if to_node is not None:
                ri = batch.recording_index
                batch = batch.replace(recording_index=to_node.to(ri.device)[ri])
            if fn is not None:
                batch = batch.replace(meg=fn(batch.meg))
            return batch, keep
        solver.scale_reject = scale_reject
        print("bm_launch: input control %s (seed %d) after ScaleReject; recording map: %s"
              % (control, seed, "none" if to_train is None else "node -> training %s" % to_train.tolist()), flush=True)
        return solver
    play.get_solver_from_sig = get_solver_from_sig


def scaler_distances(ck, new):
    """[n_new, n_ck] distances between this node's per-recording RobustScalers (new) and the checkpoint's (ck):
    the mean over channels of |center difference| / checkpoint scale plus the mean |log scale ratio|."""
    import torch
    cc = torch.stack([ck[i].center_ for i in range(len(ck))]).double()
    cs = torch.stack([ck[i].scale_ for i in range(len(ck))]).double()
    nc = torch.stack([new[i].center_ for i in range(len(new))]).double()
    ns = torch.stack([new[i].scale_ for i in range(len(new))]).double()
    center = ((nc[:, None, :] - cc[None, :, :]).abs() / cs[None, :, :]).mean(-1)
    scale = (ns[:, None, :].log() - cs[None, :, :].log()).abs().mean(-1)
    return center + scale


def match_orders(dist, ratio=RATIO):
    """node index -> training index from distances dist[node][training] (lists): each row's nearest column; unique
    when that is one to one and every row's nearest is at most 1/ratio of its second nearest. Pure Python."""
    n_new, n_ck = len(dist), len(dist[0]) if dist else 0
    best, d1, d2 = [], [], []
    for row in dist:
        ranked = sorted(range(n_ck), key=lambda i: row[i])
        best.append(ranked[0])
        d1.append(float(row[ranked[0]]))
        d2.append(float(row[ranked[1]]) if n_ck > 1 else None)
    one_to_one = n_new == n_ck and sorted(best) == list(range(n_ck))
    clear = all(b is not None and a * ratio <= b for a, b in zip(d1, d2))
    ratios = [b / a for a, b in zip(d1, d2) if b is not None and a > 0]   # JSON has no infinity
    return {"node_to_training": best, "nearest": d1, "second": d2, "one_to_one": one_to_one, "clear": clear,
            "unique": bool(n_new > 0 and one_to_one and clear), "ratio": ratio,
            "min_second_over_nearest": min(ratios) if ratios else None}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def recover_order(sig, out):
    """bm_launch.py recording-order: see the module docstring."""
    import flashy
    import mne
    from bm import play
    from bm.train import main as bm_main
    mne.set_log_level(False)
    flashy.logging.setup_logging(with_file_log=False)
    os.chdir(str(bm_main.dora.dir.parent))   # as run_eval_probs.Evaluator.load_solver
    solver = play.get_solver_from_sig(sig, override_cfg={})
    node = list(LAST_ORDER)
    ck = solver.scaler.meg_scalers
    fresh = solver._fit_scaler().meg_scalers
    m = match_orders(scaler_distances(ck, fresh).tolist())
    by_index = {o["index"]: o["recording_uid"] for o in node}
    training = [None] * len(ck)
    for j, i in enumerate(m["node_to_training"]):
        if m["unique"]:
            training[i] = by_index[j]
    ckpt = str(solver.checkpoint_path)
    rec = {"sig": sig, "checkpoint": ckpt, "checkpoint_sha256": sha256(ckpt),
           "node_order": [by_index[j] for j in range(len(node))],
           "training_order": training if m["unique"] else None,
           "permuted": m["unique"] and m["node_to_training"] != list(range(len(node))), **m}
    with open(out, "w") as f:
        json.dump(rec, f, indent=1)
    print("bm_launch: recording-order %s: %s" % (sig, json.dumps(rec)), flush=True)
    if not m["unique"]:
        raise SystemExit(3)


def main(argv):
    cmd, rest = argv[0], argv[1:]
    if cmd == "null":
        null(rest[0], int(rest[1]), int(rest[2]))
        return
    if cmd == "sweep":
        sweep(rest[0], [int(n) for n in rest[1].split(",")], int(rest[2]), int(rest[3]), int(rest[4]))
        return
    if cmd not in ("train", "eval", "eval-control", "recording-order"):
        raise SystemExit("usage: bm_launch.py train|eval|eval-control|recording-order|null|sweep ...")
    if cmd == "eval-control" and len(rest) != 3:
        raise SystemExit("usage: bm_launch.py eval-control <sig> <control> <seed>")
    if cmd == "recording-order" and len(rest) != 2:
        raise SystemExit("usage: bm_launch.py recording-order <sig> <out.json>")
    device = require_cuda()
    frac = cap_gpu_memory()
    cap = "none" if frac is None else "%.4f of the card (SYNAPTEXT_GPU_MEM_MIB=%s)" % (
        frac, os.environ["SYNAPTEXT_GPU_MEM_MIB"])
    print("bm_launch: device %s; CUDA memory cap %s" % (device, cap), flush=True)
    sys.path.insert(0, os.getcwd())
    install_order_log(cmd)
    if cmd == "train":
        sys.argv = ["bm.train"] + rest
        runpy.run_module("bm.train", run_name="__main__", alter_sys=True)
    elif cmd == "recording-order":
        recover_order(rest[0], os.path.abspath(rest[1]))
    else:
        script = os.path.join(os.getcwd(), "scripts", "run_eval_probs.py")
        if cmd == "eval-control":
            mp = os.environ.get("SYNAPTEXT_BM_RECORDING_MAP", "")
            table = load_recording_map(mp) if mp else None
            if rest[1] != "real" or table is not None:
                install_eval_hooks(rest[1], int(rest[2]), table)
            rest = rest[:1]
        sys.argv = [script, "sigs=[%s]" % rest[0]] + rest[1:]
        runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main(sys.argv[1:])
