"""Run the pinned upstream EEG-To-Text scripts (Wang & Ji; NeuSpeech / Jo et al.) with two additions, nothing else.

Runs inside the reading_eeg_wang env (Python 3.8, torch 1.9), from a run directory, with HOME set to a stand-in
home that holds ~/datasets/ZuCo/<task>/pickle/<task>-dataset.pickle (see re_env.sh). The upstream file runs
unmodified via runpy as __main__, so its arguments, data loading, RNG order, model selection (lowest dev loss),
decoding settings and metric code are the upstream ones.

NeuSpeech's train_decoding.py and eval_decoding.py open the v1 pickles at the authors' machine paths
(/data/johj/ZuCo_data/...). Both commands map those four paths, and only those, to the pickles Wang's code reads,
~/datasets/ZuCo/<task>/pickle/<task>-dataset.pickle, when the upstream script opens them (map_pickle_paths). The
upstream files are not changed: NeuSpeech runs from its pristine clone, like Wang's code. The measured E2.4 and E2.5
runs read the same files through a patch that made the same change in the scripts;
tests/test_reading_eeg_neuspeech_paths.py runs the scripts' own loading code both ways.

  train   --src DIR --seed S -- <train_decoding.py args>
      Both upstream train scripts hard-code seed 312 (np.random.seed, torch.manual_seed,
      torch.cuda.manual_seed_all). Those three calls are wrapped so that the value 312, and only that value,
      becomes S. S = 312 is the upstream run.

  eval    --src DIR --variant {eeg,noise,zero,shuffled} [--pairs-out FILE] -- <eval_decoding.py args>
      eeg / noise: the upstream eval as is (noise comes from the upstream flag: Wang `-n True`, uniform
      torch.rand_like over the whole input; NeuSpeech `--test_input noise`, torch.randn per sample).
      zero / shuffled: the upstream eval with its test set changed after it is built:
        zero      every word-level EEG vector (and the unused sentence-level vector) set to 0; masks unchanged;
        shuffled  each test sample gets the EEG, masks and length of a different sentence, taken from the same
                  participant where possible (a derangement on sentence text, fixed seed 0); targets unchanged.
      The pairing is written to --pairs-out.

Both commands refuse to start without a usable CUDA device, and when upstream's -cuda argument asks for the CPU:
no model training on CPU, and eval is a decode run, so it gets no exception. The
check comes first, before torch, the weights or the upstream script are touched. Both upstream trees would otherwise
fall back to CPU by themselves (train_decoding.py / eval_decoding.py: `if torch.cuda.is_available(): ... else: dev =
'cpu'`, NeuSpeech's included), so a CUDA failure inside a granted job would go on silently on CPU.

Both commands cap this process's CUDA memory at SYNAPTEXT_GPU_MEM_MIB when it is set (the experiment's gpu_mem_mib;
bench sets it), so a job on a shared card cannot grow into other users' memory.

eval also records, when SYNAPTEXT_DECODE_IDS_OUT is set (eeg2text.evaluate_wang sets it for Wang's eval), the token ids
the upstream eval passes to tokenizer.batch_decode: one JSON line per sample, kind "target" (the loop's
target_ids_batch) or "prediction" (its predictions). bleu_matched.py scores them the way NeuSpeech's eval does. The
upstream code and its outputs are unchanged.

Both commands also make from_pretrained load pytorch_model.bin (use_safetensors=False): torch 1.9 cannot read
safetensors, and other bench envs share the HF cache (t5-large gained a model.safetensors at 2026-12-04 13:31Z,
after which transformers 4.34.1 picked it and failed). The .bin is what upstream has always loaded.

train --grad-ckpt t5 (T5 only) turns on gradient checkpointing in every
T5ForConditionalGeneration that from_pretrained builds, so NeuSpeech's t5-large at batch 32 fits a 24 GiB cap.
BART and Wang runs never get it. t5_ckpt_equivalence.py checks that the loss, every gradient and one SGD step
equal the run without it.

--dev-spec FILE (train and eval; the dev layer, docs/design/dev-layer.md 2.1 and 3.8) installs the dev runtime
(families/reading_eeg/dev/runtime.py) before the upstream script runs: class replacement from the run's source tree
and instantiation counts, the protocol's excluded units, evaluation of the val or test role, attestation of the unit
ids the loader built, generate() kwargs and the decoded predictions. Without the flag none of that happens and the
runtime is never imported, so a measurement run is exactly as described above.

Pure helpers (norm, derange, pickle_path, map_pickle_paths) import nothing beyond the standard library, so the
core env's tests can import this file.
"""
import argparse
import json
import os
import random
import runpy
import sys
import unicodedata

UPSTREAM_SEED = 312
EEG_FIELDS = ("input_embeddings", "input_attn_mask", "input_attn_mask_invert", "seq_len", "sent_level_EEG")
SHUFFLE_SEED = 0


def norm(s):
    """Sentence key for 'same sentence': NFKC, collapsed whitespace, casefolded."""
    return " ".join(unicodedata.normalize("NFKC", s).split()).casefold()


def _derange_group(idx, keys, rng, max_steps):
    """A permutation p of the positions idx with keys[idx[p[k]]] != keys[idx[k]] for all k, or None."""
    n = len(idx)
    if n < 2:
        return None
    p = list(range(n))
    rng.shuffle(p)
    for _ in range(max_steps):
        bad = [k for k in range(n) if keys[idx[p[k]]] == keys[idx[k]]]
        if not bad:
            return p
        k = bad[0]
        j = rng.randrange(n)
        if keys[idx[p[j]]] != keys[idx[k]] and keys[idx[p[k]]] != keys[idx[j]]:
            p[k], p[j] = p[j], p[k]
    return None


def derange(keys, groups, seed=SHUFFLE_SEED, max_steps=None):
    """donor[k] for every sample k: a sample with a different key, from the same group where possible.

    keys: sentence key per sample; groups: group label per sample (the participant). Groups where no valid
    derangement exists (one sample, or one sentence only) are pooled and deranged together.
    """
    n = len(keys)
    rng = random.Random(seed)
    max_steps = max_steps or 200 * max(n, 1)
    by_group = {}
    for k, g in enumerate(groups):
        by_group.setdefault(g, []).append(k)
    donor = [None] * n
    leftover = []
    for g in sorted(by_group, key=str):
        idx = by_group[g]
        p = _derange_group(idx, keys, rng, max_steps)
        if p is None:
            leftover.extend(idx)
            continue
        for k in range(len(idx)):
            donor[idx[k]] = idx[p[k]]
    if leftover:
        # pool the leftovers with everything so a valid partner always exists, then re-derange only them
        pool = list(range(n))
        for k in leftover:
            for _ in range(max_steps):
                j = rng.choice(pool)
                if keys[j] != keys[k]:
                    donor[k] = j
                    break
            else:
                raise ValueError("no sample with a different sentence exists")
    assert all(d is not None and keys[d] != keys[k] for k, d in enumerate(donor))
    return donor


# NeuSpeech's four pickle paths (train_decoding.py and eval_decoding.py at the pinned commit) -> the ZuCo task
# directory whose pickle Wang's code reads.
NEUSPEECH_PICKLES = {
    "/data/johj/ZuCo_data/task1-SR/task1_source.pkl": "task1-SR",
    "/data/johj/ZuCo_data/task2-NR/task2_source.pkl": "task2-NR",
    "/data/johj/ZuCo_data/task3-TSR/task3_source.pkl": "task3-TSR",
    "/data/johj/ZuCo_data/task2-NR-2.0/taskNRv2_source.pkl": "task2-NR-2.0",
}


def pickle_path(path):
    """Where a path upstream opens is read from: one of NEUSPEECH_PICKLES -> the task's pickle under ~ (as HOME is
    when it is opened); any other path, or a file descriptor, unchanged."""
    task = NEUSPEECH_PICKLES.get(path) if isinstance(path, str) else None
    if task is None:
        return path
    return os.path.join(os.path.expanduser("~"), "datasets/ZuCo/%s/pickle/%s-dataset.pickle" % (task, task))


def map_pickle_paths():
    """Make builtins.open read NeuSpeech's pickle paths from pickle_path(); every other open is untouched."""
    import builtins
    real = builtins.open

    def open_mapped(file, *a, **kw):
        mapped = pickle_path(file)
        if mapped is not file:
            print(f"[shim] {file} -> {mapped}", flush=True)
        return real(mapped, *a, **kw)

    builtins.open = open_mapped
    return real


def cuda_available():
    import torch
    return torch.cuda.is_available()


def requested_device(rest):
    """The value of upstream's -cuda / --cuda argument, or None when it is not given (upstream's default is cuda:0)."""
    for i, a in enumerate(rest[:-1]):
        if a in ("-cuda", "--cuda"):
            return rest[i + 1]
    return None


def require_cuda(cmd, rest):
    """The device upstream will use; SystemExit if that would be the CPU (no model training or decoding on CPU)."""
    dev = requested_device(rest)
    if dev is not None and not dev.startswith("cuda"):
        raise SystemExit(f"upstream_shim {cmd}: -cuda {dev} asks upstream for the CPU; refusing (no model training or "
                         "decoding on CPU)")
    if not cuda_available():
        raise SystemExit(f"upstream_shim {cmd}: no usable CUDA device; refusing to run upstream on CPU. "
                         "Run it under `synaptext run <id> --gpu <card> -- --device cuda`.")
    return dev or "cuda:0"


def cap_cuda_memory():
    raw = os.environ.get("SYNAPTEXT_GPU_MEM_MIB", "").strip()
    import torch
    if not raw or not torch.cuda.is_available():
        return None
    total_mib = torch.cuda.get_device_properties(0).total_memory / 2 ** 20
    frac = min(1.0, int(raw) / total_mib)
    torch.cuda.set_per_process_memory_fraction(frac, 0)
    print(f"[shim] CUDA memory capped at {int(raw)} MiB ({frac:.3f} of the card)", flush=True)
    return frac


def report_cuda_peak():
    """At exit, print the peak memory torch reserved, so gpu_mem_mib can be set from a measurement."""
    import atexit

    def peak():
        import torch
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            print(f"[shim] CUDA peak reserved {torch.cuda.max_memory_reserved(0) / 2 ** 20:.0f} MiB, "
                  f"peak allocated {torch.cuda.max_memory_allocated(0) / 2 ** 20:.0f} MiB", flush=True)

    atexit.register(peak)


def decode_kind(caller_locals, sequences):
    """Which tensor Wang's eval loop is decoding, by its upstream variable name (identity, not equality)."""
    if caller_locals.get("target_ids_batch") is sequences:
        return "target"
    if caller_locals.get("predictions") is sequences:
        return "prediction"
    return "other"


def capture_decode_ids(path):
    """Append the ids of every tokenizer.batch_decode call to path (JSON lines: kind, ids), then decode as usual."""
    from transformers import tokenization_utils_base as tub
    orig = tub.PreTrainedTokenizerBase.batch_decode
    out = open(path, "w")

    def batch_decode(self, sequences, *a, **kw):
        kind = decode_kind(sys._getframe(1).f_locals, sequences)
        rows = sequences.tolist() if hasattr(sequences, "tolist") else [list(map(int, x)) for x in sequences]
        for r in rows:
            out.write(json.dumps({"kind": kind, "ids": r}) + "\n")
        out.flush()
        return orig(self, sequences, *a, **kw)

    tub.PreTrainedTokenizerBase.batch_decode = batch_decode
    print(f"[shim] recording batch_decode ids in {path}", flush=True)


def load_bin_weights():
    """from_pretrained defaults to use_safetensors=False, so the pytorch_model.bin in the shared HF cache is loaded.

    torch 1.9 has no torch.frombuffer, so safetensors cannot load, and transformers 4.34.1 prefers a cached
    model.safetensors whenever one exists. Another env can add one at any time (t5-large, 2026-12-04 13:31Z)."""
    from transformers import modeling_utils
    base = modeling_utils.PreTrainedModel
    orig = base.from_pretrained.__func__

    def from_pretrained(cls, *a, **kw):
        kw.setdefault("use_safetensors", False)
        return orig(cls, *a, **kw)

    base.from_pretrained = classmethod(from_pretrained)


def enable_t5_grad_checkpointing():
    """--grad-ckpt t5: gradient checkpointing on every T5ForConditionalGeneration built by from_pretrained.

    transformers 4.34.1 then runs each T5 block through torch 1.9's reentrant torch.utils.checkpoint, which keeps the
    RNG state, so dropout is replayed exactly. BartForConditionalGeneration is a different class and is unaffected."""
    from transformers import T5ForConditionalGeneration as T5
    orig = T5.from_pretrained.__func__

    def from_pretrained(cls, *a, **kw):
        model = orig(cls, *a, **kw)
        model.gradient_checkpointing_enable()
        print(f"[shim] gradient checkpointing on for {cls.__name__} (--grad-ckpt t5)", flush=True)
        return model

    T5.from_pretrained = classmethod(from_pretrained)


def remap_seeds(seed):
    """Make the upstream seed calls use `seed` wherever they pass 312."""
    import numpy as np
    import torch
    real = {"np": np.random.seed, "torch": torch.manual_seed, "cuda": torch.cuda.manual_seed_all}

    def wrap(fn, name):
        def seeded(value=None, *a, **kw):
            if value == UPSTREAM_SEED:
                print(f"[shim] {name}({UPSTREAM_SEED}) -> {name}({seed})", flush=True)
                value = seed
            return fn(value, *a, **kw)
        return seeded

    np.random.seed = wrap(real["np"], "np.random.seed")
    torch.manual_seed = wrap(real["torch"], "torch.manual_seed")
    torch.cuda.manual_seed_all = wrap(real["cuda"], "torch.cuda.manual_seed_all")


def apply_variant(inputs, meta, variant, pairs_out=None):
    """Change a built test set in place. meta[k] = (task index, subject, slot index, sentence) of inputs[k]."""
    import torch
    info = {"variant": variant, "n_samples": len(inputs)}
    if variant == "zero":
        for x in inputs:
            x["input_embeddings"] = torch.zeros_like(x["input_embeddings"])
            if "sent_level_EEG" in x:
                x["sent_level_EEG"] = torch.zeros_like(x["sent_level_EEG"])
    elif variant == "shuffled":
        keys = [norm(m[3]) for m in meta]
        donor = derange(keys, [m[1] for m in meta])
        donors = [{f: inputs[d][f] for f in EEG_FIELDS if f in inputs[d]} for d in donor]
        for x, eeg in zip(inputs, donors):
            x.update(eeg)
        info.update(
            shuffle_seed=SHUFFLE_SEED,
            same_subject_fraction=sum(meta[d][1] == meta[k][1] for k, d in enumerate(donor)) / len(donor),
            same_task_fraction=sum(meta[d][0] == meta[k][0] for k, d in enumerate(donor)) / len(donor),
            n_same_sentence=sum(keys[d] == keys[k] for k, d in enumerate(donor)),
            pairs=[[list(meta[k][:3]), list(meta[d][:3])] for k, d in enumerate(donor)],
        )
    else:
        raise ValueError(variant)
    if pairs_out:
        with open(pairs_out, "w") as f:
            json.dump(info, f)
    print(f"[shim] test set changed: {variant}, {len(inputs)} samples", flush=True)


def install_variant(variant, pairs_out):
    """Replace data.ZuCo_dataset (upstream module) with a subclass that changes the test split after building it."""
    import data  # the upstream data.py: sys.path[0] is the upstream source directory
    base, orig_get = data.ZuCo_dataset, data.get_input_sample

    class VariantDataset(base):
        def __init__(self, input_dataset_dicts, phase, tokenizer, *a, **kw):
            dicts = input_dataset_dicts if isinstance(input_dataset_dicts, list) else [input_dataset_dicts]
            where = {}
            for t, d in enumerate(dicts):
                for s, sents in d.items():
                    for i, obj in enumerate(sents):
                        if obj is not None:
                            where[id(obj)] = (t, s, i, obj["content"])
            meta = []

            def tagged(sent_obj, *aa, **kk):
                r = orig_get(sent_obj, *aa, **kk)
                if r is not None:
                    meta.append(where[id(sent_obj)])
                return r

            data.get_input_sample = tagged
            try:
                super().__init__(input_dataset_dicts, phase, tokenizer, *a, **kw)
            finally:
                data.get_input_sample = orig_get
            assert len(meta) == len(self.inputs), (len(meta), len(self.inputs))
            if phase == "test":
                apply_variant(self.inputs, meta, variant, pairs_out)

    data.ZuCo_dataset = VariantDataset


RUNTIME_MODULE = "synaptext_dev_runtime"


def load_dev_runtime():
    """The dev runtime module, loaded by path under its own name (only ever called with --dev-spec)."""
    import importlib.util
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dev", "runtime.py")
    spec = importlib.util.spec_from_file_location(RUNTIME_MODULE, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[RUNTIME_MODULE] = mod
    spec.loader.exec_module(mod)
    return mod


def run_upstream(src, script, argv):
    path = os.path.join(src, script)
    sys.path.insert(0, src)
    sys.argv = [path] + argv
    runpy.run_path(path, run_name="__main__")


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--src", required=True)
    t.add_argument("--seed", type=int, required=True)
    t.add_argument("--grad-ckpt", choices=["t5"], default=None, help="gradient checkpointing, T5 only")
    e = sub.add_parser("eval")
    e.add_argument("--src", required=True)
    e.add_argument("--variant", choices=["eeg", "noise", "zero", "shuffled"], required=True)
    e.add_argument("--pairs-out", default=None)
    for p in (t, e):
        p.add_argument("--dev-spec", default=None, help="dev layer only: the runtime spec (synaptext.dev_spec/1)")
        p.add_argument("rest", nargs=argparse.REMAINDER)
    args = ap.parse_args(argv)
    rest = args.rest[1:] if args.rest[:1] == ["--"] else args.rest
    print(f"[shim] {args.cmd} on {require_cuda(args.cmd, rest)}", flush=True)
    cap_cuda_memory()
    report_cuda_peak()
    load_bin_weights()
    map_pickle_paths()
    rt = None
    if args.dev_spec:
        rt = load_dev_runtime().Runtime.from_file(
            args.dev_spec, args.cmd, args.src, variant=getattr(args, "variant", None), apply_variant=apply_variant,
            pairs_out=getattr(args, "pairs_out", None))
    if args.cmd == "train":
        if args.seed != UPSTREAM_SEED:
            remap_seeds(args.seed)
        if args.grad_ckpt == "t5":
            enable_t5_grad_checkpointing()
        if rt is not None:
            rt.install()
        run_upstream(args.src, "train_decoding.py", rest)
    else:
        sys.path.insert(0, args.src)
        if rt is not None:  # before the id capture, so both batch_decode wrappers find the eval loop's names
            rt.install()
        if os.environ.get("SYNAPTEXT_DECODE_IDS_OUT"):
            capture_decode_ids(os.environ["SYNAPTEXT_DECODE_IDS_OUT"])
        if rt is None and args.variant in ("zero", "shuffled"):
            install_variant(args.variant, args.pairs_out)  # with --dev-spec the runtime applies it to the eval role
        run_upstream(args.src, "eval_decoding.py", rest)
    if rt is not None:
        rt.finish()


if __name__ == "__main__":
    main()
