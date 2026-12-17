"""The dev-layer runtime inside the Wang env: what `upstream_shim.py --dev-spec FILE` installs before the authors' code
runs (docs/design/dev-layer.md 2.1 "What synaptext train runs", 3.8). Dev layer M1a.

The shim loads this file by path, and only when --dev-spec is given: a measurement run never imports it
(tests/test_reading_eeg_dev_wang.py). Standard library only, Python 3.8 (the Wang env); torch and transformers are
touched only through the objects the authors' code already built.

The spec (schema ``synaptext.dev_spec/1``, written by the dev driver families/reading_eeg/dev/wang.py) says:

  dataset, tasks  the unit ids: ``<dataset>/<task>/<slot>/<subject>``, task = tasks[i] for the i-th pickle the
                  authors' script loads (train_decoding.py and eval_decoding.py load task1, task2, task3 in that order)
  roles           protocol role -> the loader's phase (train -> train, val -> dev, test -> test)
  exclude         the protocol's [exclude] units: each is set to None in the loaded view before the loader builds a
                  phase, so the loader skips it as it skips a missing sample and every slot keeps its position (the
                  80/10/10 file-order cut does not move); each must be a sample of the view (else the run stops)
  replace         {"model_decoding.BrainTranslator": "model_decoding:ConformerTranslator"}: the class bound at the
                  target is replaced by the fork's class before the authors' script imports it, in train and eval
                  alike (`from model_decoding import BrainTranslator` then gets the replacement); both modules must
                  come from the run's source tree (--src), so a stray installed module cannot stand in for the fork
  count           the card's replaceable symbols: every instantiation of the class bound there is counted, so the
                  record can show that a replacement was built in train and in eval
  eval_role       eval only: the role evaluated. eval_decoding.py builds its "test" phase; with eval_role "val" the
                  runtime builds the loader's "dev" phase in its place. The control input (zero, shuffled) is applied
                  to the evaluated role (upstream_shim.apply_variant, the measured definitions); noise stays the
                  upstream -n flag
  out             directory for attest.json (and, for eval, predictions.jsonl)

attest.json holds, per phase the loader built, the unit ids in the loader's order (attestation level ``ids``), the
excluded ids, the instantiation counts, and for eval the generate() kwargs of the first call. predictions.jsonl holds
one line per evaluated sample in the loader's order: index, unit id, the prediction string the authors' eval decoded
(the string it scores) and its decoded target. The text never reaches a log.
"""
import json
import os
import sys

SCHEMA = "synaptext.dev_spec/1"
PHASES = ("train", "dev", "test")


class DevSpecError(SystemExit):
    """A spec, source tree or view the runtime cannot honour: the run stops before or as the authors' code starts."""


def load_spec(path):
    with open(path, encoding="utf-8") as f:
        spec = json.load(f)
    if not isinstance(spec, dict) or spec.get("schema") != SCHEMA:
        raise DevSpecError("--dev-spec {}: not a {} file".format(path, SCHEMA))
    for k in ("dataset", "tasks", "roles", "out"):
        if not spec.get(k):
            raise DevSpecError("--dev-spec {}: {!r} is missing".format(path, k))
    roles = spec["roles"]
    if sorted(roles) != ["test", "train", "val"] or sorted(roles.values()) != sorted(PHASES):
        raise DevSpecError("--dev-spec {}: roles must map train, val, test to the loader's phases {}, got {!r}"
                           .format(path, PHASES, roles))
    if spec.get("eval_role") not in (None, "val", "test"):
        raise DevSpecError("--dev-spec {}: eval_role must be val or test, got {!r}".format(path, spec.get("eval_role")))
    for target, repl in (spec.get("replace") or {}).items():
        if "." not in target or ":" not in repl:
            raise DevSpecError("--dev-spec {}: replace {!r} = {!r} is not <module>.<symbol> = <module>:<symbol>"
                               .format(path, target, repl))
    return spec


def unit_id(dataset, task, slot, subject):
    return "{}/{}/{:04d}/{}".format(dataset, task, slot, subject)


def parse_id(dataset, uid):
    parts = uid.split("/")
    if len(parts) != 4 or parts[0] != dataset or len(parts[2]) != 4 or not parts[2].isdigit():
        raise DevSpecError("{!r} is not a unit id ({}/<task>/<slot: four digits>/<subject>)".format(uid, dataset))
    return parts[1], int(parts[2]), parts[3]


def _from_src(module, src):
    f = getattr(module, "__file__", None)
    return f is not None and os.path.realpath(f).startswith(os.path.realpath(src) + os.sep)


def _import(name, src):
    import importlib
    try:
        m = importlib.import_module(name)
    except ImportError as e:
        raise DevSpecError("dev runtime: cannot import {} from the source tree {}: {}".format(name, src, e))
    if not _from_src(m, src):
        raise DevSpecError("dev runtime: module {} comes from {}, not from the source tree {}"
                           .format(name, getattr(m, "__file__", "?"), src))
    return m


class Runtime:
    """One shim process: `install()` before the authors' script runs, `finish()` after it returns."""

    def __init__(self, spec, cmd, src, variant=None, apply_variant=None, pairs_out=None):
        self.spec, self.cmd, self.src = spec, cmd, src
        self.variant, self.apply_variant, self.pairs_out = variant, apply_variant, pairs_out
        self.dataset = spec["dataset"]
        self.tasks = list(spec["tasks"])
        self.phase_role = {v: k for k, v in spec["roles"].items()}
        self.exclude = list(spec.get("exclude") or [])
        self.eval_role = spec.get("eval_role") if cmd == "eval" else None
        if cmd == "eval" and self.eval_role is None:
            raise DevSpecError("dev runtime: an eval needs eval_role (val or test) in the spec")
        self.phases = {}        # role -> ids, in the loader's order
        self.excluded = []
        self.instantiated = {}  # target symbol -> count
        self.bound = {}         # target symbol -> module:class actually bound there
        self.generate_kwargs = None
        self.predictions, self.targets = [], []
        self._done_dicts = set()

    @classmethod
    def from_file(cls, path, cmd, src, **kw):
        return cls(load_spec(path), cmd, src, **kw)

    # ------------------------------------------------------------------ classes
    def install_classes(self):
        replace = self.spec.get("replace") or {}
        targets = list(dict.fromkeys(list(self.spec.get("count") or []) + list(replace)))
        for target in targets:
            mod_name, sym = target.rsplit(".", 1)
            mod = _import(mod_name, self.src)
            if not hasattr(mod, sym):
                raise DevSpecError("dev runtime: {} has no {} (card hooks)".format(mod_name, sym))
            if target in replace:
                rmod_name, rsym = replace[target].split(":", 1)
                rmod = _import(rmod_name, self.src)
                if not hasattr(rmod, rsym):
                    raise DevSpecError("dev runtime: {} has no {} (config [code] replace)".format(rmod_name, rsym))
                setattr(mod, sym, getattr(rmod, rsym))
                print("[dev] {} -> {}".format(target, replace[target]), flush=True)
            klass = getattr(mod, sym)
            self.bound[target] = "{}:{}".format(klass.__module__, klass.__name__)
            self.instantiated[target] = 0
            self._count(target, klass)

    def _count(self, target, klass):
        rt, init = self, klass.__init__

        def __init__(obj, *a, **k):
            if type(obj) is klass:
                rt.instantiated[target] += 1
            init(obj, *a, **k)

        klass.__init__ = __init__
        gen = getattr(klass, "generate", None)
        if gen is not None:
            def generate(obj, *a, **k):
                if rt.generate_kwargs is None:
                    rt.generate_kwargs = {n: v for n, v in sorted(k.items())
                                          if isinstance(v, (bool, int, float, str)) or v is None}
                return gen(obj, *a, **k)

            klass.generate = generate

    # ------------------------------------------------------------------ the loader
    def _exclude_in(self, dicts):
        """Sets the excluded units of these loaded pickles to None, once per pickle object."""
        if len(dicts) != len(self.tasks):
            raise DevSpecError("dev runtime: the script loaded {} pickles, the spec names {} tasks {}"
                               .format(len(dicts), len(self.tasks), self.tasks))
        for uid in self.exclude:
            task, slot, subject = parse_id(self.dataset, uid)
            if task not in self.tasks:
                raise DevSpecError("dev runtime: excluded {}: task {} is not one of {}".format(uid, task, self.tasks))
            d = dicts[self.tasks.index(task)]
            if id(d) in self._done_dicts:
                continue
            if subject not in d or not slot < len(d[subject]) or d[subject][slot] is None:
                raise DevSpecError("dev runtime: excluded {} is not a sample of the view".format(uid))
            d[subject][slot] = None
            self.excluded.append(uid)
        self._done_dicts.update(id(d) for d in dicts)

    def install_loader(self):
        data = _import("data", self.src)
        rt, base, orig_get = self, data.ZuCo_dataset, data.get_input_sample

        class DevDataset(base):
            def __init__(self, input_dataset_dicts, phase, tokenizer, *a, **kw):
                dicts = input_dataset_dicts if isinstance(input_dataset_dicts, list) else [input_dataset_dicts]
                rt._exclude_in(dicts)
                if rt.eval_role is not None and phase == "test":
                    phase = rt.spec["roles"][rt.eval_role]
                    print("[dev] eval builds the loader's {} phase (role {})".format(phase, rt.eval_role), flush=True)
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
                if len(meta) != len(self.inputs):
                    raise DevSpecError("dev runtime: the loader holds {} samples but kept {}".format(
                        len(self.inputs), len(meta)))
                role = rt.phase_role.get(phase)
                if role is None:
                    raise DevSpecError("dev runtime: the loader built phase {!r}, not one of {}".format(phase, PHASES))
                if role in rt.phases:
                    raise DevSpecError("dev runtime: the loader built the {} phase twice".format(phase))
                rt.phases[role] = [unit_id(rt.dataset, rt.tasks[t], i, s) for t, s, i, _ in meta]
                if rt.eval_role == role and rt.variant in ("zero", "shuffled"):
                    rt.apply_variant(self.inputs, meta, rt.variant, rt.pairs_out)

        data.ZuCo_dataset = DevDataset

    # ------------------------------------------------------------------ predictions
    def install_capture(self):
        """Records the strings the authors' eval decodes for its predictions and targets (batch 1, so one per
        sample), by the eval loop's own variable names, as upstream_shim.decode_kind does for ids."""
        from transformers import tokenization_utils_base as tub
        rt, orig = self, tub.PreTrainedTokenizerBase.batch_decode

        def batch_decode(tok, sequences, *a, **kw):
            out = orig(tok, sequences, *a, **kw)
            kind = rt._kind(sequences)
            if kind == "prediction":
                rt.predictions.extend(out)
            elif kind == "target":
                rt.targets.extend(out)
            return out

        tub.PreTrainedTokenizerBase.batch_decode = batch_decode

    @staticmethod
    def _kind(sequences, depth=8):
        """'prediction' / 'target' when a caller up the stack (the eval loop) holds `sequences` under that name; the
        shim's own id capture may sit between this wrapper and the loop."""
        f = sys._getframe(2)
        for _ in range(depth):
            if f is None:
                break
            loc = f.f_locals
            if loc.get("predictions") is sequences:
                return "prediction"
            if loc.get("target_ids_batch") is sequences:
                return "target"
            f = f.f_back
        return "other"

    # ------------------------------------------------------------------ run
    def install(self):
        if self.src not in sys.path:
            sys.path.insert(0, self.src)
        self.install_classes()
        self.install_loader()
        if self.cmd == "eval":
            self.install_capture()

    @staticmethod
    def method_env():
        """The interpreter that ran the stage: python, torch, its CUDA and the card's name (docs/design/dev-layer.md 3.7)."""
        import platform
        env = {"python": platform.python_version()}
        try:
            import torch
            env.update(torch=torch.__version__, cuda=torch.version.cuda,
                       gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
        except Exception as e:  # a probe only: the record says what could not be read
            env["probe_error"] = "{}: {}".format(type(e).__name__, e)
        return env

    def finish(self):
        out = self.spec["out"]
        os.makedirs(out, exist_ok=True)
        doc = {"schema": "synaptext.dev_attest/1", "stage": self.cmd, "level": "ids", "dataset": self.dataset,
               "phases": self.phases, "excluded": self.excluded, "replace": self.spec.get("replace") or {},
               "bound": self.bound, "instantiated": self.instantiated, "env": self.method_env()}
        if self.cmd == "eval":
            ids = self.phases.get(self.eval_role)
            if ids is None:
                raise DevSpecError("dev runtime: the eval built no {} phase".format(self.eval_role))
            if not (len(self.predictions) == len(self.targets) == len(ids)):
                raise DevSpecError("dev runtime: {} predictions and {} targets were decoded for {} samples".format(
                    len(self.predictions), len(self.targets), len(ids)))
            doc.update(eval_role=self.eval_role, variant=self.variant, generate_kwargs=self.generate_kwargs,
                       n_predictions=len(ids))
            with open(os.path.join(out, "predictions.jsonl"), "w", encoding="utf-8") as f:
                for k, (uid, p, t) in enumerate(zip(ids, self.predictions, self.targets)):
                    f.write(json.dumps({"i": k, "id": uid, "prediction": p, "target_decoded": t},
                                       ensure_ascii=False) + "\n")
        with open(os.path.join(out, "attest.json"), "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=1, sort_keys=True)
        print("[dev] attestation: {} in {}".format(
            ", ".join("{} {}".format(r, len(v)) for r, v in sorted(self.phases.items())), out), flush=True)
        return doc
