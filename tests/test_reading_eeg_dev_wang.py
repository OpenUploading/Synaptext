"""The dev layer's Wang path (M1a): the shim's --dev-spec runtime, the dev driver
families/reading_eeg/dev/wang.py, the label store, the scorer and synaptext.records.write_dev_record.

No GPU, no data, no Wang env: every `bash -c` the driver starts is stubbed as in tests/test_reading_eeg_wang_golden.py
(whose Recorder and stubs this file reuses), and the runtime is exercised on a small fake upstream tree.

The central check (docs/design/dev-layer.md section 4, "Golden snapshots"): the empty-delta dev run's upstream invocations
equal E2.5's Wang invocations in tests/golden/reading_eeg/E2.5.json apart from the added --dev-spec and, for a fork,
--src. The dev driver calls the measurement runners' own functions, so a change to them shows in both tests.
"""
import gzip
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import types
from pathlib import Path

import pytest

from synaptext import records, unit_stats
from synaptext.paths import REPO
from families.reading_eeg import eeg2text as E
from families.reading_eeg import upstream_shim as shim
from families.reading_eeg.dev import labels as L
from families.reading_eeg.dev import score as S
from families.reading_eeg.dev import wang as W

sys.path.insert(0, os.path.dirname(__file__))
import test_reading_eeg_wang_golden as G  # noqa: E402

RUN = "RUN1"
SEEDS = [312, 1312, 2312]
PRISTINE = "<ROOT>/upstream/MikeWangWZHL__EEG-To-Text"
E25_RAW = "<ROOT>/runs/reading_eeg/disjoint_split_e25/20260101T000000Z-e25"
TASKS = ["task1-SR", "task2-NR", "task3-TSR"]
SUBJECTS = ["ZAB", "ZDM", "ZKB"]
EXCLUDED = "zuco1/task3-TSR/0003/ZKB"
METRICS = ["bleu1.torchmetrics_word@1", "bleu1.nltk_corpus_subword@1", "bleu4.torchmetrics_word@1",
           "rouge1_f.rouge@1", "wer.jiwer@1"]
WORDS = "the quick brown fox jumps over a lazy dog near river bank at dawn while birds sing loudly".split()


def sha(b):
    return hashlib.sha256(b if isinstance(b, bytes) else b.encode("utf-8")).hexdigest()


# ----------------------------------------------------------------------------- a small protocol world
class World:
    """A synthetic manifest (3 tasks x 3 subjects x 20 slots, 80/10/10), its label store and fake predictions."""

    def __init__(self, root: Path):
        self.root = root
        self.units, self.text = [], {}
        for task in TASKS:
            for slot in range(20):
                role = "train" if slot < 16 else "val" if slot < 18 else "test"
                for subj in SUBJECTS:
                    uid = f"zuco1/{task}/{slot:04d}/{subj}"
                    k = (TASKS.index(task) * 20 + slot)
                    text = " ".join(WORDS[(k + j) % len(WORDS)] for j in range(6 + k % 4)) + f" {task[-2:]}{slot}"
                    self.text[uid] = text
                    if uid == EXCLUDED:
                        continue
                    self.units.append({"id": uid, "participant": subj, "role": role, "label_sha256": sha(text),
                                       "text_key_sha256": sha(text.lower())})
        self.manifest = root / "manifest.json"
        self.manifest.write_text(json.dumps({"schema": "synaptext.split_manifest/1", "protocol": "zuco1-srnrtsr-disjoint@1",
                                             "dataset": "zuco1", "units": self.units,
                                             "source": {"tasks": {t: {"pickle_sha256": "0"} for t in TASKS}}}))
        self.manifest_sha = sha(self.manifest.read_bytes())
        self.ignore_exclusion = False
        self.instantiate = True
        self.quality = {}

    def ids(self, role):
        out = [u["id"] for u in self.units if u["role"] == role]
        if role == "train" and self.ignore_exclusion:
            out.append(EXCLUDED)
        return out

    def predict(self, uid, cell, seed, arm):
        """The label with some words replaced: fewer on the variant's real cell, so the arms differ."""
        words = self.text[uid].split()
        q = self.quality.get((arm, cell), 3)
        return " ".join("x" if int(sha(f"{uid}{cell}{seed}{j}{arm}")[:8], 16) % q == 0 else w
                        for j, w in enumerate(words))


def fake_runtime_outputs(world, args, cwd):
    if "--dev-spec" not in args:
        return
    spec = json.loads(Path(G.opt(args, "--dev-spec")).read_text())
    out = Path(spec["out"])
    out.mkdir(parents=True, exist_ok=True)
    counted = list(dict.fromkeys(spec["count"] + list(spec["replace"])))
    doc = {"schema": "synaptext.dev_attest/1", "stage": args[0], "level": "ids", "dataset": spec["dataset"],
           "excluded": spec["exclude"], "replace": spec["replace"],
           "instantiated": {t: int(world.instantiate) for t in counted},
           "env": {"python": "3.8.20", "torch": "1.9.0+cu111", "cuda": "11.1", "gpu": "Fake A100"}}
    if args[0] == "train":
        doc["phases"] = {"train": world.ids("train"), "val": world.ids("val")}
    else:
        rest = args[args.index("--") + 1:]
        role, variant = spec["eval_role"], G.opt(args, "--variant")
        mode = "tf" if G.opt(rest, "-tf") == "True" else "ar"
        seed = int(re.search(r"/s(\d+)/", str(cwd)).group(1))
        arm = "variant" if "/variant/" in str(cwd) else "anchor"
        ids = world.ids(role)
        doc.update(phases={role: ids}, eval_role=role, variant=variant, n_predictions=len(ids),
                   generate_kwargs={"max_length": 100, "num_beams": 5, "do_sample": False, "repetition_penalty": 5.0}
                   if mode == "ar" else None)
        with open(out / "predictions.jsonl", "w") as f:
            for k, uid in enumerate(ids):
                f.write(json.dumps({"i": k, "id": uid, "prediction": world.predict(uid, f"{mode}_{variant}", seed, arm),
                                    "target_decoded": world.text[uid]}) + "\n")
    (out / "attest.json").write_text(json.dumps(doc))


def fake_rouge(h, r):
    a, b = set(h.split()), set(r.split())
    return 2 * len(a & b) / (len(a) + len(b)) if a and b else 0.0


@pytest.fixture
def world(monkeypatch, tmp_path):
    root = tmp_path / "w"
    for k in list(os.environ):
        if k.startswith(("SYNAPTEXT_", "BENCH_", "RE_")) or k == "CUDA_VISIBLE_DEVICES":
            monkeypatch.delenv(k)
    base = {"SYNAPTEXT_ROOT": root, "SYNAPTEXT_DATA": root / "datasets", "SYNAPTEXT_RUNS": root / "runs",
            "SYNAPTEXT_PROFILE": "site", "HOME": root / "home", "SYNAPTEXT_JOB_ID": "golden", "SYNAPTEXT_GPU_GRANTED": "0",
            "SYNAPTEXT_GPU_MEM_MIB": "15360", "CUDA_VISIBLE_DEVICES": "0", "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
    for k, v in base.items():
        monkeypatch.setenv(k, str(v))
    for d in TASKS:
        p = root / "datasets" / "zuco" / "derived" / "wang_disjoint" / d / "pickle" / f"{d}-dataset.pickle"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"")
    w = World(tmp_path)
    w.base, w.rootdir = base, root

    def fake_shim(args, cwd, env, out):
        G.fake_shim(args, cwd, env, out)
        fake_runtime_outputs(w, args, cwd)

    def fake_labels(args, cwd, env, out):
        dest = Path(G.opt(args, "--out"))
        dest.mkdir(parents=True, exist_ok=True)
        rows = [json.dumps({"id": u["id"], "participant": u["participant"], "role": u["role"],
                            "text": w.text[u["id"]]}, sort_keys=True) + "\n" for u in sorted(w.units, key=lambda u: u["id"])]
        data = L.gzip_bytes(rows)
        (dest / L.STORE).write_bytes(data)
        (dest / L.META).write_text(json.dumps({"schema": L.SCHEMA, "manifest_sha256": sha(Path(G.opt(args, "--manifest")).read_bytes()),
                                               "sha256": sha(data), "n": len(rows)}))

    def fake_score(args, cwd, env, out):
        job = json.loads(Path(G.opt(args, "--job")).read_text())
        res = S.score(job, scorers=S.Scorers(job["metrics"], rouge=fake_rouge, tokenize=str.split))
        Path(job["out"] + ".meta.json").write_text(json.dumps(res))

    monkeypatch.setitem(G.FAKES, "upstream_shim.py", fake_shim)
    monkeypatch.setitem(G.FAKES, "labels.py", fake_labels)
    monkeypatch.setitem(G.FAKES, "score.py", fake_score)
    w.recorder = G.Recorder(base)
    monkeypatch.setattr(subprocess, "run", w.recorder)
    return w


def resolved(world, arm, replace=None, src=None, path=None):
    root = world.rootdir
    proto = {"id": "zuco1-srnrtsr-disjoint@1", "file": "pipeline/protocols/zuco1-srnrtsr-disjoint@1.toml", "sha256": "p" * 64,
             "datasets": ["zuco1"], "view": "zuco/derived/wang_disjoint", "exclude": [EXCLUDED],
             "roles": {"train": "train", "val": "dev", "test": "test"}, "manifest": str(world.manifest),
             "manifest_sha256": world.manifest_sha, "held_out_unit": "sentence", "decoding": "autoregressive",
             "attestation": "ids", "metrics": {"headline": METRICS[0], "primary": METRICS[:1], "report": METRICS[1:]},
             "controls": {"required": ["zero", "shuffled"]}}
    method = {"id": "wang_bart", "family": "reading_eeg", "upstream": "MikeWangWZHL/EEG-To-Text@a07cf91",
              "upstream_tree": "44a922ee5919f589cb3684fef8e81765872bc134",
              "env": {"name": "reading_eeg_wang", "lock_sha256": "l" * 64},
              "controls": {"noise": "wang_rand_like@1", "zero": "zero@1", "shuffled": "derange_within_participant@1"},
              "generate": {"num_beams": 5, "repetition_penalty": 5.0, "max_length": 100},
              "hooks_replace": ["model_decoding.BrainTranslator"]}
    r = {"schema": W.RESOLVED_SCHEMA, "kind": "anchor" if arm == "anchor" else "variant", "project": "proj",
         "config": arm, "method": method, "protocol": proto,
         "knobs": {"model_name": "BrainTranslator", "epochs_step1": 20, "epochs": 30, "lr1": 5e-05, "lr2": 5e-07,
                   "batch": 32},
         "replace": replace or {}, "seeds": SEEDS, "smoke": False, "checkpoints": "best",
         "code": {"src": src or str(root / "upstream" / "MikeWangWZHL__EEG-To-Text"), "protected_paths_touched": [],
                  "declared": []}}
    p = path or world.root / f"resolved-{arm}.json"
    p.write_text(json.dumps(r))
    return p


def raw_dir(world, arm):
    return world.rootdir / "runs" / "_dev" / "proj" / arm / RUN


def run_arm(world, arm, **kw):
    R, raw = resolved(world, arm, **kw), raw_dir(world, arm)
    calls = {}
    # the environment before the driver runs, taken here in the test's call phase as the E2.5 golden takes it: pytest
    # changes PYTEST_CURRENT_TEST between setup and call, so a start taken in the fixture would add it to every env
    world.recorder.start = dict(os.environ)
    n = len(world.recorder.calls)
    W.main(["prepare", "--resolved", str(R), "--raw", str(raw)])
    for stage in ("train", "test"):
        for s in SEEDS:
            W.main([stage, "--resolved", str(R), "--raw", str(raw), "--seed", str(s)])
            calls[(stage, s)] = world.recorder.calls[n:]
            n = len(world.recorder.calls)
        W.main(["record", "--resolved", str(R), "--raw", str(raw), "--records", str(raw), "--run-id", RUN,
                "--split", "val" if stage == "train" else "test"])
    return R, raw, calls


# ----------------------------------------------------------------------------- golden equivalence
def norm(call, world, arm, seed, src_dev=None):
    """A dev call in the golden's terms: machine paths normalised, the dev run's dirs mapped to E2.5's, --src mapped
    to the pristine clone, --dev-spec dropped. Returns (script tokens, cwd, log, env)."""
    text = json.dumps(call).replace(str(world.rootdir), "<ROOT>").replace(str(REPO), "<REPO>")
    dev = str(raw_dir(world, arm)).replace(str(world.rootdir), "<ROOT>")
    seed_dir = f"{E25_RAW}/wang_BrainTranslator_s{seed}"
    rules = [(f"{dev}/s{seed}/test", seed_dir), (f"{dev}/s{seed}/val", seed_dir), (f"{dev}/s{seed}", seed_dir),
             (f"{dev}/home", f"{E25_RAW}/home")]
    if src_dev:
        rules.append((src_dev.replace(str(world.rootdir), "<ROOT>"), PRISTINE))
    for a, b in rules:
        text = re.sub(re.escape(a) + r"(?=[/'\"\s]|$)", b, text)
    c = json.loads(text)
    toks = shlex.split(c["script"])
    if "--dev-spec" in toks:
        i = toks.index("--dev-spec")
        del toks[i:i + 2]
    return toks, c["cwd"], c["log"], c["env"]


def golden_wang_calls(seed):
    g = json.loads((G.GOLDEN / "E2.5.json").read_text())
    out = []
    for c in g["calls"]:
        m = re.search(r"wang_BrainTranslator_s(\d+)", c["script"])
        if m and int(m.group(1)) == seed:
            out.append((shlex.split(c["script"]), c["cwd"], c["log"], c["env"]))
    return out


def upstream_calls(calls):
    return [c for c in calls if re.search(r"/(upstream_shim|bleu_matched)\.py'", c["script"])]


@pytest.mark.parametrize("arm", ["anchor", "variant"])
def test_the_empty_delta_dev_run_makes_e25s_wang_invocations(world, arm):
    """Every upstream call of a dev run equals E2.5's for the same seed: train, then the 8 eval cells with their
    scorer, in E2.5's order. The val evaluation makes the same calls as the test evaluation (only the spec differs).
    The variant runs a fork (another --src) with a class replaced; its invocations still equal E2.5's once --src is
    mapped back, so a variant differs from the measured recipe only through the code it brings."""
    if not (G.GOLDEN / "E2.5.json").exists():
        pytest.skip("no E2.5 golden")
    fork = str(world.rootdir / "proj" / "fork")
    kw = {"replace": {"model_decoding.BrainTranslator": "model_decoding:ConformerTranslator"}, "src": fork} \
        if arm == "variant" else {}
    _, _, calls = run_arm(world, arm, **kw)
    for s in SEEDS:
        want = golden_wang_calls(s)
        assert len(want) == 17, "E2.5's golden: 1 training + 8 evals + 8 scorers per seed"
        train = [norm(c, world, arm, s, kw.get("src")) for c in upstream_calls(calls[("train", s)])]
        test = [norm(c, world, arm, s, kw.get("src")) for c in upstream_calls(calls[("test", s)])]
        assert train == want, f"seed {s}: train + val calls differ from E2.5's"
        assert test == want[1:], f"seed {s}: test calls differ from E2.5's evaluations"
        specs = [c for c in upstream_calls(calls[("train", s)]) + upstream_calls(calls[("test", s)])
                 if "upstream_shim.py" in c["script"]]
        assert all("'--dev-spec'" in c["script"] for c in specs), "every shim call of a dev run carries its spec"


def test_the_spec_says_which_role_is_evaluated(world):
    _, raw, _ = run_arm(world, "anchor")
    for split in ("val", "test"):
        spec = json.loads((raw / "s312" / split / "eval_zero" / "dev_spec_ar.json").read_text())
        assert spec["eval_role"] == split
        assert spec["exclude"] == [EXCLUDED] and spec["tasks"] == TASKS
        assert spec["roles"] == {"train": "train", "val": "dev", "test": "test"}
    train = json.loads((raw / "s312" / "dev_spec_train.json").read_text())
    assert "eval_role" not in train and train["count"] == ["model_decoding.BrainTranslator"]


# ----------------------------------------------------------------------------- records and compare
def compare_request(world, variant, against, split):
    return {"variant": str(variant / split), "against": str(against / split), "paired": True,
            "protocol": {"id": "zuco1-srnrtsr-disjoint@1", "sha256": "p" * 64,
                         "metrics": {"primary": METRICS[:1], "report": METRICS[1:]}, "headline": METRICS[0],
                         "decoding": "autoregressive", "attestation": "ids",
                         "controls": {"required": ["zero", "shuffled"]},
                         "compare": {"unit": "sample", "test": "swap", "n": 200, "alpha": 0.05, "correction": "holm",
                                     "seeds_min": 3, "brain_specific": ["zero", "shuffled"], "per_participant": "bh"}},
            "test_use": {"config": 1, "project": 1, "against_this_anchor": 1}, "exploratory": False, "rng_seed": 0}


def test_dev_records_of_both_arms_are_what_compare_reads(world):
    """The records the driver writes pass every check synaptext/compare.py makes (shapes, sidecar sha256 and rows,
    summary recomputed from the statistics, reference-side statistics equal across the arms) and give an outcome."""
    from synaptext import compare as C
    world.quality = {("variant", "ar_eeg"): 9, ("variant", "tf_eeg"): 9}
    _, anchor, _ = run_arm(world, "anchor")
    _, variant, _ = run_arm(world, "variant", replace={"model_decoding.BrainTranslator": "model_decoding:X"},
                            src=str(world.rootdir / "fork"))
    for split in ("val", "test"):
        rec = json.loads((variant / split / "record.json").read_text())
        assert rec["kind"] == "dev" and rec["comparison"] == [] and rec["split"] == split
        assert "host" not in rec, "dev records name no machine"
        assert rec["guards"] == {"ok": True, "failed": [], "checks": rec["guards"]["checks"]}
        assert rec["attestation"] == {"level": "ids", "eval_ids_match": True, "train_ids_subset": True,
                                      "text_overlap": 0}
        assert rec["lineage"]["kind"] == "variant" and rec["method_env"]["gpu"] == "Fake A100"
        assert rec["units"]["n"] == 3 * 8 * len(world.ids(split))
        assert all("path" not in a for a in rec["artefacts"])
        doc = C.compare(compare_request(world, variant, anchor, split))
        assert doc["ok"] is True and doc["exit_code"] == 0, doc.get("reasons")
        assert doc["verdict"] in ("better", "better_not_brain_specific", "worse", "no_detectable_difference")
        assert doc["metrics"][METRICS[0]]["diff"] > 0, "the variant's predictions keep more words"


def test_a_loader_that_ignores_the_exclusion_fails_the_record_guards(world):
    world.ignore_exclusion = True
    _, raw, _ = run_arm(world, "anchor")
    rec = json.loads((raw / "val" / "record.json").read_text())
    assert rec["guards"]["ok"] is False and "train_ids_not_subset" in rec["guards"]["failed"]
    assert rec["attestation"]["train_ids_subset"] is False


def test_a_replacement_that_is_never_built_fails_the_record_guards(world):
    world.instantiate = False
    _, raw, _ = run_arm(world, "variant", replace={"model_decoding.BrainTranslator": "model_decoding:X"})
    rec = json.loads((raw / "test" / "record.json").read_text())
    assert "instantiated" in rec["guards"]["failed"]
    assert rec["guards"]["checks"]["instantiated"]["failures"][0]["symbol"] == "model_decoding.BrainTranslator"


def test_an_undeclared_protected_path_edit_fails_the_record_guards(world):
    R = resolved(world, "anchor")
    r = json.loads(R.read_text())
    r["code"]["protected_paths_touched"] = ["eval_decoding.py", "data.py"]
    r["code"]["declared"] = ["data.py"]
    R.write_text(json.dumps(r))
    raw = raw_dir(world, "anchor")
    W.main(["prepare", "--resolved", str(R), "--raw", str(raw)])
    for s in SEEDS:
        W.main(["train", "--resolved", str(R), "--raw", str(raw), "--seed", str(s)])
    W.main(["record", "--resolved", str(R), "--raw", str(raw), "--records", str(raw), "--run-id", RUN, "--split", "val"])
    g = json.loads((raw / "val" / "record.json").read_text())["guards"]
    assert g["failed"] == ["protected_path_edit"] and g["checks"]["protected_path_edit"]["undeclared"] == ["eval_decoding.py"]


def test_test_needs_a_finished_training(world):
    R = resolved(world, "anchor")
    with pytest.raises(SystemExit, match="no finished training"):
        W.main(["test", "--resolved", str(R), "--raw", str(raw_dir(world, "anchor")), "--seed", "312"])


def test_the_driver_refuses_another_card_protocol_or_knob_set(tmp_path):
    good = {"schema": W.RESOLVED_SCHEMA, "method": {"id": "wang_bart"}, "protocol": {"id": "zuco1-srnrtsr-disjoint@1"},
            "knobs": dict.fromkeys(W.KNOBS, 1)}
    for change, msg in (({"method": {"id": "glim"}}, "not wang_bart"), ({"protocol": {"id": "x@1"}}, "not one this"),
                        ({"knobs": {"lr1": 1}}, "knobs must be exactly"), ({"schema": "x"}, "dev_resolved/1 file"),
                        ({"checkpoints": "none"}, "keeps best or all")):
        p = tmp_path / "r.json"
        p.write_text(json.dumps({**good, **change}))
        with pytest.raises(SystemExit, match=msg):
            W.load_resolved(p)


# ----------------------------------------------------------------------------- the runtime on a fake upstream tree
FAKE_DATA = '''
SEEN = []
def get_input_sample(sent_obj, tokenizer, *a, **k):
    if sent_obj is None:
        return None
    return {"input_embeddings": [1.0], "content": sent_obj["content"]}

class ZuCo_dataset:
    def __init__(self, input_dataset_dicts, phase, tokenizer, subject="ALL", **kw):
        self.inputs = []
        dicts = input_dataset_dicts if isinstance(input_dataset_dicts, list) else [input_dataset_dicts]
        for d in dicts:
            n = len(d[sorted(d)[0]])
            tr, dv = int(0.8 * n), int(0.8 * n) + int(0.1 * n)
            rng = {"train": range(tr), "dev": range(tr, dv), "test": range(dv, n)}[phase]
            for key in sorted(d):
                for i in rng:
                    s = get_input_sample(d[key][i], tokenizer)
                    if s is not None:
                        self.inputs.append(s)
'''
FAKE_MODEL = '''
class BrainTranslator:
    def __init__(self, *a, **k):
        self.made = True
    def generate(self, *a, **k):
        return [[0]]

class ConformerTranslator(BrainTranslator):
    pass
'''


FAKE_TREE = ("data", "model_decoding", shim.RUNTIME_MODULE)


@pytest.fixture
def fake_upstream(tmp_path, monkeypatch):
    src = tmp_path / "fork"
    src.mkdir()
    (src / "data.py").write_text(FAKE_DATA)
    (src / "model_decoding.py").write_text(FAKE_MODEL)
    for m in FAKE_TREE + ("transformers", "transformers.tokenization_utils_base"):
        monkeypatch.delitem(sys.modules, m, raising=False)
    monkeypatch.setattr(sys, "path", [str(src)] + sys.path)
    tub = types.ModuleType("transformers.tokenization_utils_base")

    class PreTrainedTokenizerBase:
        def batch_decode(self, sequences, *a, **kw):
            return ["dec " + " ".join(map(str, s)) for s in sequences]

    tub.PreTrainedTokenizerBase = PreTrainedTokenizerBase
    tr = types.ModuleType("transformers")
    tr.tokenization_utils_base = tub
    monkeypatch.setitem(sys.modules, "transformers", tr)
    monkeypatch.setitem(sys.modules, "transformers.tokenization_utils_base", tub)
    yield src
    for m in FAKE_TREE:  # the fake tree's modules and the runtime never outlive the test
        sys.modules.pop(m, None)


def view_dicts():
    """Three tasks, two subjects, 10 slots each: the 80/10/10 cut is 8 / 1 / 1."""
    return [{s: [{"content": f"{t} {s} {i}"} for i in range(10)] for s in ("ZAB", "ZKB")} for t in TASKS]


def spec_file(tmp_path, **kw):
    spec = {"schema": "synaptext.dev_spec/1", "dataset": "zuco1", "tasks": TASKS,
            "roles": {"train": "train", "val": "dev", "test": "test"}, "exclude": ["zuco1/task3-TSR/0002/ZKB"],
            "replace": {}, "count": ["model_decoding.BrainTranslator"], "out": str(tmp_path / "out"), **kw}
    p = tmp_path / "spec.json"
    p.write_text(json.dumps(spec))
    return p


def eval_loop(tokenizer_cls, n):
    """The shape of Wang's eval_model: batch_decode on target_ids_batch, then on predictions, once per sample."""
    tok = tokenizer_cls()
    for k in range(n):
        target_ids_batch = [[k, 1]]
        tokenizer_cls.batch_decode(tok, target_ids_batch, skip_special_tokens=True)
        predictions = [[k, 2]]
        tokenizer_cls.batch_decode(tok, predictions, skip_special_tokens=True)


def test_runtime_train_replaces_counts_excludes_and_attests(fake_upstream, tmp_path):
    rt_mod = shim.load_dev_runtime()
    spec = spec_file(tmp_path, replace={"model_decoding.BrainTranslator": "model_decoding:ConformerTranslator"})
    rt = rt_mod.Runtime.from_file(str(spec), "train", str(fake_upstream))
    rt.install()
    import data
    import model_decoding
    from model_decoding import BrainTranslator
    assert BrainTranslator is model_decoding.ConformerTranslator
    dicts = view_dicts()
    train = data.ZuCo_dataset(dicts, "train", None)
    dev = data.ZuCo_dataset(dicts, "dev", None)
    BrainTranslator()
    doc = rt.finish()
    assert len(train.inputs) == 3 * 2 * 8 - 1, "the excluded train unit is skipped"
    assert len(dev.inputs) == 3 * 2
    assert "zuco1/task3-TSR/0002/ZKB" not in doc["phases"]["train"]
    assert doc["phases"]["train"][0] == "zuco1/task1-SR/0000/ZAB"
    assert doc["phases"]["val"] == [f"zuco1/{t}/0008/{s}" for t in TASKS for s in ("ZAB", "ZKB")]
    assert doc["excluded"] == ["zuco1/task3-TSR/0002/ZKB"]
    assert doc["instantiated"] == {"model_decoding.BrainTranslator": 1}
    assert doc["bound"] == {"model_decoding.BrainTranslator": "model_decoding:ConformerTranslator"}
    assert json.loads((tmp_path / "out" / "attest.json").read_text())["phases"] == doc["phases"]


def test_runtime_eval_on_val_builds_the_dev_phase_and_keeps_both_decode_captures(fake_upstream, tmp_path):
    """eval_decoding.py builds its test phase; with eval_role val the runtime builds the loader's dev phase. The
    predictions are recorded with their unit ids, and the shim's own id capture (installed after it) still sees the
    eval loop's variable names."""
    rt_mod = shim.load_dev_runtime()
    rt = rt_mod.Runtime.from_file(str(spec_file(tmp_path, eval_role="val")), "eval", str(fake_upstream), variant="eeg")
    rt.install()
    ids_out = tmp_path / "ids.jsonl"
    shim.capture_decode_ids(str(ids_out))
    import data
    from model_decoding import BrainTranslator
    ds = data.ZuCo_dataset(view_dicts(), "test", None)
    m = BrainTranslator()
    m.generate([0], max_length=100, num_beams=5, repetition_penalty=5.0, do_sample=False)
    from transformers.tokenization_utils_base import PreTrainedTokenizerBase
    eval_loop(PreTrainedTokenizerBase, len(ds.inputs))
    doc = rt.finish()
    assert doc["phases"] == {"val": [f"zuco1/{t}/0008/{s}" for t in TASKS for s in ("ZAB", "ZKB")]}
    assert doc["generate_kwargs"] == {"do_sample": False, "max_length": 100, "num_beams": 5, "repetition_penalty": 5.0}
    preds = [json.loads(x) for x in (tmp_path / "out" / "predictions.jsonl").read_text().splitlines()]
    assert [p["id"] for p in preds] == doc["phases"]["val"]
    assert preds[0]["prediction"] == "dec 0 2" and preds[0]["target_decoded"] == "dec 0 1"
    kinds = [json.loads(x)["kind"] for x in ids_out.read_text().splitlines()]
    assert kinds == ["target", "prediction"] * len(ds.inputs)


def test_runtime_eval_applies_the_control_to_the_evaluated_role(fake_upstream, tmp_path):
    seen = []
    rt_mod = shim.load_dev_runtime()
    rt = rt_mod.Runtime.from_file(str(spec_file(tmp_path, eval_role="test")), "eval", str(fake_upstream),
                                  variant="shuffled", apply_variant=lambda inputs, meta, v, po: seen.append((len(inputs), v)))
    rt.install()
    import data
    data.ZuCo_dataset(view_dicts(), "test", None)
    assert seen == [(6, "shuffled")]


@pytest.mark.parametrize("change,msg", [
    ({"replace": {"model_decoding.BrainTranslator": "model_decoding:Missing"}}, "has no Missing"),
    ({"count": ["model_decoding.Nope"]}, "has no Nope"),
    ({"exclude": ["zuco1/task3-TSR/0099/ZKB"]}, "not a sample of the view"),
    ({"tasks": TASKS[:2]}, "loaded 3 pickles"),
])
def test_runtime_refuses_what_it_cannot_honour(fake_upstream, tmp_path, change, msg):
    rt = shim.load_dev_runtime().Runtime.from_file(str(spec_file(tmp_path, **change)), "train", str(fake_upstream))
    with pytest.raises(SystemExit, match=msg):
        rt.install()
        import data
        data.ZuCo_dataset(view_dicts(), "train", None)


def test_runtime_refuses_modules_from_outside_the_source_tree(fake_upstream, tmp_path, monkeypatch):
    other = tmp_path / "elsewhere"
    other.mkdir()
    (other / "model_decoding.py").write_text(FAKE_MODEL)
    monkeypatch.setattr(sys, "path", [str(other)] + sys.path)
    rt = shim.load_dev_runtime().Runtime.from_file(str(spec_file(tmp_path)), "train", str(fake_upstream))
    with pytest.raises(SystemExit, match="not from the source tree"):
        rt.install_classes()


def test_shim_without_dev_spec_never_imports_the_runtime(fake_upstream, tmp_path, monkeypatch):
    ran = []
    monkeypatch.setattr(shim, "require_cuda", lambda cmd, rest: "cuda:0")
    for f in ("cap_cuda_memory", "report_cuda_peak", "load_bin_weights"):
        monkeypatch.setattr(shim, f, lambda: None)
    monkeypatch.setattr(shim, "run_upstream", lambda src, script, argv: ran.append(script))
    monkeypatch.delenv("SYNAPTEXT_DECODE_IDS_OUT", raising=False)
    shim.main(["train", "--src", str(fake_upstream), "--seed", "312", "--", "-cuda", "cuda:0"])
    shim.main(["eval", "--src", str(fake_upstream), "--variant", "eeg", "--", "-cuda", "cuda:0"])
    assert ran == ["train_decoding.py", "eval_decoding.py"]
    assert shim.RUNTIME_MODULE not in sys.modules, "a measurement run must never load the dev runtime"
    shim.main(["train", "--src", str(fake_upstream), "--seed", "312", "--dev-spec", str(spec_file(tmp_path)), "--",
               "-cuda", "cuda:0"])
    assert shim.RUNTIME_MODULE in sys.modules
    assert json.loads((tmp_path / "out" / "attest.json").read_text())["stage"] == "train"


def test_shim_eval_with_dev_spec_owns_the_control_and_writes_predictions(fake_upstream, tmp_path, monkeypatch):
    monkeypatch.setattr(shim, "require_cuda", lambda cmd, rest: "cuda:0")
    for f in ("cap_cuda_memory", "report_cuda_peak", "load_bin_weights"):
        monkeypatch.setattr(shim, f, lambda: None)
    monkeypatch.setattr(shim, "install_variant", lambda *a: pytest.fail("install_variant must not run with --dev-spec"))
    monkeypatch.setattr(shim, "apply_variant", lambda inputs, meta, v, po: None)
    ids_out = tmp_path / "ids.jsonl"
    monkeypatch.setenv("SYNAPTEXT_DECODE_IDS_OUT", str(ids_out))

    def fake_eval(src, script, argv):
        import data
        from transformers.tokenization_utils_base import PreTrainedTokenizerBase
        ds = data.ZuCo_dataset(view_dicts(), "test", None)
        eval_loop(PreTrainedTokenizerBase, len(ds.inputs))

    monkeypatch.setattr(shim, "run_upstream", fake_eval)
    shim.main(["eval", "--src", str(fake_upstream), "--variant", "zero", "--dev-spec",
               str(spec_file(tmp_path, eval_role="test")), "--", "-cuda", "cuda:0"])
    preds = (tmp_path / "out" / "predictions.jsonl").read_text().splitlines()
    assert len(preds) == 6
    assert [json.loads(x)["kind"] for x in ids_out.read_text().splitlines()] == ["target", "prediction"] * 6


# ----------------------------------------------------------------------------- label store and scorer
def test_label_store_checks_every_label_and_is_deterministic(tmp_path):
    import pickle
    view = tmp_path / "view"
    units, tasks = [], {}
    for t in TASKS:
        d = {s: [{"content": f"{t} {s} sentence {i}"} for i in range(4)] for s in ("ZAB", "ZKB")}
        p = view / t / "pickle" / f"{t}-dataset.pickle"
        p.parent.mkdir(parents=True)
        p.write_bytes(pickle.dumps(d))
        tasks[t] = {"pickle_sha256": sha(p.read_bytes())}
        for s in d:
            for i in range(4):
                units.append({"id": f"zuco1/{t}/{i:04d}/{s}", "participant": s, "role": "train",
                              "label_sha256": sha(d[s][i]["content"]), "text_key_sha256": "k"})
    man = tmp_path / "m.json"
    man.write_text(json.dumps({"protocol": "p@1", "dataset": "zuco1", "units": units, "source": {"tasks": tasks}}))
    a = L.build(str(view), str(man), str(tmp_path / "a"))
    b = L.build(str(view), str(man), str(tmp_path / "b"))
    assert a["sha256"] == b["sha256"] and a["n"] == len(units) and a["manifest_sha256"] == sha(man.read_bytes())
    assert (tmp_path / "a" / L.STORE).read_bytes() == (tmp_path / "b" / L.STORE).read_bytes()
    meta, store = L.read_store(str(tmp_path / "a"))
    assert store["zuco1/task2-NR/0003/ZKB"]["text"] == "task2-NR ZKB sentence 3"
    assert L.build(str(view), str(man), str(tmp_path / "a")) == a, "a current store is kept"
    units[0]["label_sha256"] = "0" * 64
    man.write_text(json.dumps({"protocol": "p@1", "dataset": "zuco1", "units": units, "source": {"tasks": tasks}}))
    with pytest.raises(SystemExit, match="not the one the manifest hashes"):
        L.build(str(view), str(man), str(tmp_path / "c"))
    tasks["task1-SR"]["pickle_sha256"] = "0" * 64
    man.write_text(json.dumps({"protocol": "p@1", "dataset": "zuco1", "units": units, "source": {"tasks": tasks}}))
    with pytest.raises(SystemExit, match="view pickle sha256"):
        L.build(str(view), str(man), str(tmp_path / "d"))


def store(tmp_path, rows):
    d = tmp_path / "store"
    d.mkdir(exist_ok=True)
    data = L.gzip_bytes([json.dumps(r, sort_keys=True) + "\n" for r in rows])
    (d / L.STORE).write_bytes(data)
    (d / L.META).write_text(json.dumps({"schema": L.SCHEMA, "manifest_sha256": "m", "sha256": sha(data), "n": len(rows)}))
    return d


def test_scorer_takes_targets_from_the_store_and_matches_unit_stats(tmp_path):
    labs = [{"id": "u1", "participant": "A", "role": "test", "text": "the cat sat on the mat"},
            {"id": "u2", "participant": "B", "role": "test", "text": "a dog ran"}]
    preds = tmp_path / "p.jsonl"
    preds.write_text("\n".join(json.dumps({"i": i, "id": u, "prediction": p, "target_decoded": "ignored"})
                               for i, (u, p) in enumerate([("u1", "the cat sat"), ("u2", "a dog walked fast")])))
    job = {"labels": str(store(tmp_path, labs)), "seed": 7, "role": "test", "metrics": METRICS,
           "cells": {"ar_eeg": str(preds)}, "out": str(tmp_path / "units.jsonl")}
    res = S.score(job, scorers=S.Scorers(METRICS, rouge=fake_rouge, tokenize=str.split))
    rows = [json.loads(x) for x in (tmp_path / "units.jsonl").read_text().splitlines()]
    assert [r["participant"] for r in rows] == ["A", "B"] and all(r["seed"] == 7 for r in rows)
    assert rows[0]["scores"]["bleu1.torchmetrics_word@1"] == unit_stats.bleu_unit("the cat sat", labs[0]["text"], 1)
    assert rows[1]["scores"]["wer.jiwer@1"] == [2, 3]
    want = unit_stats.value(S.DECLS["bleu1.torchmetrics_word@1"], [r["scores"]["bleu1.torchmetrics_word@1"] for r in rows])
    assert res["values"]["ar_eeg"]["bleu1.torchmetrics_word@1"] == want
    assert res["decls"] == {m: S.DECLS[m] for m in METRICS}


@pytest.mark.parametrize("pred_rows,msg", [
    ([("zz", "x")], "has no label"),
    ([("u1", "x"), ("u1", "y")], "predicted twice"),
])
def test_scorer_refuses_units_it_cannot_score(tmp_path, pred_rows, msg):
    labs = [{"id": "u1", "participant": "A", "role": "test", "text": "a b"}]
    preds = tmp_path / "p.jsonl"
    preds.write_text("\n".join(json.dumps({"i": i, "id": u, "prediction": p}) for i, (u, p) in enumerate(pred_rows)))
    job = {"labels": str(store(tmp_path, labs)), "seed": 1, "role": "test", "metrics": METRICS[:1],
           "cells": {"ar_eeg": str(preds)}, "out": str(tmp_path / "u.jsonl")}
    with pytest.raises(SystemExit, match=msg):
        S.score(job)
    assert not (tmp_path / "u.jsonl").exists(), "a failed scoring writes nothing"


def test_scorer_refuses_another_roles_units_and_unknown_metrics(tmp_path):
    labs = [{"id": "u1", "participant": "A", "role": "train", "text": "a b"}]
    preds = tmp_path / "p.jsonl"
    preds.write_text(json.dumps({"i": 0, "id": "u1", "prediction": "a"}))
    job = {"labels": str(store(tmp_path, labs)), "seed": 1, "role": "test", "metrics": METRICS[:1],
           "cells": {"ar_eeg": str(preds)}, "out": str(tmp_path / "u.jsonl")}
    with pytest.raises(SystemExit, match="is a train unit, not test"):
        S.score(job)
    with pytest.raises(SystemExit, match="unknown metrics"):
        S.Scorers(["bleu9.x@1"])


# ----------------------------------------------------------------------------- write_dev_record
DECLS = {"bleu1.torchmetrics_word@1": {"agg": "corpus_bleu", "order": 1, "higher_is_better": True},
         "wer.jiwer@1": {"agg": "ratio", "higher_is_better": False}}


def dev_rows(seeds=(1, 2), cells=("ar_eeg",)):
    return [{"id": f"u{i}", "participant": "A" if i % 2 else "B", "seed": s, "cell": c,
             "scores": {"bleu1.torchmetrics_word@1": [i % 3, 3, 3, 4], "wer.jiwer@1": [i % 2, 4]}}
            for s in seeds for c in cells for i in range(4)]


def dev_record(**kw):
    return {"run_id": "r", "config": "c", "split": "val", "seeds": [1, 2], "lineage": {"kind": "anchor"},
            "method_env": {"gpu": "g"}, "attestation": {"level": "ids"},
            "guards": {"ok": True, "failed": [], "checks": {}}, **kw}


def test_write_dev_record_writes_what_compare_checks(tmp_path):
    p = records.write_dev_record(tmp_path / "e" / "val", dev_record(), dev_rows(), DECLS, index=tmp_path / "i.jsonl")
    rec = json.loads(p.read_text())
    side = (tmp_path / "e" / "val" / records.DEV_UNITS).read_bytes()
    assert rec["units"] == {"path": "units.jsonl.gz", "sha256": sha(side), "n": 8, "metrics": DECLS}
    assert rec["kind"] == "dev" and rec["comparison"] == []
    rows = [json.loads(x) for x in gzip.decompress(side).decode().splitlines()]
    for s in (1, 2):
        got = rec["summary"]["ar_eeg"]["bleu1.torchmetrics_word@1"]["seeds"][str(s)]
        assert got == unit_stats.value(DECLS["bleu1.torchmetrics_word@1"],
                                       [r["scores"]["bleu1.torchmetrics_word@1"] for r in rows if r["seed"] == s])
    again = records.write_dev_record(tmp_path / "f", dev_record(), list(reversed(dev_rows())), DECLS,
                                     index=tmp_path / "i.jsonl")
    assert (again.parent / records.DEV_UNITS).read_bytes() == side, "equal rows give equal sidecar bytes"
    assert len((tmp_path / "i.jsonl").read_text().splitlines()) == 2


@pytest.mark.parametrize("mutate,msg", [
    (lambda rec, rows: rows[0]["scores"]["wer.jiwer@1"].__setitem__(0, 0.5), "whole numbers"),
    (lambda rec, rows: rows[0]["scores"]["bleu1.torchmetrics_word@1"].__setitem__(0, 9), "matches <= candidate"),
    (lambda rec, rows: rows.append(dict(rows[0])), "two sidecar rows"),
    (lambda rec, rows: rows[1].__setitem__("participant", "Z") or rows[1].__setitem__("id", "u0"), "two"),
    (lambda rec, rows: rows[0].__setitem__("seed", "1"), "not an integer"),
    (lambda rec, rows: rec.__setitem__("x", float("nan")), "not a finite number"),
    (lambda rec, rows: rec.__setitem__("x", 10 ** 400), "not a finite number"),
    (lambda rec, rows: rec.__setitem__("x", "\ud800"), "strict UTF-8"),
    (lambda rec, rows: rec.__setitem__("guards", {"ok": True, "failed": ["a"]}), "ok == "),
    (lambda rec, rows: rec.__setitem__("seeds", [1, 2, 3]), "not the record's"),
    (lambda rec, rows: rec.__setitem__("deep", json.loads("[" * 70 + "]" * 70)), "nest more than 64"),
    (lambda rec, rows: [r["scores"]["wer.jiwer@1"].__setitem__(1, 0) for r in rows if r["seed"] == 2], "denominator"),
])
def test_write_dev_record_refuses_what_the_contract_forbids(tmp_path, mutate, msg):
    rec, rows = dev_record(), dev_rows()
    mutate(rec, rows)
    with pytest.raises(records.DevRecordError, match=msg):
        records.write_dev_record(tmp_path / "e", rec, rows, DECLS, index=tmp_path / "i.jsonl")
    assert not (tmp_path / "e").exists(), "nothing is written"


def test_write_dev_record_refuses_results_and_undeclared_directions(tmp_path):
    with pytest.raises(records.DevRecordError, match="under results/"):
        records.write_dev_record(REPO / "results" / "reading_eeg" / "x" / "val", dev_record(), dev_rows(), DECLS,
                                 index=tmp_path / "i.jsonl")
    assert not (REPO / "results" / "reading_eeg" / "x").exists()
    bad = {"bleu1.torchmetrics_word@1": {"agg": "corpus_bleu", "order": 1}}
    with pytest.raises(records.DevRecordError, match="higher_is_better"):
        records.write_dev_record(tmp_path / "e", dev_record(), dev_rows(), bad, index=tmp_path / "i.jsonl")
    with pytest.raises(records.DevRecordError, match="no rows for seed"):
        records.write_dev_record(tmp_path / "e", dev_record(), dev_rows(cells=("ar_eeg",)) +
                                 [dict(dev_rows(seeds=(1,), cells=("ar_zero",))[0])], DECLS, index=tmp_path / "i.jsonl")


def test_the_eeg2text_defaults_are_the_measurement_arguments(monkeypatch):
    """train_args with neither src nor dev_spec is the measurement call (also covered byte for byte by the goldens)."""
    monkeypatch.setenv("SYNAPTEXT_ROOT", "/ws")
    a = E.train_args("wang", "BrainTranslator", "task1", 312, 5e-05, 5e-07, 30, 32, "cuda")
    assert a[:5] == ["train", "--src", str(E.upstream_src("wang")), "--seed", "312"] and "--dev-spec" not in a
    b = E.train_args("wang", "BrainTranslator", "task1", 312, 5e-05, 5e-07, 30, 32, "cuda", src=Path("/f"),
                     dev_spec=Path("/s.json"))
    assert b[:7] == ["train", "--src", "/f", "--seed", "312", "--dev-spec", "/s.json"] and b[7:] == a[5:]
