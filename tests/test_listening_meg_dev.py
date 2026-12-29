"""The `libribrain_speech` dev driver (M4a): windows and the split manifest, the recipe against E4.1's config,
block scoring, the record's guards, the runtime's attestation and the card. Core env only: upstream, torch and the
data are faked; the run itself is checked on a node (docs/design/dev-layer.md section 6, M4a).
"""
import gzip
import hashlib
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from synaptext import unit_stats as U
from synaptext.paths import REPO
from families.listening_meg import hpo_launch
from families.listening_meg import run_libribrain as rl
from families.listening_meg.dev import libribrain as D
from families.listening_meg.dev import recipe
from families.listening_meg.dev import runtime
from families.listening_meg.dev import windows as W

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib

TRAIN = [("0", str(s), "Sherlock1", "1") for s in (1, 2, 3)]
VAL, TEST = ("0", "11", "Sherlock1", "2"), ("0", "12", "Sherlock1", "2")


def labels_of(n, seed):
    rng = np.random.default_rng(seed)
    return [int(x) for x in (rng.random(n) < 0.7)]   # speech is the majority class, as in LibriBrain


def small_world(n_val=45, n_test=53):
    labels = {W.run_name(k): labels_of(30 + i, i) for i, k in enumerate(TRAIN)}
    labels[W.run_name(VAL)] = labels_of(n_val, 11)
    labels[W.run_name(TEST)] = labels_of(n_test, 12)
    runs = {"train": TRAIN, "val": [VAL], "test": [TEST]}
    return W.build_manifest("libribrain-speech-ses12@1", runs, labels), labels


# ----------------------------------------------------------------------------- windows and the manifest
def test_blocks_cover_a_run_in_order_and_the_last_may_be_short():
    assert W.blocks(45) == [(0, 20), (20, 40), (40, 45)]
    assert W.blocks(40) == [(0, 20), (20, 40)]
    with pytest.raises(ValueError):
        W.blocks(0)


def test_the_manifest_has_one_unit_per_training_run_and_per_block():
    m, labels = small_world()
    assert m["schema"] == "synaptext.split_manifest/1" and m["roles"] == W.ROLE_PARTITIONS
    assert m["counts"]["by_role"] == {"train": 3, "val": 3, "test": 3}
    assert m["source"]["tasks"]["sherlock"] == {"n_slots": 9, "slots": {"train": [0, 3], "val": [3, 6],
                                                                         "test": [6, 9]}}
    ids = [u["id"] for u in m["units"]]
    assert ids[0] == "libribrain/sherlock/0000/0" and ids[-1] == "libribrain/sherlock/0008/0" and len(set(ids)) == 9
    last = m["units"][-1]
    assert last["run"] == list(TEST) and last["windows"] == [40, 53]
    assert last["label_sha256"] == W.labels_sha256(labels[W.run_name(TEST)][40:53])
    # a chapter is one text key: no key in two roles
    keys = {}
    for u in m["units"]:
        keys.setdefault(u["text_key_sha256"], set()).add(u["role"])
    assert all(len(r) == 1 for r in keys.values())
    assert W.role_windows(m, "test")[:2] == ["0/12/Sherlock1/2/00000", "0/12/Sherlock1/2/00001"]
    assert len(W.role_windows(m, "val")) == 45


def test_the_manifest_refuses_an_empty_role_and_a_run_without_labels():
    _, labels = small_world()
    with pytest.raises(ValueError, match="role val has no run"):
        W.build_manifest("p@1", {"train": TRAIN, "val": [], "test": [TEST]}, labels)
    del labels[W.run_name(TEST)]
    with pytest.raises(ValueError, match="role test: run 0/12/Sherlock1/2 has no window labels"):
        W.build_manifest("p@1", {"train": TRAIN, "val": [VAL], "test": [TEST]}, labels)


# ----------------------------------------------------------------------------- the recipe
E41 = {
    "general": {"seed": 0, "wandb": False, "output_path": "/runs/e41/seed0/results",
                "checkpoint_path": "/runs/e41/seed0/checkpoints"},
    "data": {"general": {}, "dataloader": {"batch_size": 256, "num_workers": 3},
             "datasets": {p: [{"libribrain_speech_simplified": {"data_path": "/tree", "tmin": 0.0, "tmax": 0.5}}]
                          for p in ("train", "val", "test")}},
    "optimizer": {"name": "adam", "config": {"lr": 0.0003}},
    "trainer": {"max_epochs": 10},
}


def test_the_empty_delta_training_config_is_e41s_without_test_and_with_the_runs_paths(tmp_path):
    knobs = recipe.measured_knobs(E41)
    assert knobs == {"lr": 0.0003, "epochs": 10, "batch": 256}
    c = recipe.train_config(E41, knobs, tmp_path)
    want = json.loads(json.dumps(E41))
    del want["data"]["datasets"]["test"]
    want["general"]["output_path"] = str(tmp_path / "results")
    want["general"]["checkpoint_path"] = str(tmp_path / "checkpoints")
    assert c == want
    assert "test" in E41["data"]["datasets"]          # the input is not changed


def test_knobs_set_their_yaml_keys_and_nothing_else(tmp_path):
    c = recipe.train_config(E41, {"lr": 1e-4, "epochs": 3, "batch": 64}, tmp_path)
    assert (c["optimizer"]["config"]["lr"], c["trainer"]["max_epochs"], c["data"]["dataloader"]["batch_size"]) == \
        (1e-4, 3, 64)
    with pytest.raises(ValueError, match="knobs must be exactly"):
        recipe.train_config(E41, {"lr": 1e-4}, tmp_path)
    with pytest.raises(ValueError, match="no test partition"):
        recipe.train_config(c, {"lr": 1e-4, "epochs": 3, "batch": 64}, tmp_path)


def test_the_eval_config_holds_the_training_partition_and_one_role():
    c = recipe.eval_config(E41, {"lr": 1e-4, "epochs": 3, "batch": 64}, "test")
    assert sorted(c["data"]["datasets"]) == ["test", "train"] and c["data"]["dataloader"]["batch_size"] == 64
    with pytest.raises(ValueError):
        recipe.eval_config(E41, {"lr": 1e-4, "epochs": 3, "batch": 64}, "train")


def test_the_card_names_the_recipes_knobs_and_the_drivers_controls():
    card = tomllib.loads((REPO / "pipeline" / "zoo" / "libribrain_speech" / "method.toml").read_text())
    assert {k: v[0] for k, v in card["knobs"].items()} == \
        {k: "yaml:" + ".".join(p) for k, p in recipe.KNOBS.items()}
    assert {k: v[1] for k, v in card["knobs"].items()} == recipe.measured_knobs(E41)
    assert card["driver"]["module"] == D.__name__
    from families.listening_meg.dev import evaluate as EV
    assert {f"cls_{k}": v for k, v in card["controls"].items()} == {k: v for k, v in EV.CONTROLS.items() if v}
    assert card["resources"]["gpu_mem_mib"] == 2048


def test_the_cards_data_names_the_view_and_manifest_builders_of_views_py():
    import importlib
    data = tomllib.loads((REPO / "pipeline" / "zoo" / "libribrain_speech" / "method.toml").read_text())["data"]
    assert data["accepts"] == [{"modality": "meg", "task": "speech"}] and data["view_builder_version"] == 1
    for key in ("view_builder", "manifest_builder"):
        module, fn = data[key].split(":")
        assert callable(getattr(importlib.import_module(module), fn)), data[key]


def test_the_cards_knob_values_are_upstreams_base_config_when_the_clone_is_here():
    yaml = pytest.importorskip("yaml")
    import os
    if not os.environ.get("SYNAPTEXT_ROOT"):
        pytest.skip("no bench workspace (SYNAPTEXT_ROOT)")
    base = rl.upstream_dirs()[0] / "configs" / "speech" / "full-training" / "base-config.yaml"
    if not base.is_file():
        pytest.skip("libribrain-experiments is not cloned in this workspace")
    assert recipe.measured_knobs(yaml.safe_load(base.read_text())) == {"lr": 0.0003, "epochs": 10, "batch": 256}


def test_evaluate_reads_run_validations_numpy_and_torch_outputs():
    # job mango_deer_zbg1tn969p: run_validation returned numpy arrays, and `.cpu()` on them stopped every evaluation
    from families.listening_meg.dev import evaluate as EV
    assert EV.ints(np.array([0, 1, 1])) == [0, 1, 1]
    assert EV.ints([1, 0]) == [1, 0]
    got = EV.scalars({"a": np.float32(0.5), "b": np.array([0.25]), "c": 2, "d": np.array([1.0, 2.0]), "e": "x",
                      "f": True})
    assert got == {"a": 0.5, "b": 0.25, "c": 2.0}
    torch = pytest.importorskip("torch")
    assert EV.ints(torch.tensor([1, 0, 1])) == [1, 0, 1]
    assert EV.scalars({"t": torch.tensor(0.75), "u": torch.tensor([1.0, 2.0])}) == {"t": 0.75}



def test_evaluate_reads_what_upstreams_run_validation_returns():
    # libribrain-experiments@08e4d8f utils.py run_validation: `result` holds 0-d metric tensors on the module's device,
    # a wandb confusion-matrix object under val_cm, and per-class keys f"val_class_{c}_f1" with c a 0-d tensor from
    # all_targets.unique(); it returns (result, all_targets.cpu().numpy(), all_preds.cpu().numpy(), logits ...)
    torch = pytest.importorskip("torch")
    from families.listening_meg.dev import evaluate as EV
    targets = torch.stack([torch.tensor(v) for v in (0, 1, 1, 0, 1)])
    preds = torch.stack([torch.tensor(v) for v in (0, 1, 0, 0, 1)])
    result = {"val_cm": object(), "val_bal_acc": torch.tensor(0.8333), "val_f1_macro": torch.tensor(0.8),
              "val_f1_micro": torch.tensor(0.8), "val_loss": torch.tensor(0.4)}
    for c in targets.unique():
        result[f"val_class_{c}_f1"] = torch.tensor(0.8 if int(c) == 1 else 0.75)
    y, p = targets.cpu().numpy(), preds.cpu().numpy()
    assert (EV.ints(y), EV.ints(p)) == ([0, 1, 1, 0, 1], [0, 1, 0, 0, 1])
    native = {D.NATIVE[k]: v for k, v in EV.scalars(result).items() if k in D.NATIVE}
    assert set(native) == set(D.NATIVE.values()), native
    assert native["f1_speech"] == pytest.approx(0.8)
    assert "val_cm" not in EV.scalars(result)

# ----------------------------------------------------------------------------- scoring
def predictions(m, labels, role, flip_every=0):
    out = []
    for w in W.role_windows(m, role):
        run, i = w.rsplit("/", 1)
        y = labels[run][int(i)]
        p = 1 - y if flip_every and int(i) % flip_every == 0 else y
        out.append({"window": w, "pred": p, "target": y})
    return out


def test_block_statistics_sum_to_the_window_metrics():
    m, labels = small_world()
    store = {w: labels[w.rsplit("/", 1)[0]][int(w.rsplit("/", 1)[1])] for w in W.role_windows(m, "test")}
    preds = predictions(m, labels, "test", flip_every=3)
    rows, differ = D.score_rows(m, "test", store, 0, {"cls_meg": preds})
    assert differ == {"cls_meg": 0} and len(rows) == 3
    y = np.array([store[p["window"]] for p in preds])
    p = np.array([p["pred"] for p in preds])
    f1 = U.value(D.DECLS[D.F1], [r["scores"][D.F1] for r in rows])
    assert f1 == pytest.approx(rl.f1_class(1)(y, p))
    bal = U.value(D.DECLS[D.BAL], [r["scores"][D.BAL] for r in rows])
    assert bal == pytest.approx(np.mean([np.mean(p[y == c] == c) for c in (0, 1)]))


def test_a_prediction_missing_from_a_block_is_refused():
    m, labels = small_world()
    store = {w: 0 for w in W.role_windows(m, "test")}
    with pytest.raises(SystemExit, match="no prediction for window"):
        D.score_rows(m, "test", store, 0, {"cls_meg": predictions(m, labels, "test")[:-1]})


# ----------------------------------------------------------------------------- the driver end to end, faked upstream
@pytest.fixture
def world(monkeypatch, tmp_path):
    root = tmp_path / "w"
    monkeypatch.setenv("SYNAPTEXT_ROOT", str(root))
    monkeypatch.setenv("SYNAPTEXT_RUNS", str(root / "runs"))
    m, labels = small_world()
    man = tmp_path / "manifest.json"
    man.write_text(json.dumps(m, indent=1) + "\n")
    msha = hashlib.sha256(man.read_bytes()).hexdigest()
    R = {"schema": D.RESOLVED_SCHEMA, "project": "p", "config": "anchor", "kind": "anchor", "seeds": [0, 1],
         "knobs": {"lr": 0.0003, "epochs": 10, "batch": 256}, "changed_knobs": {}, "replace": {},
         "checkpoints": "best", "code": {"src": str(tmp_path / "src")}, "anchor_key": "k",
         "method": {"id": D.METHOD, "upstream": "neural-processing-lab/libribrain-experiments@08e4d8f",
                    "upstream_tree": "7a8601e4c2e1ac7dca6cf173d93d180969942478",
                    "env": {"name": "listening_meg_pnpl", "lock_sha256": "0" * 64},
                    "controls": {"noise": "gauss_clip10@1", "shuffled": "circshift_half@1"}},
         "protocol": {"id": "libribrain-speech-ses12@1", "sha256": "1" * 64, "manifest": str(man),
                      "manifest_sha256": msha, "roles": dict(W.ROLE_PARTITIONS), "held_out_unit": "block",
                      "view": "libribrain/tree",
                      "metrics": {"headline": D.F1, "primary": [D.F1, D.BAL], "report": []}}}
    rpath = tmp_path / "resolved.json"
    rpath.write_text(json.dumps(R))
    R = D.load_resolved(rpath)
    # the label store, as dev/prep.py labels writes it
    store = {}
    for role in ("val", "test"):
        for w in W.role_windows(m, role):
            run, i = w.rsplit("/", 1)
            store[w] = labels[run][int(i)]
    body = {"schema": "synaptext.labels/1", "manifest_sha256": msha, "labels": store}
    ld = D.labels_dir(R)
    ld.mkdir(parents=True)
    (ld / "labels.json").write_text(json.dumps(body))
    (ld / "meta.json").write_text(json.dumps({"schema": "synaptext.labels/1", "manifest_sha256": msha, "n": len(store),
                                              "sha256": hashlib.sha256(W.canonical(body)).hexdigest()}))
    raw = tmp_path / "raw"
    for s in R["seeds"]:
        sd = raw / f"s{s}"
        att_train = {"train": [W.run_name(k) for k in TRAIN], "val": W.role_windows(m, "val")}
        (sd / "dev_train").mkdir(parents=True)
        (sd / "dev_train" / "attest.json").write_text(json.dumps({"phases": att_train, "env": {"gpu": "A100"}}))
        (sd / "train.done").write_text("")
        for split in ("val", "test"):
            for c in D.CELLS:
                cd = sd / split / c
                cd.mkdir(parents=True)
                preds = predictions(m, labels, split, flip_every={"cls_meg": 5, "cls_noise": 2,
                                                                  "cls_shuffled": 2}[c] + s)
                with open(cd / "predictions.jsonl", "w") as f:
                    for p in preds:
                        f.write(json.dumps(p) + "\n")
                (cd / "native.json").write_text(json.dumps({"val_class_1_f1": 0.9, "val_bal_acc": 0.7,
                                                            "val_loss": 0.5}))
                (cd / "attest.json").write_text(json.dumps({"phases": {split: W.role_windows(m, split)}}))
            D.score(R, sd / split, split, s)
    return types.SimpleNamespace(R=R, raw=raw, m=m, labels=labels, tmp=tmp_path, rpath=rpath)


def test_the_record_holds_both_metrics_every_cell_the_null_and_upstreams_own_values(world):
    path = D.stage_record(world.R, world.raw, world.tmp / "records", "rid", "test")
    rec = json.loads(Path(path).read_text())
    assert rec["guards"] == {"ok": True, "failed": [], "checks": rec["guards"]["checks"]}
    assert "host" not in rec, "dev records name no machine"
    assert sorted(rec["summary"]) == sorted(D.CELLS)
    assert sorted(rec["summary"]["cls_meg"]) == sorted([D.F1, D.BAL])
    null = rec["summary"]["cls_meg"][D.F1]["null"]
    assert null["kind"] == "circular_shift" and sorted(null["seeds"]) == ["0", "1"]
    assert rec["native"] == {"0": {"cls_meg": {"f1_speech": 0.9, "bal_acc": 0.7}},
                             "1": {"cls_meg": {"f1_speech": 0.9, "bal_acc": 0.7}}}
    assert rec["protocol"]["controls"] == {"noise": "gauss_clip10@1", "shuffled": "circshift_half@1"}
    with gzip.open(Path(path).parent / "units.jsonl.gz", "rt") as f:
        rows = [json.loads(line) for line in f]
    assert len(rows) == 2 * 3 * 3    # seeds x cells x test blocks


def test_a_training_that_saw_other_validation_windows_fails_the_guards(world):
    a = world.raw / "s1" / "dev_train" / "attest.json"
    doc = json.loads(a.read_text())
    doc["phases"]["val"] = doc["phases"]["val"][:-1]
    a.write_text(json.dumps(doc))
    rec = json.loads(Path(D.stage_record(world.R, world.raw, world.tmp / "records", "rid", "test")).read_text())
    assert rec["guards"]["failed"] == ["eval_ids_mismatch"]


def test_a_training_on_a_held_out_chapter_fails_the_guards(world):
    a = world.raw / "s0" / "dev_train" / "attest.json"
    doc = json.loads(a.read_text())
    doc["phases"]["train"].append(W.run_name(TEST))
    a.write_text(json.dumps(doc))
    rec = json.loads(Path(D.stage_record(world.R, world.raw, world.tmp / "records", "rid", "test")).read_text())
    assert rec["guards"]["failed"] == ["train_ids_not_subset", "text_overlap"]


def test_upstream_targets_that_differ_from_the_label_store_fail_the_guards(world):
    sd = world.raw / "s0" / "test"
    rows = [json.loads(line) for line in (sd / "cls_meg" / "predictions.jsonl").read_text().splitlines()]
    rows[0]["target"] = 1 - rows[0]["target"]
    (sd / "cls_meg" / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    for p in sd.glob("units.jsonl*"):
        p.unlink()
    D.score(world.R, sd, "test", 0)
    rec = json.loads(Path(D.stage_record(world.R, world.raw, world.tmp / "records", "rid", "test")).read_text())
    assert rec["guards"]["failed"] == ["targets_differ_from_labels"]


def test_test_needs_a_finished_training(world, monkeypatch):
    monkeypatch.setattr(D, "granted_card", lambda: "cuda:0")
    (world.raw / "s1" / "train.done").unlink()
    with pytest.raises(SystemExit, match="no finished training"):
        D.stage_test(world.R, world.raw, 1)


def test_train_and_test_refuse_to_run_without_a_granted_card(world, monkeypatch):
    monkeypatch.delenv("SYNAPTEXT_JOB_ID", raising=False)
    with pytest.raises(SystemExit, match="granted"):
        D.stage_test(world.R, world.raw, 0)


@pytest.mark.parametrize("change, message", [
    (lambda r: r["method"].update(id="wang_bart"), "is not libribrain_speech"),
    (lambda r: r["protocol"].update(roles={"train": "train", "val": "dev", "test": "test"}), "upstream's partitions"),
    (lambda r: r["knobs"].pop("lr"), "knobs must be exactly"),
    (lambda r: r.update(seeds=[10]), "must be in 0..9"),
    (lambda r: r["protocol"]["metrics"].update(report=["wer.jiwer@1"]), "not ones this driver scores"),
    (lambda r: r.update(replace={"a.B": "c.D"}), "not wired"),
])
def test_the_driver_refuses_another_card_split_knob_set_seed_or_metric(world, change, message):
    r = json.loads(world.rpath.read_text())
    change(r)
    world.rpath.write_text(json.dumps(r))
    with pytest.raises(SystemExit, match=message):
        D.load_resolved(world.rpath)


# ----------------------------------------------------------------------------- the runtime (hpo_launch --dev-spec)
class FakeRuns:
    def __init__(self, keys, n):
        self.run_keys = keys
        self.samples = [(*k, 0.5 * i, [0] * 125) for k in keys for i in range(n)]


class Simplified:
    def __init__(self, d):
        self.dataset = d


class Concat:
    def __init__(self, *ds):
        self.datasets = list(ds)


def test_runtime_attests_training_runs_and_validation_windows_and_refuses_a_test_partition(tmp_path, monkeypatch):
    train = Concat(Simplified(FakeRuns(TRAIN[:2], 3)))
    val = Concat(Simplified(FakeRuns([VAL], 4)))
    calls = []
    utils = types.ModuleType("libribrain_experiments.utils")
    utils.get_datasets_from_config = lambda cfg: calls.append(cfg) or (train, val, cfg.get("test"), ["s", "n"])
    pkg = types.ModuleType("libribrain_experiments")
    pkg.utils = utils
    monkeypatch.setitem(sys.modules, "libribrain_experiments", pkg)
    monkeypatch.setitem(sys.modules, "libribrain_experiments.utils", utils)
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"schema": runtime.SPEC_SCHEMA, "out": str(tmp_path / "att")}))
    runtime.install(spec)
    out = utils.get_datasets_from_config({})
    assert out[0] is train and calls == [{}]
    att = json.loads((tmp_path / "att" / "attest.json").read_text())
    assert att["schema"] == runtime.ATTEST_SCHEMA
    assert att["phases"]["train"] == [W.run_name(k) for k in TRAIN[:2]]
    assert att["phases"]["val"] == [W.window_id(VAL, i) for i in range(4)]
    with pytest.raises(SystemExit, match="never builds test"):
        utils.get_datasets_from_config({"test": object()})


def test_hpo_launch_takes_dev_spec_only_before_the_script():
    with pytest.raises(SystemExit, match="needs a spec file"):
        hpo_launch.main(["--dev-spec"])
    with pytest.raises(SystemExit, match="usage"):
        hpo_launch.main(["--dev-spec", "spec.json"])


# ----------------------------------------------------------------------------- controls behind the registry
class MeasuredControl:
    """dev/evaluate.py's Control as M4a measured with it (before the registry): the reference the new path must equal
    window for window."""
    NOISE_SEED, CLIP = 20261211, 10.0

    def __init__(self, base, cell, seed):
        self.base, self.cell, self.seed, self.n = base, cell, seed, len(base)

    def __getitem__(self, i):
        import torch
        x, y = self.base[i][0], self.base[i][1]
        if self.cell == "cls_noise":
            g = torch.Generator().manual_seed(self.NOISE_SEED * 1_000_003 + self.seed * 100_003 + i)
            x = torch.clamp(torch.randn(tuple(x.shape), generator=g, dtype=x.dtype), -self.CLIP, self.CLIP)
        elif self.cell == "cls_shuffled":
            x = self.base[(i + self.n // 2) % self.n][0]
        return [x, y]


def role(torch, n=7):
    g = torch.Generator().manual_seed(5)
    return [(torch.randn((4, 10), generator=g) * 3, i % 2) for i in range(n)]


def test_the_controls_behind_the_registry_give_the_measured_windows():
    torch = pytest.importorskip("torch")
    from families.listening_meg.dev import evaluate as EV
    base = role(torch)
    for cell in ("cls_meg", "cls_noise", "cls_shuffled"):
        for seed in (0, 3):
            new, old = EV.Control(base, cell, seed), MeasuredControl(base, cell, seed)
            assert len(new) == len(base)
            for i in reversed(range(len(base))):  # any loader order
                (x, y), (x0, y0) = new[i], old[i]
                assert torch.equal(x, x0) and x.dtype == x0.dtype and y == y0, (cell, seed, i)


def test_a_plugins_control_gets_the_role_as_an_array(monkeypatch):
    torch = pytest.importorskip("torch")
    from families.listening_meg.dev import evaluate as EV
    seen = {}

    def flip(x, meta, rng):
        seen.update(meta)
        return x[..., ::-1].copy()

    entry = EV.SC.Entry("lab:flip@1", "lab:flip", "", "entry_point", "lab", "1", "")
    monkeypatch.setattr(EV.SC, "load", lambda name: (entry, flip))
    base = role(torch, 5)
    c = EV.Control(base, "cls_noise", 2, {"cls_noise": "lab:flip@1"})
    assert all(torch.equal(c[i][0], base[i][0].flip(-1)) and c[i][1] == base[i][1] for i in range(5))
    assert seen == {"seed": 2, "index": [0, 1, 2, 3, 4]}
    monkeypatch.setattr(EV.SC, "load", lambda name: (entry, lambda x, m, r: x[:, :2]))
    with pytest.raises(SystemExit, match="not a float32 array of shape"):
        EV.Control(base, "cls_noise", 2, {"cls_noise": "lab:flip@1"})
    other = entry._replace(native="reading_eeg")
    monkeypatch.setattr(EV.SC, "load", lambda name: (other, flip))
    with pytest.raises(SystemExit, match="built for reading_eeg's inputs"):
        EV.Control(base, "cls_noise", 2, {"cls_noise": "zero@1"})


def test_the_driver_passes_the_cards_controls_and_names_the_plugins_ones():
    card = tomllib.loads((REPO / "pipeline" / "zoo" / "libribrain_speech" / "method.toml").read_text())
    assert D.cell_controls(card) == {"cls_noise": "gauss_clip10@1", "cls_shuffled": "circshift_half@1"}
    assert D.plugin_controls(card) == []
    lab = {"controls": {"noise": "lab:pink@1", "shuffled": "circshift_half@1", "zero": "zero@1"}}
    assert D.cell_controls(lab) == {"cls_noise": "lab:pink@1", "cls_shuffled": "circshift_half@1"}
    assert D.plugin_controls(lab) == ["lab:pink@1"]
