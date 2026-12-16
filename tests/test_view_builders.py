"""X4 view builders: the view spec of a local protocol (synaptext/datacard/views.py) and `libribrain-h5@1`
(families/listening_meg/dev/views.py), the tree upstream's LibriBrain loader reads (docs/design/extensibility.md §3.3).

The datasets are synthetic: MEG speech recordings in the minimal layout (npy, and one LibriBrain-style h5), whose
events alternate speech and silence. Upstream's dataset class is not in the core env, so its speech-label rule
(frozen-pnpl@dc85ce0 speech_dataset.py get_speech_silence_labels_for_session and _collect_speech_samples) is copied
below and run on the events the builder wrote.
"""
import json
import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from synaptext.datacard import __main__ as M
from synaptext.datacard import views as V

REPO = Path(__file__).resolve().parents[1]
ABOUT = ["--licence", "none", "--access", "private", "--consent-note", "synthetic"]
HZ = 250
KEYS = [("0", str(s), "Sherlock1", "1") for s in range(1, 13)]


def run(capsys, *argv):
    code = M.main([str(a) for a in argv])
    doc = json.loads(capsys.readouterr().out)
    assert doc["exit_code"] == code, doc
    return code, doc


def tsv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\t".join(header) + "\n" + "".join("\t".join(str(x) for x in r) + "\n" for r in rows))


def speech_dataset(root, sessions=("s1", "s2", "s3", "s4"), h5_session=None):
    """One listener, one run per session, 20 s each: 2 s of speech, then 1 s of silence, repeated."""
    rng = np.random.default_rng(0)
    rows = []
    for ses in sessions:
        data = rng.standard_normal((4, 20 * HZ)).astype("float32")
        if ses == h5_session:
            import h5py
            rel = f"raw/sub-0_ses-{ses}_meg.h5"
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            with h5py.File(root / rel, "w") as f:
                f.create_dataset("data", data=data)
                f.attrs["sample_frequency"] = float(HZ)
            rows.append(["0", ses, "r1", rel, "h5", ""])
        else:
            rel = f"raw/sub-0_ses-{ses}.npy"
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            np.save(root / rel, data)
            rows.append(["0", ses, "r1", rel, "npy", str(HZ)])
        ev = []
        for k in range(6):
            ev.append([f"{3.0 * k:.3f}", "2.0", "speech"])
            ev.append([f"{3.0 * k + 2:.3f}", "1.0", "silence"])
        tsv(root / "events" / f"0_{ses}_r1.tsv", ["onset", "duration", "label"], ev)
    tsv(root / "channels.tsv", ["name", "type"], [[f"m{i}", "mag"] for i in range(4)])
    tsv(root / "recordings.tsv", ["participant", "session", "run", "path", "format", "sampling_hz"], rows)
    return root


@pytest.fixture
def local(tmp_path, capsys):
    """A speech dataset and a protocol held out by session (test s4, val s3)."""
    src = speech_dataset(tmp_path / "src")
    ws = tmp_path / "ws"
    code, doc = run(capsys, "add", src, "--workspace", ws, "--modality", "meg", "--task", "speech", "--name", "talk",
                    *ABOUT)
    assert code in (0, 5), doc["lines"]
    code, doc = run(capsys, "protocol-new", "--workspace", ws, "--repo", REPO, "--data", "local:talk", "--held-out",
                    "session", "--test", "s4", "--val", "s3")
    assert code == 0 and doc["written"], doc["lines"]
    return ws, doc["id"]


def test_the_spec_gives_each_recording_its_role_and_items(local):
    ws, pid = local
    spec = V.view_spec(ws, pid)
    assert (spec["schema"], spec["task"], spec["modality"], spec["protocol"]) == (V.SCHEMA, "speech", "meg", pid)
    assert [(r["session"], r["role"]) for r in spec["recordings"]] == \
        [("s1", "train"), ("s2", "train"), ("s3", "val"), ("s4", "test")]
    r = spec["recordings"][0]
    assert Path(r["path"]).is_file() and (r["format"], r["sampling_hz"], r["n_channels"]) == ("npy", 250.0, 4)
    assert [it["label"] for it in r["items"][:3]] == ["speech", "silence", "speech"]
    assert [it["onset_s"] for it in r["items"]] == sorted(it["onset_s"] for it in r["items"])
    assert V.view_spec(ws, pid)["spec_sha256"] == spec["spec_sha256"]


def test_a_protocol_that_splits_a_recording_is_refused(tmp_path, capsys):
    import importlib.util
    spec = importlib.util.spec_from_file_location("syn", REPO / "examples/datacard/make_synthetic.py")
    syn = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(syn)
    src = syn.minimal(tmp_path / "src", participants=("p01", "p02", "p03"))
    ws = tmp_path / "ws"
    assert run(capsys, "add", src, "--workspace", ws, "--modality", "eeg", "--task", "sentences", "--name", "rd",
               *ABOUT)[0] == 0
    code, doc = run(capsys, "protocol-new", "--workspace", ws, "--repo", REPO, "--data", "local:rd", "--held-out",
                    "sentence", "--fractions", "50,25,25")
    assert code == 0, doc["lines"]
    with pytest.raises(V.ViewError, match="needs each recording in one role, a protocol held out by run or coarser"):
        V.view_spec(ws, doc["id"])
    with pytest.raises(V.ViewError, match="not a local protocol id"):
        V.view_spec(ws, "libribrain-speech-ses12@1")


# ----------------------------------------------------------------------------- libribrain-h5@1
def upstream_speech_windows(events_path, sfreq, n_samples, tmin=0.0, tmax=0.5):
    """frozen-pnpl's speech labels of a run's windows (middle sample), as LibriBrainSpeech computes them."""
    import pandas as pd
    df = pd.read_csv(events_path, sep="\t")
    df["timemeg_samples"] = (pd.to_numeric(df["timemeg"], errors="coerce") * sfreq).astype(int)
    df["duration_samples"] = (pd.to_numeric(df["duration"], errors="coerce") * sfreq).astype(int)
    silence = df[df["kind"] == "silence"]
    labels = np.ones((silence["timemeg_samples"] + silence["duration_samples"]).max() + 1, dtype=int)
    for _, row in silence.iterrows():
        labels[row["timemeg_samples"]:row["timemeg_samples"] + row["duration_samples"]] = 0
    w = int((tmax - tmin) * sfreq)
    return [int(labels[i:i + w][w // 2]) for i in range(0, len(labels), w) if len(labels[i:i + w]) == w]


def items_speech_windows(items, sfreq, w=125):
    """The same windows' labels computed from the spec's items: silence inside a silence item, speech elsewhere."""
    end = max(round((it["onset_s"] + it["duration_s"]) * sfreq) for it in items if it["label"] == "silence")
    lab = np.ones(end + 1, dtype=int)
    for it in items:
        if it["label"] == "silence":
            a = int(it["onset_s"] * sfreq)
            lab[a:a + int(it["duration_s"] * sfreq)] = 0
    return [int(lab[i + w // 2]) for i in range(0, len(lab) - w + 1, w)]


def builder():
    pytest.importorskip("h5py")
    from families.listening_meg.dev import views as B
    return B


def test_libribrain_h5_writes_the_tree_upstream_reads(local, tmp_path):
    B = builder()
    import h5py
    ws, pid = local
    spec = V.view_spec(ws, pid)
    view = B.libribrain_h5(spec, tmp_path / "view", {"run_keys": KEYS})
    out = tmp_path / "view"
    assert json.loads((out / "view.json").read_text()) == view
    assert (view["builder"], view["spec_sha256"], view["protocol"]) == ("libribrain-h5@1", spec["spec_sha256"], pid)
    assert view["roles"] == {"train": [list(KEYS[0]), list(KEYS[1])], "val": [list(KEYS[2])], "test": [list(KEYS[3])]}
    for run_, rec in zip(view["runs"], spec["recordings"]):
        assert run_["h5"] == (f"Sherlock1/derivatives/serialised/sub-0_ses-{run_['key'][1]}_task-Sherlock1_run-1_"
                              "proc-bads+headpos+sss+notch+bp+ds_meg.h5")
        with h5py.File(out / run_["h5"], "r") as f:
            assert f.attrs["sample_frequency"] == HZ and f["data"].dtype == np.float32
            assert np.array_equal(f["data"][()], np.load(rec["path"]))
        got = upstream_speech_windows(out / run_["events"], HZ, 20 * HZ)
        assert got == items_speech_windows(rec["items"], HZ) and set(got) == {0, 1}
    assert {f["path"] for f in view["files"]} == {r[k] for r in view["runs"] for k in ("h5", "events")}
    # Built once: the same spec again is the same view; other knobs, or a directory it did not write, are refused.
    assert B.libribrain_h5(spec, out, {"run_keys": KEYS}) == view
    with pytest.raises(SystemExit, match="holds another view"):
        B.libribrain_h5(spec, out, {"run_keys": KEYS, "silence_label": "quiet"})
    (tmp_path / "other").mkdir()
    with pytest.raises(SystemExit, match="holds no view.json"):
        B.libribrain_h5(spec, tmp_path / "other", {"run_keys": KEYS})


def test_an_h5_recording_is_linked_not_copied(tmp_path, capsys):
    B = builder()
    src = speech_dataset(tmp_path / "src", h5_session="s4")
    ws = tmp_path / "ws"
    code, doc = run(capsys, "add", src, "--workspace", ws, "--modality", "meg", "--task", "speech", "--name", "talk",
                    *ABOUT)
    assert code in (0, 5), doc["lines"]
    pid = run(capsys, "protocol-new", "--workspace", ws, "--repo", REPO, "--data", "local:talk", "--held-out",
              "session", "--test", "s4", "--val", "s3")[1]["id"]
    view = B.libribrain_h5(V.view_spec(ws, pid), tmp_path / "view", {"run_keys": KEYS})
    (test_run,) = [r for r in view["runs"] if r["role"] == "test"]
    h5 = tmp_path / "view" / test_run["h5"]
    assert test_run["linked"] and h5.is_symlink() and os.path.samefile(h5, src / "raw/sub-0_ses-s4_meg.h5")
    assert not any(r["linked"] for r in view["runs"] if r["role"] != "test")


def test_what_the_builder_refuses(local, tmp_path):
    B = builder()
    ws, pid = local
    spec = V.view_spec(ws, pid)
    with pytest.raises(SystemExit, match="upstream's loader knows 2 run keys"):
        B.libribrain_h5(spec, tmp_path / "a", {"run_keys": KEYS[:2]})
    quiet = {**spec, "recordings": [{**r, "items": [i for i in r["items"] if i["label"] != "silence"]}
                                    for r in spec["recordings"]]}
    with pytest.raises(SystemExit, match="has no item labelled 'silence'"):
        B.libribrain_h5(quiet, tmp_path / "b", {"run_keys": KEYS})
    assert not (tmp_path / "b").exists() and not list(tmp_path.glob(".b.tmp-*"))  # nothing half-written is left
    with pytest.raises(SystemExit, match="builds MEG speech datasets"):
        B.libribrain_h5({**spec, "task": "words"}, tmp_path / "c", {"run_keys": KEYS})


# ----------------------------------------------------------------------------- X4b: setup, partitions, manifest
def test_the_view_spec_command_writes_the_spec(local, tmp_path, capsys):
    ws, pid = local
    out = tmp_path / "spec.json"
    code, doc = run(capsys, "view-spec", "--workspace", ws, "--protocol", pid, "--out", out)
    assert code == 0 and doc["by_role"] == {"train": 2, "val": 1, "test": 1} and doc["recordings"] == 4
    assert json.loads(out.read_text())["spec_sha256"] == doc["spec_sha256"] == V.view_spec(ws, pid)["spec_sha256"]
    code, doc = run(capsys, "view-spec", "--workspace", ws, "--protocol", "local:none@1", "--out", out)
    assert code == 1 and "no local protocol local:none@1" in doc["error"]


def base_config(tree):
    """The shape of upstream's speech base-config partitions (one dataset each), as run_libribrain.write_config
    leaves them."""
    conf = {"data_path": str(tree), "preprocessing_str": "bads+headpos+sss+notch+bp+ds", "tmin": 0.0, "tmax": 0.5,
            "standardize": True}
    return {"data": {"datasets": {
        "train": [{"libribrain_speech": {**conf, "exclude_run_keys": [["0", "11", "Sherlock1", "2"]],
                                         "exclude_tasks": ["Sherlock2"]}}],
        "val": [{"libribrain_speech": {**conf, "include_run_keys": [["0", "11", "Sherlock1", "2"]]}}],
        "test": [{"libribrain_speech": {**conf, "include_run_keys": [["0", "12", "Sherlock1", "2"]]}}]}}}


def test_the_partitions_are_the_view_run_map():
    from families.listening_meg.dev import recipe
    roles = {"train": [list(KEYS[0]), list(KEYS[1])], "val": [list(KEYS[2])], "test": [list(KEYS[3])]}
    cfg = recipe.view_partitions(base_config("/v"), roles)
    for role, part in cfg["data"]["datasets"].items():
        (conf,) = part[0].values()
        assert conf["include_run_keys"] == roles[role]
        assert not {"exclude_run_keys", "exclude_tasks", "partition"} & set(conf)
        assert (conf["tmax"], conf["preprocessing_str"]) == (0.5, "bads+headpos+sss+notch+bp+ds")
    with pytest.raises(ValueError, match="no run in role val"):
        recipe.view_partitions(base_config("/v"), {**roles, "val": []})
    by_partition = base_config("/v")   # upstream's shortcut, which it refuses beside run keys
    by_partition["data"]["datasets"]["val"][0]["libribrain_speech"]["partition"] = "validation"
    (conf,) = recipe.view_partitions(by_partition, roles)["data"]["datasets"]["val"][0].values()
    assert "partition" not in conf and conf["include_run_keys"] == roles["val"]
    two = base_config("/v")
    two["data"]["datasets"]["test"] *= 2
    with pytest.raises(ValueError, match="partition test has 2 datasets"):
        recipe.view_partitions(two, roles)


def fake_upstream(view_dir, flip=None):
    """prep.all_labels as upstream's LibriBrainSpeech would give it on the view: each partition's included runs in
    order, their windows' labels by upstream's rule (upstream_speech_windows) on the events the builder wrote."""
    def all_labels(cfg):
        labels, runs = {}, {}
        for role in ("train", "val", "test"):
            (conf,) = cfg["data"]["datasets"][role][0].values()
            runs[role] = [tuple(k) for k in conf["include_run_keys"]]
            for k in runs[role]:
                s, ses, task, r = k
                ev = (Path(view_dir) / task / "derivatives" / "events" /
                      f"sub-{s}_ses-{ses}_task-{task}_run-{r}_events.tsv")
                lab = upstream_speech_windows(ev, HZ, 20 * HZ)
                if flip == k:
                    lab[3] = 1 - lab[3]
                labels["/".join(k)] = lab
        return labels, runs
    return all_labels


@pytest.fixture
def built(local, tmp_path):
    B = builder()
    yaml = pytest.importorskip("yaml")
    from families.listening_meg.dev import recipe
    ws, pid = local
    spec = V.view_spec(ws, pid)
    view_dir = tmp_path / "view"
    view = B.libribrain_h5(spec, view_dir, {"run_keys": KEYS})
    cfg = tmp_path / "e41.yaml"
    cfg.write_text(yaml.safe_dump(recipe.view_partitions(base_config(view_dir), view["roles"])))
    return types.SimpleNamespace(B=B, spec=spec, pid=pid, view_dir=view_dir, view=view, cfg=cfg, yaml=yaml)


def test_the_manifest_builder_attests_upstreams_windows_against_the_items(built, tmp_path, monkeypatch):
    from families.listening_meg.dev import prep, windows as W
    monkeypatch.setattr(prep, "all_labels", fake_upstream(built.view_dir))
    out = tmp_path / "split.json"
    doc = built.B.manifest(built.view_dir, built.spec, built.pid, out, {"config": str(built.cfg)})
    # each run's labels end with its last silence item (18 s): 36 windows of 0.5 s
    assert doc["attest"] == {"ok": True, "runs": 4, "windows": 4 * 36, "differ": []}, doc["attest"]
    m = json.loads(out.read_text())
    assert m["protocol"] == built.pid and m["counts"]["by_role"] == {"train": 2, "val": 2, "test": 2}
    assert [u["windows"] for u in W.role_units(m, "test")] == [[0, 20], [20, 36]]
    assert [u["run"] for u in W.role_units(m, "test")] == [list(KEYS[3])] * 2
    # a window whose label is not its items' is named, and the attestation does not pass
    monkeypatch.setattr(prep, "all_labels", fake_upstream(built.view_dir, flip=KEYS[2]))
    doc = built.B.manifest(built.view_dir, built.spec, built.pid, out, {"config": str(built.cfg)})
    assert not doc["attest"]["ok"] and doc["attest"]["differ"] == [
        {"run": "0/3/Sherlock1/1", "loader_windows": 36, "item_windows": 36, "labels_differ": 1}]


def test_the_manifest_builder_refuses_a_config_that_reads_elsewhere(built, tmp_path):
    for change, msg in [({"data_path": str(tmp_path)}, "not the view"),
                        ({"preprocessing_str": "raw"}, "reads preprocessing 'raw'")]:
        cfg = built.yaml.safe_load(built.cfg.read_text())
        cfg["data"]["datasets"]["val"][0]["libribrain_speech"].update(change)
        p = tmp_path / "other.yaml"
        p.write_text(built.yaml.safe_dump(cfg))
        with pytest.raises(SystemExit, match=msg):
            built.B.manifest(built.view_dir, built.spec, built.pid, tmp_path / "m.json", {"config": str(p)})
    with pytest.raises(SystemExit, match="was built from spec"):
        built.B.manifest(built.view_dir, {**built.spec, "spec_sha256": "x"}, built.pid, tmp_path / "m.json",
                         {"config": str(built.cfg)})


def test_the_sdk_runner_runs_a_cards_builders(local, tmp_path, capsys, monkeypatch):
    builder()
    sys.path.insert(0, str(REPO / "packaging" / "sdk" / "python"))
    try:
        from synaptext_sdk import views as SV
    finally:
        sys.path.remove(str(REPO / "packaging" / "sdk" / "python"))
    ws, pid = local
    spec = tmp_path / "spec.json"
    V.write_spec(ws, pid, spec)
    code = SV.main(["build", "--builder", "families.listening_meg.dev.views:libribrain_h5", "--spec", str(spec),
                    "--out", str(tmp_path / "v"), "--knobs", json.dumps({"run_keys": KEYS})])
    doc = json.loads(capsys.readouterr().out)
    assert code == 0 and doc["ok"] and doc["sha256"] == V.S.sha256_file(tmp_path / "v" / "view.json")
    (tmp_path / "mods").mkdir()
    (tmp_path / "mods" / "x4b_fake_manifest.py").write_text(
        "import json\n"
        "def good(view, spec, protocol, out, context):\n"
        "    out.write_text('{}')\n    return {'attest': {'ok': True}, 'n': context['n']}\n"
        "def bad(view, spec, protocol, out, context):\n"
        "    out.write_text('{}')\n    return {'attest': {'ok': False, 'differ': [1]}}\n")
    monkeypatch.syspath_prepend(str(tmp_path / "mods"))
    monkeypatch.delitem(sys.modules, "x4b_fake_manifest", raising=False)
    args = ["--view", str(tmp_path / "v"), "--spec", str(spec), "--protocol", pid, "--out", str(tmp_path / "m.json")]
    assert SV.main(["manifest", "--builder", "x4b_fake_manifest:good", "--context", '{"n": 3}', *args]) == 0
    assert json.loads(capsys.readouterr().out)["manifest"]["n"] == 3
    assert SV.main(["manifest", "--builder", "x4b_fake_manifest:bad", *args]) == 1
    assert "attestation did not pass" in json.loads(capsys.readouterr().out)["error"]
    assert SV.main(["manifest", "--builder", "not a ref", *args]) == 1
    assert "is not module:function" in json.loads(capsys.readouterr().out)["error"]


def driver_R(tmp_path, monkeypatch, local_view=None):
    from families.listening_meg.dev import libribrain as D
    monkeypatch.setenv("SYNAPTEXT_ROOT", str(tmp_path / "root"))
    P = {"id": "local:talk-run@1", "manifest": str(tmp_path / "m.json"), "manifest_sha256": "a" * 64,
         "view": str(tmp_path / "view") if local_view else "libribrain"}
    if local_view:
        P.update(scope="local", view_map=str(tmp_path / "view" / "view.json"))
    R = {"seeds": [0], "knobs": {"lr": 0.0003, "epochs": 10, "batch": 256}, "code": {"src": str(tmp_path / "src")},
         "method": {"env": {"name": "listening_meg_pnpl"},
                    "data": {"view_builder": "families.listening_meg.dev.views:libribrain_h5",
                             "view_builder_version": 1,
                             "manifest_builder": "families.listening_meg.dev.views:manifest"}},
         "protocol": P}
    calls = []

    def cpu_step(R_, args, log):
        calls.append(("prep", [str(a) for a in args]))
        if args[0] == "labels":
            out = Path(args[args.index("--out") + 1])
            out.mkdir(parents=True, exist_ok=True)
            (out / "meta.json").write_text(json.dumps({"manifest_sha256": "a" * 64, "n": 1, "sha256": "b" * 64}))

    def sdk_step(R_, args, log, env):
        calls.append(("sdk", [str(a) for a in args]))
        assert str(REPO / "packaging" / "sdk" / "python") in env["PYTHONPATH"] and env["CUDA_VISIBLE_DEVICES"] == ""
        out = str(args[args.index("--out") + 1])   # the runner's document holds strings, as JSON does
        if args[0] == "build":
            return {"ok": True, "path": f"{out}/view.json", "sha256": "c" * 64}
        return {"ok": True, "path": out, "sha256": "d" * 64,
                "manifest": {"counts": {"units": 6}, "attest": {"ok": True, "runs": 4, "windows": 144}}}

    monkeypatch.setattr(D, "cpu_step", cpu_step)
    monkeypatch.setattr(D, "sdk_step", sdk_step)
    return D, R, calls


def test_prepare_passes_the_view_run_map_only_for_a_local_protocol(tmp_path, monkeypatch):
    for local_view in (False, True):
        D, R, calls = driver_R(tmp_path, monkeypatch, local_view)
        D.stage_prepare(R, tmp_path / f"raw{local_view}")
        (config,) = [a for kind, a in calls if a[0] == "config"]
        assert ("--view" in config) == local_view
        if local_view:
            assert config[config.index("--view") + 1] == R["protocol"]["view_map"]
            assert config[config.index("--tree") + 1] == R["protocol"]["view"]   # an absolute view stays itself


def test_the_setup_stage_builds_the_view_its_config_and_its_manifest(tmp_path, monkeypatch):
    D, R, calls = driver_R(tmp_path, monkeypatch, local_view=False)
    out, spec = tmp_path / "setup", tmp_path / "spec.json"
    doc = D.stage_setup(R, out, spec)
    assert [(k, a[0]) for k, a in calls] == [("sdk", "build"), ("prep", "config"), ("sdk", "manifest")]
    build, config, manifest = (a for _, a in calls)
    assert build[build.index("--builder") + 1] == R["method"]["data"]["view_builder"]
    assert config[config.index("--tree") + 1] == str(out / "view")
    assert config[config.index("--view") + 1] == str(out / "view" / "view.json")
    assert json.loads(manifest[manifest.index("--context") + 1]) == {"config": str(out / "config" / "e41.yaml")}
    assert json.loads((out / "stage.json").read_text()) == doc
    assert (doc["view_map_sha256"], doc["manifest_sha256"], doc["attest"]["ok"]) == ("c" * 64, "d" * 64, True)
    R["method"]["data"]["manifest_builder"] = None
    with pytest.raises(SystemExit, match="names no view_builder and manifest_builder"):
        D.stage_setup(R, out, spec)


def test_the_equivalence_check_passes_only_when_every_val_and_test_block_matches(tmp_path, capsys):
    from families.listening_meg import x4_equivalence as X
    from families.listening_meg.dev import windows as W
    orig = {"train": [("0", "1", "Sherlock1", "1")], "val": [("0", "11", "Sherlock1", "2")],
            "test": [("0", "12", "Sherlock1", "2")]}
    pseudo = {"train": [KEYS[0]], "val": [KEYS[1]], "test": [KEYS[2]]}
    rng = np.random.default_rng(1)
    sizes = (("train", 50), ("val", 134 * 20), ("test", 142 * 20))
    labels = {r: [int(x) for x in rng.integers(0, 2, n)] for r, n in sizes}
    ref = W.build_manifest("libribrain-speech-ses12@1", orig, {W.run_name(orig[r][0]): labels[r] for r in orig})
    view = {"runs": [{"key": list(pseudo[r][0]), "session": orig[r][0][1], "run": orig[r][0][3]} for r in orig]}

    def check(our_labels):
        ours = W.build_manifest("local:libribrain-eq@1", pseudo,
                                {W.run_name(pseudo[r][0]): our_labels[r] for r in pseudo})
        for name, doc in (("view.json", view), ("ours.json", ours), ("ref.json", ref)):
            (tmp_path / name).write_text(json.dumps(doc))
        (tmp_path / "setup.json").write_text(json.dumps({"view_map": str(tmp_path / "view.json"),
                                                         "manifest": str(tmp_path / "ours.json"),
                                                         "attest": {"ok": True}}))
        code = X.compare(tmp_path / "setup.json", tmp_path / "ref.json")
        return code, json.loads(capsys.readouterr().out.split(" ", 1)[1])

    code, doc = check(labels)
    assert code == 0 and doc["pass"] and doc["mismatches"] == 0
    assert {r: doc["roles"][r]["match"] for r in ("val", "test")} == {"val": 134, "test": 142}
    flipped = {**labels, "test": labels["test"][:45] + [1 - labels["test"][45]] + labels["test"][46:]}
    code, doc = check(flipped)
    assert code == 1 and not doc["pass"] and doc["mismatches"] == 1
    assert doc["examples"] == [{"role": "test", "run": "0/12/Sherlock1/2", "block": 2, "ours": [40, 60],
                                "reference": [40, 60], "label_sha256_equal": False}]
    code, doc = check({**labels, "val": labels["val"][:-20]})   # one val block fewer
    assert code == 1 and doc["roles"]["val"]["ours"] == 133 and doc["mismatches"] == 1
    code, doc = check({**labels, "train": labels["train"][:-1]})   # the training run is shown, not judged
    assert code == 0 and doc["roles"]["train"]["match"] == 0
