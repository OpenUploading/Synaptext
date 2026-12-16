"""View builder `libribrain-h5@1`: a local speech dataset as the tree upstream's LibriBrain loader reads (X4,
docs/design/extensibility.md §3.3 and §4.2; the dev layer's requirements).

    python -m families.listening_meg.dev.views build --spec SPEC.json --out DIR [--knobs JSON]

SPEC is `synaptext.datacard.views.view_spec` of a local protocol. It runs in the LibriBrain env (Python 3.10,
numpy, h5py, mne, frozen-pnpl), where upstream's dataset class will read what it writes:

  DIR/<task>/derivatives/serialised/sub-<s>_ses-<ses>_task-<task>_run-<r>_proc-<preprocessing>_meg.h5
      `data` (channels x samples, float32) with the `sample_frequency` attribute, as LibriBrainBase reads it. An h5
      recording (LibriBrain's own serialised file) is linked, not copied, so its bytes are the source's; npy and MNE
      formats are written (an MNE recording's MEG channels, or its data channels when it has none);
  DIR/<task>/derivatives/events/sub-<s>_ses-<ses>_task-<task>_run-<r>_events.tsv
      `kind`, `timemeg`, `duration`: one row per item in onset order. Upstream's speech labels read only the rows
      of kind `silence` (every sample is speech except inside them), so an item labelled `silence_label` (knob,
      default "silence") is written with kind silence and every other item with kind speech;
  DIR/view.json
      the view manifest: the builder, the spec's sha256, each run's upstream key, its recording and role, the files
      with their sha256, and the run keys of each role (`roles`), which the training config's partitions include.

Upstream's dataset class accepts only the run keys it knows (`pnpl...constants.RUN_KEYS`), so each recording gets
one of them as its key, in that list's order, the recordings sorted by (participant, session, run): the key is a
name for the run inside this view, and view.json maps it back. A dataset has at most as many recordings as there are
keys. The split is by run or coarser: the spec refuses a recording whose items span roles.

A view is built once, into a temporary directory that is then moved into place: a DIR with a view.json of the same
spec sha256, builder and knobs is the view, and any other DIR is refused.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

BUILDER = "libribrain-h5@1"
SCHEMA = "synaptext.view/1"
SPEC_SCHEMA = "synaptext.view_spec/1"
DEFAULTS = {"preprocessing_str": "bads+headpos+sss+notch+bp+ds", "silence_label": "silence"}
TASKS = ("speech",)
CHUNK = 1 << 20


class ViewBuildError(SystemExit):
    """A spec this builder cannot turn into a view; the message says why."""


def upstream_run_keys():
    from pnpl.datasets.libribrain2025.constants import RUN_KEYS
    return [tuple(str(x) for x in k) for k in RUN_KEYS]


def stem(key):
    s, ses, task, run = key
    return f"sub-{s}_ses-{ses}_task-{task}_run-{run}"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(CHUNK), b""):
            h.update(b)
    return h.hexdigest()


def read_signal(rec):
    """(channels x samples float32 array, sampling rate) of an npy or MNE recording."""
    import numpy as np
    if rec["format"] == "npy":
        if not rec.get("sampling_hz"):
            raise ViewBuildError(f"{rec['path']}: an npy recording needs its sampling rate")
        return np.asarray(np.load(rec["path"]), dtype=np.float32), float(rec["sampling_hz"])
    import mne
    raw = mne.io.read_raw(rec["path"], preload=True, verbose="error")
    picks = "meg" if "meg" in raw.get_channel_types() else "data"
    return raw.get_data(picks=picks).astype(np.float32), float(raw.info["sfreq"])


def write_h5(path, data, hz):
    import h5py
    with h5py.File(path, "w") as f:
        f.create_dataset("data", data=data, track_times=False)
        f.attrs["sample_frequency"] = hz


def events_tsv(items, silence):
    rows = ["kind\ttimemeg\tduration"]
    for it in items:
        if it["duration_s"] is None:
            raise ViewBuildError(f"item {it['id']} has no duration: a speech segment needs one")
        kind = "silence" if it["label"] == silence else "speech"
        rows.append(f"{kind}\t{repr(float(it['onset_s']))}\t{repr(float(it['duration_s']))}")
    return "\n".join(rows) + "\n"


def build(spec, out, knobs=None):
    """Writes the view of `spec` under `out` and returns its manifest (view.json)."""
    if spec.get("schema") != SPEC_SCHEMA:
        raise ViewBuildError(f"not a {SPEC_SCHEMA} document")
    if spec["task"] not in TASKS or spec["modality"] != "meg":
        raise ViewBuildError(f"{BUILDER} builds MEG {', '.join(TASKS)} datasets; {spec['dataset']} is "
                             f"{spec['modality']} {spec['task']}")
    k = {**DEFAULTS, **(knobs or {})}
    keys = [tuple(str(x) for x in key) for key in k.pop("run_keys", None) or upstream_run_keys()]
    recs = spec["recordings"]
    if len(recs) > len(keys):
        raise ViewBuildError(f"{len(recs)} recordings, but upstream's loader knows {len(keys)} run keys")
    final = Path(out)
    knobs_used = {"preprocessing_str": k["preprocessing_str"], "silence_label": k["silence_label"]}
    if (final / "view.json").is_file():
        old = json.loads((final / "view.json").read_text())
        if (old.get("builder"), old.get("spec_sha256"), old.get("knobs")) == (BUILDER, spec["spec_sha256"], knobs_used):
            return old
        raise ViewBuildError(f"{final} holds another view ({old.get('builder')}, spec {old.get('spec_sha256')}); "
                             "a view directory is built once")
    if final.exists():
        raise ViewBuildError(f"{final} exists and holds no view.json: not a view this builder wrote")
    out = final.with_name(f".{final.name}.tmp-{os.getpid()}")
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    try:
        view = _write(spec, out, k, keys, knobs_used)
    except BaseException:
        shutil.rmtree(out, ignore_errors=True)
        raise
    out.rename(final)
    return view


def _write(spec, out, k, keys, knobs_used):
    recs = spec["recordings"]
    runs, files, roles = [], [], {}
    for rec, key in zip(recs, keys):
        if not any(it["label"] == k["silence_label"] for it in rec["items"]):
            raise ViewBuildError(f"recording {rec['participant']}/{rec['session']}/{rec['run']} has no item "
                                 f"labelled {k['silence_label']!r}: upstream's speech labels need silence segments")
        task = key[2]
        h5 = Path(task) / "derivatives" / "serialised" / f"{stem(key)}_proc-{k['preprocessing_str']}_meg.h5"
        ev = Path(task) / "derivatives" / "events" / f"{stem(key)}_events.tsv"
        for p in (h5, ev):
            (out / p).parent.mkdir(parents=True, exist_ok=True)
        linked = rec["format"] == "h5"
        if linked:
            os.symlink(os.path.abspath(rec["path"]), out / h5)
        else:
            data, hz = read_signal(rec)
            write_h5(out / h5, data, hz)
        (out / ev).write_text(events_tsv(rec["items"], k["silence_label"]), encoding="utf-8")
        runs.append({"key": list(key), "participant": rec["participant"], "session": rec["session"],
                     "run": rec["run"], "role": rec["role"], "source": rec["path"], "linked": linked,
                     "h5": h5.as_posix(), "events": ev.as_posix(), "n_items": len(rec["items"])})
        roles.setdefault(rec["role"], []).append(list(key))
        for p in (h5, ev):
            files.append({"path": p.as_posix(), "sha256": sha256_file(out / p), "bytes": (out / p).stat().st_size})
    view = {"schema": SCHEMA, "builder": BUILDER, "spec_sha256": spec["spec_sha256"], "dataset": spec["dataset"],
            "dataset_sha256": spec["dataset_sha256"], "protocol": spec["protocol"],
            "protocol_sha256": spec["protocol_sha256"], "manifest_sha256": spec["manifest_sha256"],
            "knobs": knobs_used, "runs": runs, "roles": roles, "files": files}
    (out / "view.json").write_text(json.dumps(view, indent=1, sort_keys=True) + "\n")
    return view


def libribrain_h5(spec, out, knobs=None):
    """The card's view builder (`[data] view_builder`)."""
    return build(spec, out, knobs)


# ----------------------------------------------------------------------------- the manifest builder
def item_windows(items, sfreq, window, silence):
    """The speech labels (1 speech, 0 silence) of a run's windows as the spec's items define them: every sample is
    speech except inside an item labelled `silence`, the run's labels end with its last silence item, and a window is
    labelled by its middle sample. Samples are counted as upstream counts them from the events file (int of seconds
    x rate), so the two agree exactly when the events file holds the items."""
    import numpy as np
    sil = [(int(it["onset_s"] * sfreq), int(it["duration_s"] * sfreq)) for it in items if it["label"] == silence]
    if not sil:
        return []
    lab = np.ones(max(a + d for a, d in sil) + 1, dtype=int)
    for a, d in sil:
        lab[a:a + d] = 0
    return [int(lab[i + window // 2]) for i in range(0, len(lab) - window + 1, window)]


def attest(view_dir, view, spec, cfg, labels, runs):
    """Upstream's windows against the spec's items: each role holds the view's runs, and every run's window labels
    are the ones its items define (item_windows). {"ok", "runs", "windows", "differ": [...]}."""
    import h5py
    from families.listening_meg.dev import windows as W
    differ = []
    for role in W.ROLES:
        got = sorted(tuple(k) for k in runs.get(role, []))
        want = sorted(tuple(k) for k in view["roles"].get(role, []))
        if got != want:
            differ.append({"role": role, "loader_runs": len(got), "view_runs": len(want)})
    (conf,) = cfg["data"]["datasets"]["train"][0].values()
    recs = {(r["participant"], r["session"], r["run"]): r for r in spec["recordings"]}
    n = 0
    for run in view["runs"]:
        key = tuple(run["key"])
        with h5py.File(Path(view_dir) / run["h5"], "r") as f:
            sfreq = float(f.attrs["sample_frequency"])
        window = int((float(conf.get("tmax", 0.5)) - float(conf.get("tmin", 0.0))) * sfreq)
        want = item_windows(recs[(run["participant"], run["session"], run["run"])]["items"], sfreq, window,
                            view["knobs"]["silence_label"])
        got = labels.get(W.run_name(key))
        n += len(got or [])
        if got != want:
            differ.append({"run": W.run_name(key), "loader_windows": len(got or []), "item_windows": len(want),
                           "labels_differ": sum(a != b for a, b in zip(got or [], want))})
    return {"ok": not differ, "runs": len(view["runs"]), "windows": n, "differ": differ[:10]}


def manifest(view_dir, spec, protocol, out, context):
    """The card's manifest builder (`[data] manifest_builder`), in the LibriBrain env after the view is built:
    the split manifest of the windows upstream's own dataset class cuts from the view (dev/windows.py, as E4.1's
    manifest; dev/prep.py), on the config `context["config"]` (E4.1's, its partitions set from the view's run map by
    dev/prep.py config --view), checked against the spec's items (attest)."""
    from families.listening_meg.dev import prep, windows as W
    view = json.loads((Path(view_dir) / "view.json").read_text())
    if view.get("spec_sha256") != spec.get("spec_sha256"):
        raise ViewBuildError(f"{view_dir} was built from spec {view.get('spec_sha256')}, not this one")
    cfg = prep.load_yaml(context["config"])
    for part in ("train", "val", "test"):
        (conf,) = cfg["data"]["datasets"][part][0].values()
        if Path(conf["data_path"]).resolve() != Path(view_dir).resolve():
            raise ViewBuildError(f"{context['config']}: partition {part} reads {conf['data_path']}, not the view")
        if conf.get("preprocessing_str", DEFAULTS["preprocessing_str"]) != view["knobs"]["preprocessing_str"]:
            raise ViewBuildError(f"{context['config']}: partition {part} reads preprocessing "
                                 f"{conf.get('preprocessing_str')!r}; the view wrote "
                                 f"{view['knobs']['preprocessing_str']!r}")
    labels, runs = prep.all_labels(cfg)
    m = W.build_manifest(protocol, runs, labels)
    Path(out).write_text(json.dumps(m, indent=1) + "\n")
    return {"counts": m["counts"], "runs": {r: len(k) for r, k in runs.items()},
            "attest": attest(view_dir, view, spec, cfg, labels, runs)}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m families.listening_meg.dev.views")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--spec", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--knobs", help="JSON: preprocessing_str, silence_label")
    a = ap.parse_args(argv)
    view = build(json.loads(Path(a.spec).read_text()), a.out, json.loads(a.knobs) if a.knobs else None)
    print(json.dumps({"view": str(Path(a.out) / "view.json"), "runs": len(view["runs"]),
                      "roles": {r: len(v) for r, v in view["roles"].items()}}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
