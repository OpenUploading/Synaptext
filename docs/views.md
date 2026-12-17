# Views: a method's native files from a local dataset

<!-- description: How a view builder writes a method's own input files from your local dataset and protocol, so the authors' loader runs unchanged. -->
<!-- nav: Views: a method on your data -->

A method reads its data in its own format: the authors' loader is never changed. To run a method on a local dataset (`synaptext data add`, [data.md](data.md)) under a local protocol (`synaptext protocol new`, [protocols-local.md](protocols-local.md)), a **view builder** writes the files that loader already reads. There is one builder per method, not one per dataset. The design is in [design/extensibility.md](design/extensibility.md).

```bash
synaptext data add ~/lab/meg --modality meg --task speech --name labmeg ...
synaptext protocol new --data local:labmeg --held-out session --test s4 --val s3
synaptext dev new ~/proj --from libribrain_speech --protocol local:labmeg-session@1
synaptext dev setup ~/proj/configs/libribrain_speech_local-labmeg-session-1.toml   # builds the view, once
synaptext train … ; synaptext test … ; synaptext compare …                          # as on the bench's protocols
```

A card runs on a local protocol only when its `[data]` section (section 4) accepts the dataset's modality and task. `libribrain_speech` has one (MEG speech datasets).

## 1. The view spec

`synaptext.datacard.views.view_spec(workspace, "local:<name>@<v>")` resolves a local protocol into one JSON document for the builder, which runs in the method's env:
- the dataset and protocol ids and their sha256;
- each recording, with its absolute path, format, sampling rate, channel count, and the **role** the protocol gives it;
- each recording's items in onset order: id, onset, duration and label.

The labels stay on the machine: the spec is written into the workspace, never into the repository.

A builder that cuts its own samples from whole recordings needs each recording in one role. So the spec refuses a protocol that splits a recording's items across roles, and names it. Such a protocol is held out by sentence or trial; use run, session or participant instead.

## 2. The LibriBrain view builder: `libribrain-h5@1`

`synaptext dev setup` runs it for you (section 3). To run it by hand:

```bash
python -m families.listening_meg.dev.views build --spec SPEC.json --out <workspace>/views/libribrain_speech/<protocol>/
```

It runs in the LibriBrain env and writes the tree that the pinned LibriBrain loader's (`frozen-pnpl`) `LibriBrainSpeech` reads:

| File | What it holds |
|---|---|
| `<task>/derivatives/serialised/sub-…_proc-<preprocessing>_meg.h5` | `data` (channels × samples, float32) and the `sample_frequency` attribute. An `h5` recording (LibriBrain's own serialised file) is linked, so its bytes are the source's. `npy` and MNE recordings are written (an MNE recording's MEG channels). |
| `<task>/derivatives/events/sub-…_events.tsv` | `kind`, `timemeg`, `duration`, one row per item. Upstream's speech labels read only the `silence` rows: every sample is speech except inside them. An item labelled `silence` (knob `silence_label`) gets kind `silence`, every other item `speech`. |
| `view.json` | The builder, the spec's sha256, each run's upstream key with its recording and role, the files with their sha256, and the run keys of each role. |

- **Run keys.** Upstream's loader accepts only the run keys it knows (`RUN_KEYS` in frozen-pnpl's constants). Each recording gets one of them as its name inside the view, in that list's order, and `view.json` maps it back. A dataset has at most as many recordings as there are keys.
- **Built once.** A view is written into a temporary directory and moved into place. The same spec, builder and knobs again return the existing view; anything else in that directory is refused.
- **What it accepts.** MEG speech datasets, held out by run or coarser. Each recording needs at least one silence item.
- **Equivalence.** LibriBrain's Sherlock1 sessions 1, 11 and 12 were added through `synaptext data add`, given a local protocol (val session 11, test session 12), and built into this view by `synaptext dev setup`. The view gives the same windows and labels, block by block, as the manifest of `libribrain-speech-ses12@1`, the bench's own protocol for LibriBrain speech detection on those sessions:

  | Role | Blocks that match (windows and label sha256) |
  |---|---|
  | val | 134 of 134 |
  | test | 142 of 142 |
  | train | 1 of 1 |

  There was no mismatch, and the view's own check covered 7,696 windows (CPU only, about 12 minutes). The comparison is [`families/listening_meg/x4_equivalence.py`](../families/listening_meg/x4_equivalence.py), run by the pipeline [`pipeline/pipelines/x4_equivalence.toml`](../pipeline/pipelines/x4_equivalence.toml).

## 3. `synaptext dev setup`

It builds the card's view of the config's local protocol, once per method, protocol and builder version, under `<workspace>/views/<method>/<protocol>/v<builder version>/`:

1. **The spec.** `python -m synaptext.datacard view-spec` writes `spec.json` (section 1), in the core env.
2. **The driver's `setup` stage**, in the method's env. Like `prepare`, it runs as a CPU job because it only builds files: it fits no model, and every model fit stays on a gated GPU (`synaptext train`, `synaptext test`). For `libribrain_speech`:
   - the view builder writes `view/` (`python -m synaptext_sdk.views build`);
   - `dev/prep.py config --view` writes the LibriBrain speech-detection experiment's config on the view, with each partition holding exactly the run keys of its role in `view.json`;
   - the manifest builder writes `split_manifest.json` (`python -m synaptext_sdk.views manifest`). These are the windows upstream's own dataset class cuts from the view, in that experiment's manifest format (one unit per training run, blocks of 20 windows in val and test).
3. **The attestation.** The manifest builder checks the native loader's items against the protocol's. Each role holds the view's runs, and every window's label is the one the spec's items define: speech, except where the window's middle sample falls inside a silence item. A run that differs is named, and nothing is set up.
4. **`setup.json`.** `synaptext dev setup` writes it last. It names the protocol's sha256, the builders and their version, and the view map and manifest with their sha256.

Before every `dev check`, `train` and `test`, resolution checks `setup.json` against the protocol, the card and the files. It then gives the driver the view (`protocol.view`, an absolute path), its run map (`protocol.view_map`) and the manifest (`protocol.manifest`), so the driver's stages run unchanged. A config whose view is missing or stale has a problem that names `synaptext dev setup`.

The anchor key of a local protocol also covers the manifest and the view map, so anchors on two different views are never compared. Records of local runs carry `protocol_scope = "local"`, the dataset's sha256 and the view map's sha256.

The builders are named by the card and run by the SDK's runner (`synaptext_sdk.views`, standard library only), which the driver starts with its env's interpreter and path:

| Builder | Signature | Returns |
|---|---|---|
| view builder | `fn(spec, out, knobs) -> view` | the `view.json` document it wrote into `out` |
| manifest builder | `fn(view_dir, spec, protocol, out, context) -> dict` | a summary with `attest` {`ok`, …}; it wrote the manifest to `out` |

## 4. The card's `[data]`

```toml
[data]
accepts = [{ modality = "meg", task = "speech" }]
view_builder = "families.listening_meg.dev.views:libribrain_h5"   # module:function, run in the method env
view_builder_version = 1
manifest_builder = "families.listening_meg.dev.views:manifest"  # the split manifest from the view (section 3)
needs = { channels = 306, sampling_hz = 250 }                       # free-form, read by the driver
```

It is optional: a card without it runs on the protocols it allows, as before. `synaptext check` checks it: known modalities and tasks, `module:function` names, and a version of at least 1. `synaptext zoo show` prints it. `synaptext dev new --protocol local:…` refuses a card whose `accepts` does not name the dataset's modality and task. A driver that runs local protocols also needs `manifest_builder`. `libribrain_speech` has the block above, without `needs`.
