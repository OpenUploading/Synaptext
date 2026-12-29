# Run specification: family `listening_meg` (perceived speech decoding, non-invasive MEG/EEG)

Written 2026-12-03. Nothing was trained and no dataset was downloaded. Facts come from reading upstream code (local clones), HEAD/API requests, and paper pages.
Marks: **[V]** verified directly (code, HTTP/API response), **[V-paper]** read from a paper rendering by a summarising fetch tool and not checked against the PDF, **[U]** unverified or an estimate.

Two sub-tracks:
- **A** segment retrieval, Defossez et al. 2023, plus d'Ascoli et al. 2025 word retrieval.
- **B** LibriBrain: PNPL 2025 baselines plus the word-retrieval benchmark of Jayalath & Parker Jones 2026 (MEG-XL). The survey's "word-retrieval benchmark of Jayalath & Parker Jones 2026" is MEG-XL (arXiv 2602.02494, bibkey `jayalath2026megxl`) [V: survey refs.bib].

---------------------------------------------------------------------------------------------------

## Requirements

System packages for this family's setup (families/SETUP.md, "System packages"), once per machine:

```bash
sudo apt-get install git curl coreutils findutils
```

Also uv and the `synaptext` CLI. `bash families/listening_meg/setup.sh need <experiment>` lists anything still missing.

## 1. Datasets

| Dataset | Used by | Source and accession | Size | Registration / DUA | Non-interactive download |
|---|---|---|---|---|---|
| Gwilliams MEG-MASC (208-ch MEG, listening) | A | OSF projects `ag3kj`, `h2tzn`, `u5327` (titles MASC-MEG, Part 2, Part 3; all public) [V]. License CC0 per OSF (U) | ag3kj 45.6 GB (573 files), h2tzn 44.3 GB (500), u5327 17.3 GB (192); **about 107 GB total** [V, OSF API sums] | None [V] | `pip install osfclient; for p in ag3kj h2tzn u5327; do osf -p $p clone ./data/gwilliams2022/download/$p; done`. The brainmagick loader also does this itself (`bm/studies/download.py::download_osf`, files land under `download/`) and writes a success marker. Do not launch parallel jobs on the first access (upstream README). [V code; osf CLI command U] |
| Broderick 2019 EEG (128-ch, 19 subj, 19.2 h) | A | Dryad `doi:10.5061/dryad.070jc`, CC0 [V]. Audio stimuli are not in Dryad: brainmagick fetches `https://ai.honu.io/papers/brainmagick/private.zip` (reachable, 401,827,146 bytes [V]) | Dryad 14.84 GB [V] | None for the data, but **the Dryad API zip URL in brainmagick returns HTTP 401 today** [V]. Dryad now wants an API token or a browser download | No working unauthenticated command verified. Options: (a) registered Dryad API token, `curl -L -H "Authorization: Bearer $DRYAD_TOKEN" -o dryad.zip "https://datadryad.org/api/v2/datasets/doi%3A10.5061%2Fdryad.070jc/download"` [U]; (b) place the zip by hand where `bm/studies/broderick2019.py` expects `doi_10.5061_dryad.070jc__v3.zip`. Audio: `curl -L -O https://ai.honu.io/papers/brainmagick/private.zip` [V reachable]. Also needs `python -m spacy download en_core_web_md` [V README] |
| Brennan & Hale 2019 EEG (60-ch, 33 subj in brainmagick, 6.7 h) | A | Deep Blue Data (U. Michigan), DOI 10.7302/Z29C6VNH (resolves to `deepblue.lib.umich.edu/data/concern/generic_works/bg257f92t`); brainmagick downloads 56 file IDs from `https://deepblue.lib.umich.edu/data/downloads/<id>` [V code] | about 7 h of EEG; exact bytes U | None stated, but **Deep Blue answers curl with a Cloudflare "Just a moment" challenge (HTTP 403) from my machine** [V]. The server may or may not hit it | brainmagick's own urllib downloader will likely fail if the challenge applies there [U]. Fallback: NEMAR BIDS copy `nemar.org/dataset/nm000180` (DOI 10.82901/nemar.nm000180, page reachable [V]), but brainmagick reads Deep Blue `.mat` files, so a loader adapter is required and results would not be strictly comparable [U]. Test from the server before committing to this dataset |
| Schoffelen MOUS (273-ch CTF MEG, 96 subj, 80.9 h; brainmagick study `audio_mous`) | A | Donders Repository `DSC_3011020.09_236_v1`, WebDAV `https://webdav.data.ru.nl/dccn/DSC_3011020.09_236_v1/` | not measured; pnpl docs say about 2 GB raw CTF per task per subject [V, pnpl docs] | **Requires registration and an approved data-sharing agreement** [V: brainmagick README, pnpl docs `schoffelen2019.md`] | brainmagick's `download_donders` prompts for user and password via `input()`, so it is not non-interactive [V]. Non-interactive form: `wget -r -nH -np --cut-dirs=1 -R "index.html*" -e robots=off --user=$RADBOUD_USERNAME --password=$RADBOUD_PASSWORD -P ./data/schoffelen2019 https://webdav.data.ru.nl/dccn/DSC_3011020.09_236_v1/` (adapted from upstream code, U). pnpl reads the same two env vars. An unauthenticated GET returns 200 for the directory, so HTTP status does not prove open access [V] |
| LibriBrain 2025 (306-ch MEG, 1 listener "sub-0", Sherlock Holmes, 52.32 h, 93 sessions) | B | HF dataset `pnpl/LibriBrain` (cc-by-nc-4.0, not gated, DOI 10.57967/hf/9473) [V]. Repo sha `5a7c332b34fc7be329c4df3e527a41f67bfd878f`, last modified 2026-09-11 [V]. Folders `Sherlock1`..`Sherlock7` + `metadata/` | Whole repo 552.2 GB (raw `.fif` about 432 GB). **Serialised H5 derivatives, the part our runs need, total about 59.5 GB** (S1 4.52, S2 5.13, S3 12.42, S4 10.08, S5 7.06, S6 13.37, S7 6.94 GB) [V, HF API with blobs=true] | None; CC BY-NC (non-commercial) | `pip install -U huggingface_hub; HF_ENDPOINT=https://hf-mirror.com huggingface-cli download pnpl/LibriBrain --repo-type dataset --revision 5a7c332b34fc7be329c4df3e527a41f67bfd878f --include "*/derivatives/serialised/*" "*/derivatives/events/*" "metadata/*" "*/*_events.tsv" --local-dir ./data/LibriBrain` (flags U; both huggingface.co and hf-mirror.com resolve a file here [V]) |
| LibriBrain100 extension | not used | HF `pnpl/LibriBrain2` (1,719 files, modified 2026-09-11) [V] | not measured | none | Out of scope: MEG-XL Table 1 uses the original 52 h release (survey notes agree) |
| LittlePrince MEG (French, listening), d'Ascoli's new corpus | optional A2 | OpenNeuro `ds007523`, "LPP MEG Listen", v1.0.1, CC0 [V] | not measured | none | `aws s3 sync --no-sign-request s3://openneuro.org/ds007523 ./data/ds007523` (path pattern verified for another ds, U for this one) |

### Our LibriBrain tree (E4.0, done 2026-12-04)
`$SYNAPTEXT_DATA/libribrain` is ours; nothing is ever written into the other project's copy.
- **Check (`check_libribrain.py`)**: the copy's data root is `/data/libribrain-word-20261110/raw_data`. All 91 sub-0 H5 files of `pnpl/LibriBrain@5a7c332` (59,518,172,928 B) match on size and sha256, and all 91 events TSVs (215,888,535 B) match their git blob sha1. The 4 `metadata/` files were missing. (The release has 91 sub-0 runs, not the 93 sessions the paper's summary mentions.)
- **Build (`build_libribrain_tree.py`)**: 182 absolute symlinks to the verified files; the 4 metadata files (`channels.tsv`, `sensor_xyz.json`, `neo/ct_sparse.fif`, `neo/sss_cal.dat`; 113,094 B) downloaded from HF at the pinned revision and checked against their git blob sha1; `serialized/SherlockN -> ../SherlockN` for the MEG-XL loader. Report: `$SYNAPTEXT_DATA/libribrain_tree.tsv`.
- **Manifest**: `synaptext fetch libribrain --verify-only` gives 186/186 ok (91 sha256-hashed; 95 non-LFS files are size-only for bench, and were blob-sha1 checked by the two scripts above).
- **Read-only hazard [V code]**: frozen-pnpl's `LibriBrainBase._calculate_standardization_params` opens each H5 `"r+"` and writes `channel_means`/`channel_stds` attributes when they are absent, and 0 of the 91 files have them. Run unpatched, E4.1/E4.2 would write into the other project's files (we are root, so nothing would stop it). `patches/frozen_pnpl_readonly_stats.diff` caches the same float32 values under `$SYNAPTEXT_DATA/libribrain/.pnpl_channel_stats/` instead. Two guards back the patch: `hpo_launch.py` starts `hpo.py` with `h5py.File` refusing every mode but `"r"` (tested on a fixture: the patched clone passes, the pristine clone is stopped at its `"r+"` open), and `run_libribrain.py` compares size and mtime of every link target before and after each run (`readonly_guard` in the record). `check_copy_untouched.py` checks all 91 source files for the statistics attributes, size, mtime and, with `--hash`, sha256 against the E4.0 manifest.

### MEG-MASC download (E4.4, started 2026-12-04)
- OSF API listing [V]: ag3kj 573 files / 45.62 GB, h2tzn 500 / 44.29 GB, u5327 192 / 17.33 GB; **1,265 files, 107.24 GB**, every file with md5 and sha256. 196 KIT `.con` files of 185 MB to 1.0 GB hold almost all the bytes. No path occurs in two projects.
- From the retired shared server each connection got about 15-22 KiB/s (the OSF link redirects to an Oracle Cloud object URL signed for about 60 s), and that URL answers HTTP Range with 206 [V]. One stream per file would leave single 1 GB files at about 15 h each, so `fetch_megmasc.py` splits files into 16 MiB ranges over 16 streams, in file order. It verifies md5 and sha256 per file, keeps a 150 GiB floor, and writes brainmagick's per-project success markers (`download/ag3kj`, ...) only when that project is fully verified. Measured 280-350 KiB/s in the first 30 min, about 4 days for the whole set.
- Layout: `$SYNAPTEXT_DATA/gwilliams2022/download/` is the merged BIDS tree that `bm/studies/gwilliams2022.py` reads (it calls `download_osf` for each project, which returns at once when the marker exists). `pipeline/datasets/gwilliams2022.toml` lists the same files for `synaptext fetch --verify-only`.

### Brennan 2019 from NEMAR nm000180 (E4.6; written 2026-12-10, before any run)

Deep Blue answers scripted downloads with a Cloudflare challenge from the Mac, the shared GPU server and Azure alike,
so E4.6 reads NEMAR nm000180 (CC-BY-4.0, DOI 10.82901/nemar.nm000180) instead. `pipeline/datasets/brennan2019.toml` lists 152
files (2.89 GB), each with its size and sha256, and `synaptext fetch brennan2019` checks them. It was written by
`brennan_manifest.py` from a clone of nm000180 at e37db55 (git-annex keys carry each annexed file's size and sha256) and
the Deep Blue v1 and v2 pages as the Internet Archive kept them. `brennan_nemar_provenance.tsv` compares every file with
Deep Blue's listings. What NEMAR's files are [V: NEMAR's `code/convert_brennan2019.py`, the pybv header of sub-001, the
archived listings and file-set pages]:

- **EEG**: NEMAR converted Deep Blue v1's FieldTrip `S<n>.mat` (the files brainmagick's `_read_eeg` reads) to BrainVision
  with mne_bids / pybv 0.7.6: float32 in 0.1 uV, the 62 channels in brainmagick's order and names, 500 Hz, a zero
  `AUD` channel where the `.mat` had 61 channels (brainmagick adds a zero `Aux5`). So the samples are v1's up to float32
  rounding (relative 6e-8), but they cannot be compared with v1's `.mat` here. 29 of the 31 `.eeg` files have the size
  of Deep Blue v2's own `.eeg` of the same recording; S05 and S38 do not (see the stated deviations). Deep Blue v2's
  SHA1 survives for S12, S13, S21 and S43; `check_brennan.py` compares them after the download, with the header, the
  sample count and the proc word samples of every recording.
- **proc/S\*.mat** (42): re-hosted from v2's proc.zip, so they are Deep Blue v2's copies. 41 were saved by MATLAB on
  2018-11-20, before the v1 deposit; S02 on 2023-05-11 (v2's "corrected prePROCessing information for S02"), which
  brainmagick excludes. Deep Blue lists no per-file checksum in either version, and the zips differ in size (v1's
  proc.zip 2.8 MB, v2's 2.54 MB). The paper used v1's, so E4.6 also fetches **Deep Blue v1's proc.zip** from the
  GitHub copy that holds the CSV (SeanNobel/speech-decoding@1a4c61d `data/Brennan2018/proc.zip`, committed before v2
  existed; 2,938,735 bytes, which Deep Blue rounds to v1's listed 2.8 MB) into `deepblue/proc.zip` (added
  in review). `check_brennan.py` compares each recording's proc file with its member: equal bytes, or else equal
  in what brainmagick's `_read_meta` uses (`trl`, `tot_trials`, `tot_chans`, `varnames`, loaded as it loads them;
  `impedence.bads` and `rejections.badchans`, which it reads into a list it never uses, are compared and reported
  only). A recording whose file differs, or that v1's zip lacks, is excluded with its reasons. The check records the
  zip's sha256 and git blob SHA-1, and the record refuses a zip whose blob is not GitHub's `af9657d5…` at that commit,
  so the sha256 pinned in the dataset TOML is the file at 1a4c61d. Record: `data_check.proc_v1`.
- **12 wav files**: re-hosted from audio.zip (48.4 MB in both versions). Not checkable per file.
- **AliceChapterOne-EEG.csv: NEMAR's copy is not Deep Blue's.** It is byte for byte the authors' later GitHub copy
  (cnllab/alice-eeg-shared `preprocessing/`, 247,604 bytes). That copy adds a Trigger column, rounds the times (by at most
  2e-13 s) and spells row 509's word "TRUE" for Deep Blue's "true", which would change that sentence's text in
  brainmagick's events. E4.6 reads Deep Blue's own file instead: a copy committed to GitHub
  (SeanNobel/speech-decoding@1a4c61d, `data/Brennan2018/`) on 2022-09-06, before v2 existed. Its SHA1 (8b81752f) equals
  the checksum Deep Blue v2 lists, and its size equals both versions' listings (278 KB), so v1 and v2 hold the same file.
- **Patches**: `patches/series` gives brainmagick's patches in order, `brainmagick_emulate_gpus.diff`,
  `brainmagick_02_brennan_nemar.diff`, then `brainmagick_03_e45_controls.diff` (E4.5's two controls, off by default;
  section 4). Setup applies them to the worktree in that order (`patch_series.sh`), and
  `setup.sh env E4.6 --check` checks the worktree against the pinned commit plus that series.
  An env whose clone got one patch only (as the retired shared server's setup script built E4.4's) holds `brainmagick_emulate_gpus.diff` only.
  So each seed probes, at every training start (a resumed one too, which may run on another worktree), the patches
  the worktree holds (each patch whose reverse applies there; `held_patches.jsonl` in its folder), and writes them into
  its `train.json` as `held_patches` only when every start found the same (none when a probe failed, the starts
  disagree, or a resumed seed's earlier start left no probe). The record
  lists those of its seeds, never the worktree the aggregate finds later; seeds that disagree are refused.
  E4.6 refuses to start unless the worktree holds the whole series, and its aggregate refuses seeds that did not
  train on it.
  E4.4 and E4.6 share that worktree: E4.4 reads every file as before patch 02. Two
  tests show it. `test_patch_02_runs_nothing_at_import_and_imports_nothing` (every pytest run) checks that the patch
  changes `bm/studies/brennan2019.py` only, adds two function definitions and nothing else at module level (brainmagick
  imports every study module, E4.4 included), and adds no import. `test_e44_reads_every_file_as_before_patch_02` (on
  the pinned clone; the E4.6 smoke runs it, `pipeline/pipelines/brennan_smoke.toml`) builds the pinned commit plus
  emulate_gpus, the tree E4.4 ran on, and plus the whole series: they differ in `bm/studies/brennan2019.py` only, and
  `bm/studies/gwilliams2022.py` is byte-identical in the pinned commit and both trees.
  Patch 02 touches `bm/studies/brennan2019.py` only:
  - `_read_eeg` passes a `.vhdr` to the new `_read_eeg_brainvision`, which builds the same RawArray as for a `.mat`
    (62 channels in the same order and types, volts, easycap-M10; brainmagick keeps the 60 EEG channels);
  - `_load_raw` takes NEMAR's file when `S<n>.mat` is absent;
  - `iter` skips a recording that has neither.
  Unit tests: `tests/test_listening_meg_brennan.py`, `tests/test_listening_meg_patch_series.py`.
- **Setup**: `setup.sh env E4.6` is E4.4's env (one env, one marker); `setup.sh data brennan2019`
  is `synaptext fetch brennan2019`, behind `SYNAPTEXT_YES=1`.
- **Layout** (`setup.sh prepare E4.6`): `check_brennan.py` writes `<root>/check.json` and `<root>/used.txt`.
  `check.json`'s `excluded` lists every recording of brainmagick's study left out, each with its reason; the record
  copies it as `excluded_recordings`. brainmagick's `download/` folder then gets:
  - `proc/` and `audio/` links and Deep Blue's CSV;
  - `nm000180/sub-<nnn>` links for exactly the recordings in `used.txt`;
  - `_prepare`'s two marker files.

  So `_prepare` never contacts Deep Blue, and `iter` skips every recording left out; the patch holds no exclusion
  logic. A recording that fails the check stops the step (exit 1). Run again, the step returns at once; `--check`
  compares its marker (scripts, manifest, `check.json`, `used.txt`) and the links with `used.txt`.
- **Recording count**: the record counts the recordings brainmagick would load (a header behind the
  link, as patch 02's `_nemar_vhdr` finds it), not the links, and refuses a layout that disagrees with `check.json`.
  Each seed also reads the line patch 02's `iter` prints in its log (the recordings it leaves out, and how many it
  loads) and stops unless it matches `check.json`; it writes the count, the recordings left out and `check.json`'s
  sha256 into `train.json`. The aggregate requires, for every seed, the record's count, the same recordings left out
  and the same `check.json`, and the record carries each seed's (`data_check.brainmagick_loaded`,
  `data_check.check_json_sha256`).
- **wav2vec 2.0 revision**: brainmagick loads `facebook/wav2vec2-large-xlsr-53` with
  `from_pretrained` offline from `$SYNAPTEXT_ROOT/cache/hf`, so the revision is the commit the cache's `refs/main` names.
  Each seed writes it into `train.json` when it trains (an E4.6 seed stops before training when there is none), and
  the record names the seeds' common one (`wav2vec2`); seeds that loaded different revisions are refused. The prepare
  stage records the revision it computed the cached features with in `PREPARED.json`, and E4.6's training refuses
  another one.
- **Not checkable here**: the EEG samples against v1's `.mat`, and the wav bytes against Deep Blue.

#### Stated deviations of E4.6 (each is in the record)

1. **Source: NEMAR nm000180 @ e37db55, not Deep Blue.** Deep Blue answers scripted downloads with a Cloudflare
   challenge. NEMAR's provenance is above: the EEG is converted from Deep Blue v1's FieldTrip files; proc and wavs are
   re-hosted from v2's zips. Record: `dataset`, `deviations`.
2. **31 of brainmagick's 33 recordings.** NEMAR has no S04 or S16; Deep Blue lists both, and their v2 BrainVision files
   would need a Deep Blue or Globus download. The paper's
   5.2 +/- 0.8 top-1 and 25.7 +/- 2.9 top-10 among 190 test segments (arXiv 2208.12266v2 Table A.1 and Table 2, read in
   the LaTeX source) are compared with what E4.6 has. Record: `n_recordings` (`used`, `of` 33, `missing_on_nemar`,
   `excluded_by_check`), `recordings`, `excluded_recordings` (each with its reason).
3. **S05 and S38: NEMAR's `.eeg` is longer than Deep Blue v2's listed `.eeg`** (88.2 vs 86.8 MB, 86.1 vs 84.7 MB). NEMAR's
   EEG is converted from v1's `.mat`. brainmagick takes the word samples from `proc/S<n>.mat`, which on NEMAR are Deep
   Blue v2's copies, compared with v1's (above, and deviation 7). So `check_brennan.py` keeps such a recording only if
   all of these hold:
   - its header passes;
   - every word's stop sample lies inside the recording;
   - its tail after the last word lies within the tails of the recordings whose size equals v2's that E4.6 keeps: no
     header, samples or proc problem, and a proc file equal to v1's in what brainmagick reads (the
     check records how many, `size_matched_n`: all 29 on the real files, smoke `nice_energy_8xsrrx6dkh`);
   - any header sample count the proc struct carries equals the recording's.

   Otherwise it goes into `exclude`, E4.6 runs without it, and the record names it. Before the download, from
   git-tracked files only (events.tsv onsets and the annex sizes):
   - S05's recording ends 5.36 s after its last word onset and S38's 4.18 s after. The 29 size-matched recordings
     range from 3.33 to 10.08 s.
   - Against v2's listed sizes, S05's last word would lie about 6 s past the end of the recording and S38's about
     8 s past.

   So v2's listed `.eeg` size, not NEMAR's `.eeg`, is what disagrees with the proc word samples. Record:
   `data_check.v2_size_differs`.
4. **AliceChapterOne-EEG.csv from Deep Blue, not NEMAR** (above; SHA1 8b81752f as Deep Blue v2 lists it). Record:
   `deviations`.
5. **brainmagick reads BrainVision through patch 02** instead of the FieldTrip `.mat`. It builds the same Raw. Record:
   `patches`.
6. **Two GPUs emulated on one** (`optim.emulate_gpus=2`), as in E4.4 (A1 below). Record: `config`, `deviations`.
7. **proc files: Deep Blue v2's copies, checked against v1's**. NEMAR re-hosts v2's
   proc.zip; the paper used v1's. Each proc file is compared with Deep Blue v1's (above), and a recording whose file
   differs from v1's in what brainmagick reads is excluded. On the real files (smoke `nice_energy_8xsrrx6dkh`, bench
   2cda844, 2026-12-10), v1's proc.zip is the file at SeanNobel/speech-decoding@1a4c61d (git blob af9657d5, sha256
   03ce981edb57), and the proc files of all 31 recordings E4.6 uses are byte-identical to their v1 members, so none
   is excluded for it. Record: `data_check.proc_v1`, `excluded_recordings`, `deviations`.

#### Re-evaluation of E4.6's saved models

*Since then:* the input controls ran with the recovered order, and their record is
`results/listening_meg/brainmagick_brennan_input_controls/20261214T054254Z-input-controls.json`. The text below is the
state before that run.

The saved models of record `20261210T230736Z-all`, evaluated again on their real test input on another node (job
`frosty_yam_7fy8hl4d1p`), give lower values than the record on all three seeds, on the same 5885 test samples
and 190 candidates. Top-1 re-evaluated vs recorded: 0.0455 vs 0.0573 (seed 2036), 0.0350 vs 0.0425 (2037), 0.0387 vs
0.0445 (2038). Each is outside the input controls' 0.002 gate, so E4.6 has no input controls. The cause:
brainmagick lists Brennan's recordings in the node's directory order, and the checkpoint's per-recording scalers are
keyed by that order.

Confirmed on a node (job `loving_ocean_7r4r7qj3c8`, main 88fad35). The training order was recovered from each seed's
checkpoint with a unique one-to-one match: the second-nearest scaler was at least 2.39 times as far as the nearest.
All three seeds gave the same order. With the evaluation mapped to that order, the real input gives, re-evaluated vs
recorded:

| seed | top-1 | top-5 | top-10 | gate (0.002) |
|---|---|---|---|---|
| 2036 | 0.0574 vs 0.0573 | — | 0.2753 vs 0.2743 | within |
| 2037 | 0.0421 vs 0.0425 | — | 0.2297 vs 0.2289 | within |
| 2038 | 0.0442 vs 0.0445 | 0.1473 vs 0.1463 | 0.2284 vs 0.2309 | outside on top-10 (−0.0025) |

The top-1 gap goes from 0.006–0.012 to at most 0.0004. Seed 2038 is still 0.0025 outside on top-10, so the run
stopped before the record and E4.6 still has no input controls. Seeds 2036 and 2037 ran their controls. Their numbers
come from the job log only (no record): noise, zero and time-shuffled top-10 were 0.046–0.053, and chance is
10/190 = 0.053.

Whether evaluation alone varies by this much is checked next, with nothing changed. Upstream's evaluation
(`scripts/run_eval_probs.py` @1aa77d2) has no randomness of its own:
- the test loader is not shuffled (`shuffle_test_data=False`);
- the candidates are every test segment, not a sample;
- it sets no seed and no cudnn flag, so cudnn keeps torch's defaults (`benchmark` and `deterministic` off).

The random draws in `bm/norm.py` happen in the scalers' fit, at training time.

`run_input_controls.py repeat` (`pipeline/pipelines/input_controls_e46_repeat.toml`, step-script argument `repeat`)
evaluates the real input of seeds 2038 and 2036 twice each, in order on one card, with the order recovered. It
reports every metric's run-to-run difference. If evaluation alone varies by 0.002 or more, the gate is reconsidered
in a PR (protocol §4), which says it was proposed after seed 2038's result; the controls then need a new job under
the new gate. If it is stable, the gate stays and the remaining gap stays open.

What the bench does about it:
- *Recovery* (`bm_launch.py recording-order`, E4.6's input controls, `pipeline/pipelines/input_controls_e46.toml`):
  for each seed, the per-recording scalers are fitted again on the evaluating node (upstream's `Solver._fit_scaler`,
  same cache) and each is matched to the checkpoint's nearest one. The distance is the mean over channels of the
  center difference divided by the checkpoint's scale, plus the mean absolute log ratio of the scales. The match is
  used only when it is one to one and every recording's nearest scaler is at most half as far as the next one;
  otherwise the seed stops before any evaluation and the refusal states what the match found. Every evaluation then
  maps the recording index to the training order before ScaleReject and back after it. The real-input gate is
  unchanged. The controls record holds, per seed, both orders, the match distances and the checkpoint's sha256.
- *From now on*: every brainmagick training and evaluation logs the order in which it numbered the recordings
  (`bm_launch.py`, `recording_order.<cmd>.json` in the run's dora folder). `run_brainmagick.py` copies it into each
  seed's `train.json` and `result.json` and into the record (`recording_order`, with `same` saying whether training
  and evaluation agreed). Upstream's order itself is not changed.

### Release / file check for the existing 134 GB copy `/data/libribrain-word-20261110`
134 GB does not equal the 59.5 GB serialised set or any single Sherlock raw subset, so the contents are unknown to me [U]. Our runs need:
1. HF `pnpl/LibriBrain` (the original 52 h release, not LibriBrain2), all 93 runs of `sub-0`, files `SherlockN/derivatives/serialised/sub-0_ses-<S>_task-SherlockN_run-<R>_proc-bads+headpos+sss+notch+bp+ds_meg.h5` (250 Hz, 306 ch) [V names from HF listing].
2. `SherlockN/derivatives/events/sub-0_ses-<S>_task-SherlockN_run-<R>_events.tsv` (word, phoneme and sentence rows) [V].
3. `metadata/` (`channels.tsv`, `sensor_xyz.json`, `neo/*`) [V]. MEG-XL needs sensor positions (`sensor_xyz`).
4. Expected sizes and sha256 come from `https://huggingface.co/api/datasets/pnpl/LibriBrain?blobs=true` (each sibling has `lfs.sha256` and `size`). Diff the copy against the listing at the pinned sha above. If the copy was built from a different revision, record the mismatch rather than assuming equivalence.
5. Layout trap [V code, not run]: MEG-XL's loader (`brainstorm/data/libribrain_dataset.py`) looks for `<root>/serialized/<Task>/derivatives/serialised/*.h5`, whereas the HF layout is `<root>/<Task>/derivatives/serialised`. Make `<root>/serialized/SherlockN` symlinks to `../SherlockN`, or check how the 134 GB copy is laid out. The loader that the pnpl package uses expects the HF layout.
6. The MEG-XL LibriBrain config lists `all_sessions: ses-1..ses-10` with `tasks: null`. If that filter applies across tasks it would drop Sherlock1 ses-11/12 and the ses-11..15 files of Sherlock5-7, so effective hours may be below 52 h. **Check before claiming the survey setup** [U, inferred from the YAML].

---------------------------------------------------------------------------------------------------

## 2. Methods

### A1. brainmagick (Defossez et al. 2023, NMI)
- Repo `github.com/facebookresearch/brainmagick`, HEAD `1aa77d2dbd801b4901aeadfd8606d26a89ee7e3e` (2024-03-12, "Delete .circleci directory"; the repo was last touched then) [V]. License CC-BY-NC 4.0 [V].
- Environment [V README]: Ubuntu 20.04 tested, `conda create -n bm python=3.8`, `conda install pytorch torchaudio cudatoolkit=11.3 -c pytorch`, `pip install -r requirements.txt && pip install -e .`. Python 3.9+ is "not supported because of an unmaintained dependency" (requirements header).
- Pins [V requirements.txt]: `spacy<2.4.0`, `torch>=1.5`, `torchaudio>=0.7.0`, `mne>=0.24.1`, `hydra-core>=1.1`, plus unpinned `dora-search`, `flashy`, `transformers>=4.15.0`, `mne_bids`, `osfclient`, `autoreject`, `numba`, `pandas`. **Only lower bounds exist for torch and mne, so a fresh install will pull the newest versions that still support py3.8.** Freeze a lockfile at first success (`pip freeze > families/listening_meg/lock_brainmagick.txt`). A100 (sm_80) works with torch 1.12 + cu113 or cu116 [U, not tested]. Hydra 1.1 with a recent OmegaConf is a known breakage point [U].
- Train: `dora run 'dset.selections=[gwilliams2022]' seed=2036` (config `bm/conf/config.yaml`, model `clip_conv` = SimpleConv, loss `clip`, 200 epochs x 1,200 updates, batch 256, lr 3e-4, early stop patience 10) [V code]. Paper used 2 GPUs, with CLIP negatives taken inside each GPU's half-batch: "The number of GPUs matter a lot" (README). We emulate the 2 GPUs on one card (see "Our E4.4 run design" below). Paper recipe grid: `bm/grids/nmi/main_table.py` (seeds 2036/37/38; MOUS uses `dset.force_uid_assignement=True`; random-baseline job `optim.max_batches=1 optim.epochs=1 test.wer_random=true`) [V]. Run without SLURM via `dora grid nmi.main_table --dry_run --init` then `dora run -f <sig>` (README trick) [V]. Dora needs a clean git tree.
- Download-only: `dora run download_only=true 'dset.selections=[gwilliams2022]'` [V].
- Eval entry: `python -m scripts.run_eval_probs grid_name="main_table"`, about 30 min per experiment, writes `probs_segment.pth` and `vocab_segment.pth` (segment x candidate probability matrices) [V code]. The top-1/top-10 tables are computed in `notebook_templates/Table 1 of NMI paper.ipynb` / `Other tables.ipynb` [V names; which notebook gives Table 2 and A.1 is U]. We should compute top-k ourselves from `probs_segment.pth`.
- Training time on 1x A100: **not measured, not stated in the paper** [V-paper]. Estimate 0.5-2 days per Gwilliams seed (full 200 x 1,200-update budget; early stopping will cut it) [U]. Budget 3 seeds.
- Wav2vec features: default feature `Wav2VecTransformer`, HF model weights downloaded on first use to `features_models: ./features_models` [V config]. HF is reachable.
- **Our E4.4 run design** (`run_brainmagick.py`, `bm_launch.py`, `patches/brainmagick_emulate_gpus.diff`; decided 2026-12-04):
  - *Two GPUs emulated on one.* `get_solver` divides `optim.batch_size` by the world size, so each of the paper's 2 GPUs computed the CLIP loss over its own 128 samples and DDP averaged the two gradients [V code]. The patch adds `optim.emulate_gpus` (default 1): with 2, the batch of 256 is split into micro-batches of 128 and each update averages their gradients; `max_batches` still counts updates (2 x 1,200 micro-batches per epoch, validation likewise). Per-GPU negatives and update size match the paper, instead of the 256 negatives a plain 1-GPU run would use. Remaining differences: BatchNorm running statistics are updated per micro-batch, and the data order comes from one shuffled loader instead of two shards.
  - *Metric.* `scripts/run_eval_probs.py` itself writes `acc.csv` (segment top-1/5/10 among the unique test segments, `_get_accuracy_from_probs`) and `negative_stats.csv` (`n_test_segments`, which should be 1,363 if our split matches the paper's) [V code]. The training-time `test` stage (`bm/wer.py`) is word-level top-10 among <= 10,000 negatives on the first 40 recordings; it is kept in the record for reference only.
  - *Controls.* Chance k / n_candidates. Permutation null on the saved probabilities: the true segment labels are shuffled across test samples 1,000 times (`bm_launch.py null`). The grid's random-ranking job (`test.wer_random`) is word-level and is not run.
  - *Stages.* `--stage prepare` (CPU, `download_only=true`) fills the shared cache `$SYNAPTEXT_RUNS/listening_meg/bm_cache` before any GPU time, because the first pass over a study is "extremely slow" (README); then `synaptext run E4.4` trains seeds 2036-2038 and evaluates. `PYTHONHASHSEED=0` (segment hashes use Python's `hash` on bytes), HF offline with the model pre-fetched to `$SYNAPTEXT_ROOT/cache/hf`.
  - *Environment.* `envs/listening_meg_bm`: Python 3.8.20, torch 1.12.1+cu113 (the README's CUDA 11.3 line), releases of early 2023 for the rest (`lock/listening_meg_bm.in`). The bench helpers need Python >= 3.10, so `run_brainmagick.py` runs in `envs/core` and starts the 3.8 env through `bm_launch.py`, which also caps CUDA memory at `gpu_mem_mib` on a shared card.

### A2. d'Ascoli et al. 2025 word retrieval (Nat. Commun. 16, doi 10.1038/s41467-025-65499-0; arXiv 2412.17829)
- **No public repository found.** The article says "The code used in this paper is provided as a zip file in the supplementary material"; the data statement says data go to academic researchers on request to the corresponding author [V-paper, PMC12658044]. Searched arXiv/PMC; I did not find a GitHub link [V search, absence not proven].
- Therefore it cannot be run as published from a public repo. A recipe-level run is possible: `pnpl.tasks.pallier2025.WordClassification` is documented to use `tmin=0, tmax=3.0` "matching the d'Ascoli recipe", with `keep_top_k` for the "top-250" evaluation [V pnpl docs], on OpenNeuro `ds007523`. Treat this as a separate "recipe-level" target, not compared with the 37% figure. The supplementary zip must be fetched by hand (it is a journal download; I did not try it).
- MEG-XL credits d'Ascoli for the D-SigLIP loss code (MEG-XL README) [V].

### B1. PNPL / LibriBrain baselines (speech detection, phoneme classification)
- Experiments repo `github.com/neural-processing-lab/libribrain-experiments`, HEAD `08e4d8feedf458c8b68e14472d4885a9e951c4dc` (2025-05-14) [V]. Library `github.com/neural-processing-lab/pnpl` HEAD `33aff3fd70a197a47f73a06cb5d1e6b0e1cbfb9b` (2026-09-30; latest release v0.2.0, 2026-07-02) [V]. The experiments repo (May 2025) predates pnpl v0.0.8+ and unpinned `pnpl` will drift. The paper cites a frozen copy `github.com/neural-processing-lab/frozen-pnpl` (HEAD `dc85ce06c60e8a5044c09f432261b1b2bff99b9a`, 2025-05-16) [V exists; the claim that it is the version the paper used is V-paper]. **Use frozen-pnpl for the baselines** and pin it by commit; pnpl at HEAD for anything else.
- Environment: pnpl `setup.py` mentions Python >=3.10 classifiers and a note about Python >=3.11 for a token format; `requirements.txt` is unpinned (mne, mne_bids, torch, h5py, huggingface_hub) [V]. Experiments repo requires torch, lightning, torchmetrics, wandb (set `WANDB_MODE=offline`), pnpl [V].
- Entry: `python libribrain_experiments/hpo.py --config=configs/speech/full-training/base-config.yaml --search-space=configs/speech/full-training/search-space.yaml --run-name=<n> --run-index=<i>`; same for `configs/phoneme/full-training`. Replace `<DATA_PATH>` in the YAML. README text says `libribrain_experiments/phoneme/configs`, but the real path is top-level `configs/` [V; README is inconsistent].
- Split used by the config [V]: train = every run except Sherlock1 ses-11 and ses-12 (run 2); val = ses-11 (0.36 h); test = ses-12 (0.38 h). Chapters 13-14 are withheld for competitions and are not in the HF repo.
- Run notes from reading the code [V]: (1) `hpo.py` calls `run_validation(..., avg_evals=[], ...)`, but `run_validation` at this commit has no `avg_evals` parameter, so the released script raises TypeError after training; `patches/libribrain_experiments_validation.diff` drops the argument (and adds a CPU fallback for smoke tests, which is no longer reachable: `hpo_launch.py` does not start without CUDA, section 5). (2) The configs set no `best_model_metrics`, so the test set is scored with the checkpoint of best validation balanced accuracy, while the paper text says best validation loss [V-paper]; we follow the code and record the difference. (3) `general.wandb: True` needs a W&B account; `run_libribrain.py` turns it off (logging only). (4) The speech "F1" of Table 3 is the speech-class F1 (`val_class_1_f1`); the paper does not say so, but its random baseline 0.7848 is the speech-class F1 of a training-frequency guesser, and macro or micro F1 would give about 0.5 or 0.66 [V-paper + arithmetic]. (5) Paper error bars are SE over 10 seeds [V-paper]; we run seeds 0-2. (6) GPU: E4.1 and E4.2 may share a card that is not full; `hpo_launch.py` caps the CUDA allocator at `gpu_mem_mib` (8192 until the peak is measured). DataLoader workers are 3, not upstream's 4, so both runs fit phase 4's 10-core share; workers only load windows, so the numbers do not depend on it. (7) Constant baseline (added after E4.1's review): the best constant prediction for the judged metric, always speech for speech-class F1 and the most frequent test phoneme for micro-F1, is reported next to the naive (frequency-random) baseline. On E4.1's test session 76.8% of windows are speech, so always-speech scores 0.869, more than the naive 0.774; the class-balanced metrics (balanced accuracy, macro-F1) and the circular-shift null carry the stronger evidence there. (8) Training speed (py-spy dump and record of E4.2 seed 0 on a shared A100, 2026-12-04) [M]: about 31 min per epoch. The main process spends 64% of its samples in torchmetrics updates and 19% in Lightning's `self.log`, both from `classification_module.py` `training_step` computing and logging six per-class metrics for each of the 39 classes, plus micro and macro averages, on every batch; waiting for the DataLoader is 0.4%. This is upstream's cost and we keep it: the metric objects are stateful, and logging less often could change `val_bal_acc`, which picks the checkpoint. Instead E4.2 trains its three seeds in parallel (`--jobs 3`: one process per seed, own output directory, `SYNAPTEXT_GPU_MEM_MIB` split evenly), so the run takes about one seed's time.
- Environment `listening_meg_pnpl` (`lock/listening_meg_pnpl.in`): Python 3.10.22, torch 2.7.1+cu126 (the bug-fix release of 2.7.0; already in the shared uv cache) and the releases current at the experiments repo's commit (2025-05) for everything else; upstream pins nothing. Upstream code is not installed: the run script puts the patched clones on `PYTHONPATH`.
- Training time: paper says each phoneme experiment is under 12 h on one H100, 52 experiments, under 624 GPU-h in total, at most 64 GiB memory, under 100 GiB storage [V-paper]. A100 likely 1.5-2x slower [U]. Speech-detection time not captured [U].

### B2. MEG-XL word retrieval (Jayalath & Parker Jones 2026, ICML 2026)
- Repo `github.com/neural-processing-lab/MEG-XL`, HEAD `97da04171d22e8fe4822cfeb3047a57ecf86b318` (2026-05-13), MIT [V]. Weights: HF `pnpl/MEG-XL` (not gated): `meg-xl-med.ckpt` and `meg-xl-med-v2.ckpt`, 284 MB each, repo sha `79838987b0fea6bd55bb9b4cccbe1e6f59e97362` [V]. **Which checkpoint corresponds to Table 1 is not stated** in the README or in the paper text I read [U]; run both or ask the authors.
- Environment [V README, requirements]: Python >= 3.12 (`conda create -n megxlenv python=3.12.12`), torch >= 2.0, pytorch-lightning >= 2.0, transformers >= 5.0, pandas >= 3.0, hydra-core >= 1.3, `ovmi @ git+https://github.com/neural-processing-lab/OVMI.git`. Needs T5-large embeddings (layer 12) from HF.
- Fine-tune: `python -m brainstorm.evaluate_criss_cross_word_classification --config-name=eval_criss_cross_word_classification_libribrain model.criss_cross_checkpoint=/path/meg-xl-med.ckpt data.root=/data/LibriBrain` (README; seed 42 in the YAML, so set `seed=` for three seeds) [V]. **1 GPU with >= 80 GB VRAM**, which fits the A100-80GB, with gradient checkpointing off; keep it on if OOM [V README].
- Config [V]: sub-0, 80/10/10 split by a hash of each segment's text (upstream's "sentence"), 150 s segments = 50 words x 3 s windows starting 0.5 s before each word, 50 epochs max, early stopping patience 10, SigLIP loss, `evaluation.retrieval_set_sizes: [50, 250]`, `k: 10`, 0.1-40 Hz filter, resample to 50 Hz.
- The 13% column is `data.train_pct=0.13` [V-paper, Section 3.1]: the paper reports Table 1 at 13% and 100% of training data and says it randomly subsamples the aggregate training set; with the 80/10/10 split that is 13% of the training split, which is what upstream's `random_split` of the training segments (seeded with `cfg.seed`) does. The paper does not say whether the subset changes across seeds; upstream's does. It also does not say which checkpoint produced Table 1 or which LibriBrain sessions it used ("52 hours" from one subject) [V-paper, read 2026-12-04].
- Time: pre-training about 12 h on 1 H100, fine-tuning on 30-50 h data "about as long as pre-training" [V-paper]. On an A100 plan 12-24 h per seed for the 100% column (U); the 13% column is shorter. 3 seeds x 2 fractions.
- Linear-probe config also exists (`..._linear_probe_libribrain`, >= 40 GB VRAM) [V]; not in the survey targets.
- **Training fraction, read in code (2026-12-04)** [V code at 97da041, `evaluate_criss_cross_word_classification.py` ~L2363]: in the hashed-split mode the training split is *also* subsampled to `data.train_pct` (`random_split` seeded with `cfg.seed`), and the YAML default is `train_pct: 0.25`, not 1.0. So the 100% column needs `data.train_pct=1.0`. With the YAML's session filter (`all_sessions` ses-1..10, `tasks: null`) 70 of our 91 H5 files remain, 75.5% of the bytes; Counted on the real data by the prepare stage (seed 42, 2026-12-04) [M]: 7,599 segments of 50 words across the 70 recordings, all with distinct texts; train 6,016 (79.2%), val 746 (9.8%), test 783 (10.3%), no segment text in two splits, after dropping 54 incomplete training segments. So `train_pct=0.13` keeps int(0.13 x 6,016) = 782 training segments at seed 42; each seed draws its own split, so the count moves slightly between seeds. The ses-1..10 filter (70 of 91 recordings) is what the released code runs and we follow it; the paper does not name its sessions, so this is a possible difference, recorded.
- **GPU memory** [V README]: ">= 80GB VRAM" for this fine-tune, with `model.use_gradient_checkpointing` (default false in the YAML) as the lever to lower it. bf16 autocast is on. Whether checkpointing brings the peak under ~25 GiB (what a shared card allows under the gate: free >= peak + 10 GiB) is not measured; until it is, E4.3 needs a whole idle A100.
- **Held-out unit (the paper's protocol, used as published)**: the held-out unit is the 50-word segment (the paper says it splits "sequences" 80:10:10), and all segments come from one continuous audiobook heard by one listener, so neighbouring segments in different partitions share story context, speaker state and session drift; the 3 s window of a segment's last words also reaches into the next segment's audio, so a few seconds of MEG at a boundary can sit in two partitions [U, from the window definition]. We do not change the split.
- **Our E4.3 run design** (`run_megxl.py`, `make_sensor_info.py`, `hf_fetch.py`; decided 2026-12-04; upstream carries one patch since 2026-12-09, `patches/megxl_resume_rope.diff`, which only acts when a run resumes from its own checkpoint: the RoPE position cache is not loaded from it):
  - *Config.* `eval_criss_cross_word_classification_libribrain` with paths substituted, `data.train_pct=1.0` for the 100% column, seeds 42/43/44, `+evaluation.random_noise_test.enabled=true`. The `..._libribrain100*.yaml` configs are **not** the 100% column: they read LibriBrain100 (`dataset_type: libribrain100`, roots `LibriBrain_hf` + `LibriBrain2_hf`, subject FiLM, named retrieval sets) [V code]. The split hash is salted with the seed (`sha256(f"{seed}:{text}")`, where text is the segment's 50 words joined by spaces; upstream names it `sentence`), so each seed draws its own segment split as well as its own training subsample [V code]; the paper's SEM over 3 seeds includes that variation.
  - *Metric.* `balanced_top10_accuracy_retrieval50` from `final_results.txt` (test metrics at the best validation epoch, 4 decimals), recomputed from `best_test_predictions.npz` and `target_embeddings.npz`; the recomputed value is the one compared with the paper. The recomputation equals upstream's own function on a fixture (test). Upstream's evaluation is random: `SelfAttention` passes `dropout_p=self.dropout` (0.1) to `F.scaled_dot_product_attention` whatever the module's train/eval mode, and that function applies dropout whenever `dropout_p > 0` [V code, `brainstorm/models/attentional/attn.py` at `97da041`; probe job `witty_river_gwx1gs9bmf`]. In the best epoch upstream evaluates the test split twice, once for the metrics it logs and writes to `final_results.txt` and once more for the npz, so the printed and recomputed values are two separate draws over the same weights. In the first full run they differ by up to 0.0029 on the four logged accuracies (both splits, all three seeds; probe job `dreamy_piano_fxs072gvm3`). So there is no numeric tolerance between them. `check_provenance()` refuses a seed unless both come from the same epoch and the same test samples: the epoch in which the seed's log last records saving `best_test_predictions.npz` must have logged exactly the four test accuracies `final_results.txt` prints (top-10 and balanced, retrieval 50 and 250), and the npz must hold as many retrieval-50 and retrieval-250 test words as `final_results.txt` counts. Both values, their difference and each one's epoch stay in the record. This check replaced a fixed tolerance of 0.002 on 2026-12-10. That tolerance had refused seed 42 of the first full run (recomputed 0.617939, printed 0.6158). The change was made after that value was seen. A one-flip bound was tried first and also refused seeds 42 and 44 (read-only job `patient_knot_r3jp0n9p2s`); the cause above was found afterwards.
  - *Controls.* Label permutation (test words shuffled across test samples, 1,000 times, predictions fixed) and upstream's random-noise test (MEG replaced by Gaussian noise matched per sample and channel, best checkpoint, `best_test_random_noise_predictions.npz`). Both should sit at 10/50 = 20%.
  - *Sensor file.* MEG-XL's LibriBrain loader requires `<data.root>/meg_sensors_information.json` (MNE `info["chs"]`: name, coil type, frame, `loc`), which neither the MEG-XL repo nor `pnpl/LibriBrain` ships [V, 2026-12-04]. `make_sensor_info.py` rebuilds it from the headers of two preprocessed recordings at the pinned revision (`derivatives/preproc/...proc-bads+headpos+sss+notch+bp+ds_meg.fif`, the files the serialised H5 come from). Not from the raw FIFs: their magnetometers are coil type 3022 with nominal normals, while SSS with fine calibration gives 3024 and rotated normals, and MEG-XL counts only 3024 as a magnetometer [V]. Checks: the two recordings agree; names equal the H5 `channel_names`; positions equal `metadata/sensor_xyz.json`; 102 + 204 coils, device frame. The result (sha256 `5e5c8bd6…`) is identical, entry for entry, to the copy another project on the retired shared server obtained independently [V, read-only comparison].
  - *Guards.* The read-only H5 guard now allows writes only under the run's cache and output directories, judged on the real path, because MEG-XL writes re-preprocessed H5 files to `data.cache_dir` [V code]; links into the copy are still refused. MNE's `filter` and `resample` are called with `n_jobs=-1` upstream, which was 255 workers on the retired shared server; `MNE_FORCE_SERIAL=true` makes them serial [V, `parallel_func` returns 1 job with it, 255 without].
  - *Stages.* `--stage prepare` on CPU runs upstream with `training.num_epochs=0`: the datasets are built (70 recordings re-preprocessed to 50 Hz into `$SYNAPTEXT_RUNS/listening_meg/megxl_cache/preproc`, T5 embeddings into `.../t5`) and the split statistics upstream logs go to `prepare.json`. Then `synaptext run E4.3` trains on a GPU. First run 2026-12-04 (seed 42, 1 core, MNE serial) [M]: 3,414 s, of which building the datasets took 12.5 min and the T5 embeddings of the 15,545-word vocabulary (layer 12, 15,545 x 1,024) 44 min on CPU; caches 17 GB (70 preprocessed H5) and 61 MB (`word_embeddings_libribrain_15545_layer12_c9db56ec.pt`). The vocabulary is built from all segments, so every seed reuses the same embedding cache. T5 was loaded from `pytorch_model.bin` at revision `150ebc2`. The `model.safetensors` our setup added to the shared HF cache at 13:31Z was removed at 14:08Z (no process held it; the cache is as it was before 13:31Z): older envs sharing the cache (transformers 4.34 with torch 1.9) prefer a cached safetensors file and cannot read it, so every T5 load in phase 2's envs failed until the reading-EEG shim was changed to load `pytorch_model.bin` only. `setup.sh env E4.3` fetches `pytorch_model.bin` only; the MEG-XL env (torch 2.7) loads it, and upstream builds T5 embeddings only on a cache miss, so E4.3 never needs the safetensors file.
  - *Resume and one seed per card (for preemptible nodes).* Each `(train_pct, seed)` has its own directory and two completion markers written to a temporary name and renamed: `upstream.done` (upstream exited 0, `final_results.txt` holds the metric) and `seed_summary.json` (recomputed metric and controls, `"complete": true`). `--resume <run_id>` skips every seed with a complete summary. A cut-off seed continues from upstream's own `checkpoint_latest.pt`, which upstream saves after every epoch and reads back with `training.resume_checkpoint` [V code, 97da041 L1820-1847, L2105-2121]: model, AdamW, ReduceLROnPlateau, best-validation metrics and early-stopping counter are restored. The runner resumes only from a consistent state (checkpoint loads; best-epoch files present and not newer than it; same seed, train_pct and pretrained checkpoint), otherwise it restarts the seed from epoch 0. Deviation, recorded per seed and in the record: upstream saves no RNG state, so after a resume the shuffle order and dropout draws restart from the seed's initial stream. `--no-epoch-resume` restarts from zero instead. `--seeds S --resume <run_id>` trains one seed, so three invocations can share a run on three cards (they need the prepare-stage caches and write no record); `--device cpu --resume <run_id>` is the aggregate pass: it trains nothing, refuses while a seed is unfinished and writes the single record. The label-permutation generator is now per seed (`seed_rng`), so a seed's null does not depend on the order in which seeds ran [code; tests/test_megxl_resume.py, not yet run on the shared GPU server].
  - *Environment.* `envs/listening_meg_xl`: Python 3.12.12, torch 2.7.1+cu126, transformers 5.x, pandas 3.x, hydra-core 1.3 (major-version caps from upstream's lower bounds, `lock/listening_meg_xl.in`; `ovmi` is an optional import and is not installed). The bench helpers run in `envs/core`; `run_megxl.py` starts the 3.12 env through `hpo_launch.py`, which prints the peak CUDA memory at exit for `gpu_mem_mib`.

---------------------------------------------------------------------------------------------------

## 3. Published targets

| ID | Metric | Candidates | Split | Value | Source and locator | Survey value | Match |
|---|---|---|---|---|---|---|---|
| A-G | Top-1 accuracy, segment retrieval, wav2vec 2.0 model, Gwilliams MEG, 3 s segments | 1,363 test segments (Table 1 "Segments") | 70/10/20 train/valid/test by block (brainmagick at 1aa77d2: `dset.valid_ratio` 0.1, `test_ratio` 0.2), no identical sentences across splits; same subjects in train and test (subject layers) | **41.3 +/- 0.1** (3 seeds) | Defossez et al. 2023, Table A.1 (top-1), abstract "up to 41%". Same dataset top-10 = 70.7 +/- 0.1 (Table 2) [V-paper, via ar5iv, not the NMI PDF] | "Top-1 41% among more than 1,000 segments (best MEG setting)" (`tab_results.tex` l.29) | **Match.** The survey does not name Gwilliams or the 1,363 count; the repo README says ">41% ... among more than 1300 candidates" [V]. Flag: it is a mean over participants in the within-subject setting, not a held-out-subject result, and the "candidate set defines the task" caveat is right |
| A-S | Top-1 / top-10, Schoffelen MEG | 1,270 | same | 36.8 +/- 0.4 / 67.5 +/- 0.4 | Table A.1 / Table 2 [V-paper] | not quoted | n/a |
| A-Br | Top-1 / top-10, Broderick EEG | 1,842 | same | 5.0 +/- 0.4 / 17.7 +/- 0.6 | same [V-paper] | not quoted | n/a |
| A-Bn | Top-1 / top-10, Brennan EEG | 190 | same | 5.2 +/- 0.8 / 25.7 +/- 2.9 | same [V-paper] | not quoted | n/a |
| A-D | Top-10 word retrieval, pooled MEG+EEG, 723 participants | 250 words | held-out recordings (80/10/10, shared sentences hashed to one split), same participants; no zero-shot new-subject | **up to 37%**; chance 4% | d'Ascoli et al. 2025, Introduction ("up to 37% top-10 accuracy with a retrieval set of 250 words") and Results (chance 4%) [V-paper, PMC12658044]; I could not tie 37% to a figure panel; Fig. 2C is per-subject accuracy | "Top-10 37% among 250 words; chance 4%" (`tab_results.tex` l.30) | **Match** on number, set size and chance. The survey's caveat "Pooled corpora; easier with averaging" was not checked against the paper. The paper's Results text says "773 subjects" once while Table 1 gives 723 [V-paper]; the survey uses 723 |
| B-W13 | Top-10 balanced accuracy, word retrieval, MEG-XL, LibriBrain | 50 most frequent words (chance 20%) | 80/10/10 sequence split, one listener, 13% of training split | **57.3 +/- 0.4** (SEM, 3 seeds) | Jayalath & Parker Jones 2026 v2, Table 1 [V-paper] | `COMPARISON_TABLES.md`: 57.3 +/- 0.4 | **Match** |
| B-W100 | same, 100% training | 50 words | same | **63.0 +/- 0.4** (BrainOmni 63.0 +/- 0.1 ties on mean) | same [V-paper] | 63.0 +/- 0.4 | **Match** |
| B-others | other six models, e.g. BBL 32.1/49.9, LaBraM 40.3/47.7 | 50 | same | see survey table | Table 1 [V-paper] | transcribed in `COMPARISON_TABLES.md` | match on all 14 numbers (the fetch listing matched every row) |
| B-SD | Speech detection F1, LibriBrain baseline (mean of 10 seeds) | binary per time point | train 91 sessions / 51.57 h; val S1 ses-11; test S1 ses-12 | F1 0.8989 (random 0.7848); balanced acc 0.7082 | LibriBrain paper arXiv 2506.02098v1, Table 3 [V-paper] | not in the survey | n/a, no survey cross-check possible |
| B-PC | Phoneme classification, 39 ARPAbet classes, same split | 39 classes | same | micro-F1 0.1168 (random 0.0442); balanced acc 0.0399; **macro F1 0.0253 (random 0.0258)** | arXiv 2506.02098v1, Table 4 [V-paper] | not in the survey | n/a. Macro F1 does not beat the random baseline, so macro F1 is not a criterion |

Notes on mismatches and caveats:
- No numeric mismatches against the survey for A-G, A-D, B-W13, B-W100.
- The survey's MEG evidence ledger (`benchmark_expansion_20260921/meg/benchmark_results.json`) contains only generation tasks (Oxford/Jayalath 2025 Gwilliams, LibriBrain sentence decoding, BrainECHO). **It holds no retrieval rows**; the retrieval numbers live in `submission_version/tables/tab_results.tex` and `editorial_revision_20260920/COMPARISON_TABLES.md`. Do not look for A-G in the JSON.
- The MEG-XL paper says "20% random baseline"; for top-10 of 50 words that is 10/50 = 20%, so it is consistent.
- Retrieval is not text generation. Keep these separate from the survey's WER/BLEU families.

---------------------------------------------------------------------------------------------------

## 4. Controls

Common rule: compute every retrieval metric from a saved score matrix so controls reuse the same code. Chance for top-k among N equiprobable candidates is k/N. Use balanced (macro over words) accuracy for B.

| Control | Track A (Defossez) | Track B (MEG-XL / LibriBrain) |
|---|---|---|
| **Shuffled brain-audio pairing** | Upstream only has `test.wer_random=true` (random ranking, a floor sanity check) [V]. Add our own two controls [U, to implement]: (1) train with brain-audio pairs permuted across segments within the training split, evaluate with the true pairing; (2) at test time, circularly shift the audio-candidate index by a random offset >= 30 s, or permute `probs_segment` rows against `vocab_segment`, 100 permutations. Expect top-1 ~ 1/1363 = 0.07% | Shuffle the word-label to window assignment within each 50-word sequence (train and test) and evaluate; expect balanced top-10 ~ 20%. Also run MEG-XL with Gaussian noise input of matched variance as in the survey's noise-control logic [U] |
| **Candidate-set-size sweep** | N in {50, 100, 250, 500, 1000, 1363} by random subsampling of the test candidates (plus the true segment), 100 draws; no retraining. Upstream also has `test.wer_negatives` (default 10,000 cap) which does not bind here [V] | `evaluation.retrieval_set_sizes: [50, 250]`, `k: 10` is built in [V]; add N = 20, 100 (chance k/N: 50%, 10%) for the curve. 250-word results exist in the paper Appendix B but are not in survey targets |
| **Subject-held-out vs within-subject** | The default `clip_conv` model uses `subject_layers: true` with one layer per training subject and `n_subjects` derived from train recordings (`bm/train.py` l.70-75) [V]. So the paper setting is **within-subject, held-out segments**, and a held-out-subject run is not supported out of the box [V, inferred]. To get one: `model.simpleconv.subject_layers=false` plus a test split of whole unseen subjects (`dset.n_subjects_test` limits test subjects but does not hold them out) [U, needs a custom split]. Report both; label the held-out one "ours, no published target" | LibriBrain original = one listener, so within-subject only (sequence-held-out). A held-out-listener test needs LibriBrain100 broad subjects 1-32 (Sherlock1 ses-11/12 only, from `pnpl/LibriBrain2`) [V docs]; out of scope for v1 |
| **Chance level per setting** | Top-1 / top-10: Gwilliams 0.073% / 0.73% (N=1363); Schoffelen 0.079% / 0.79% (1270); Broderick 0.054% / 0.54% (1842); Brennan 0.53% / 5.3% (190) (paper random rows: 0.1/0.7, 0.1/0.8, 0.1/0.5, 0.5/5.3 [V-paper]) | MEG-XL N=50 top-10: 20%; N=250 top-10: 4% (A-D 250 words also 4%); speech detection and phoneme: use the paper's random baselines (F1 0.7848; micro-F1 0.0442) |
| Seeds | 3 (2036-2038, paper grid) | 3 (paper), SEM reported |

**E4.5, brainmagick side, as implemented (fixed on 2026-12-11, before any E4.5 run).** Everything below is in
`run_brainmagick.VARIANTS`, `families/listening_meg/run_e45_brainmagick.py` and `candidate_sweep.py`; the two training
controls are `patches/brainmagick_03_e45_controls.diff` (`dset.shuffle_pairing_seed`, `dset.test_subjects`; both off
by default, so E4.4 and E4.6 run as before).
- *Shuffled pairing at test*: E4.4's three trained seeds, re-scored from their saved `probs_segment.pth` without the
  model; the true segments permuted across the test samples, 100 times (E4.4's record also has 1,000 per seed).
- *Shuffled pairing at training*: one training (seed 2036) on E4.4's split and recipe in which every train and valid
  brain segment takes the wav2vec features of another segment of its split (one fixed permutation per split, seeds 0
  and 1); evaluated on the true test pairs.
- *Criterion* (docs/experiments.md, unchanged): top-1 below twice chance, applied on the full candidate set of our split
  (2 / 1,428 = 0.140%) to the model trained on shuffled pairs and to the mean of each E4.4 seed's test-time null.
- *Candidate-set size*: N = 50, 100, 250, 500, 1,000, 1,363 and the full 1,428, from each model's saved probabilities;
  100 draws per N; in each draw every test sample is ranked among its true segment and N - 1 other unique test
  segments drawn uniformly; chance k / N; per draw one permutation of the true segments as the null.
- *Participant held out*: the 27 participants (uids 01-27) in three folds of nine, fold k = every third uid from the
  k-th. Each fold trains on the other 18 participants' train / valid blocks and tests on its own participants' test
  blocks, so test segments are unseen in both senses (seed 2036). `clip_conv`'s per-participant input layer has no
  trained weights for a participant it never saw, so the folds use the authors' ablation without it
  (`simpleconv.subject_layers=False`, `bm/grids/nmi/ablation_final.py`), and the same ablation on E4.4's split is the
  within-participant reference; each fold is also compared with that reference and with E4.4 on the same test samples.
  brainmagick scales each recording's MEG with a robust scaler fit on that recording's training-split blocks; a held
  participant's recordings are in no training split, so patch 03 fits their scalers, from MEG only, on their own
  training-split blocks, which no model sees (`BatchScaler.fit_meg`); their test blocks are not used for it, and the
  solver refuses to train if any test recording has no scaler. (Added on 2026-12-11: the first E4.5 job,
  `frosty_dress_7st7893w5w`, stopped at the folds' first test pass with no scaler for the held recordings, before
  any control was evaluated.) No published target.
- Per participant: top-1 / top-10 and a 100-permutation null inside each participant, for E4.4's seeds and the folds.

**Note (2026-12-28).** The record `20261211T050954Z-controls.json` says in `passed_scope` that the MEG-XL side is not
yet run. That was out of date when the record was written (2026-12-11 11:07 UTC): the MEG-XL side's record,
`results/listening_meg/megxl_word_retrieval_controls/20261211T030841Z-megxl-controls.json`, was written at 03:08 UTC
on the same day. The brainmagick record's `not_in_this_record` points to that directory.

**E4.5, MEG-XL side, as implemented (fixed on 2026-12-11, before it ran).** `run_e45_megxl.py` re-scores the
predictions E4.3's three 100% seeds saved (`best_test_predictions.npz`, `target_embeddings.npz`,
`best_test_random_noise_predictions.npz`, run `20261208T233757Z-megxl`), with no model and no GPU
(`azure_e45_megxl.sh`, E4.3's state mounted read-only). The metric is upstream's balanced top-10 over the N most
frequent words (`run_megxl.balanced_topk`); held-out unit: the 50-word segment, one listener (E4.3's split).
- *Shuffled word labels*: the test words permuted across the test samples of the retrieval set, predictions fixed,
  1,000 times per seed and size.
- *Noise input*: upstream's random-noise test (the best checkpoint evaluated on noise matched per sample and channel),
  as E4.3 saved it, scored at every N.
- *Candidate-set size*: N = 20, 50, 100, 250, each the N most frequent words as upstream defines the set (no random
  draws); chance 10 / N.
- *Criterion* (docs/experiments.md, unchanged): shuffled MEG-XL lands at 20% +- 2 points, i.e. at N = 50 each seed's
  label-permutation null mean is within [18%, 22%]. Noise input and the other sizes are reported without a criterion.
- Check: each seed's N = 50 score must equal E4.3's recorded value exactly.
- MEG-XL training with shuffled word labels: not run: needs an upstream patch and about 20-30 GPU-hours per seed
  (estimate).

**Input controls of E4.1, E4.2, E4.4 and E4.6, as implemented (fixed on 2026-12-11, before any run).** Each
seed's saved model is tested again on its own test split with its input replaced; nothing is trained, except that
E4.1 is trained again on Azure ML (its saved models are on the server it first ran on), as E4.2 was, and its controls
run on those models. Code: `input_controls.py` (the transforms), `run_input_controls.py` (restore, evaluation, record),
`libribrain_control_eval.py` (LibriBrain) and `bm_launch.py eval-control` (brainmagick); pipelines
`input_controls_bm.toml` and `input_controls_libribrain.toml`. Upstream code is not patched for this: the model, its
weights, the test split and the metric are upstream's, and only the tensor handed to the model changes.
- *Where the input is replaced*: after the upstream preprocessing. LibriBrain: each test batch of standardised windows
  from upstream's test DataLoader (hpo.py's settings), before `run_validation` hands it to the best-validation
  checkpoint hpo.py tested. That checkpoint is the one the seed's log names (upstream prints `Debug message: loading:
  <path>` before its validation and test passes): a job's state sync only copies, so the state's `checkpoints/` also
  keeps the best checkpoints Lightning replaced during training (19 for E4.2's three seeds; job
  willing_lettuce_8bhhptql5k stopped on that before any evaluation). brainmagick: after the solver's `ScaleReject` step, which scales the MEG/EEG and drops
  outlier segments on the real signal, so every control scores the same test segments and candidates.
- *Real input first*: each seed is evaluated with the real input, which must give back the measured record's value
  (speech-class F1, micro-F1, or segment top-1 and top-10) within 0.002 on the same test set; otherwise no control runs.
- *Noise*: Gaussian noise with each window's own per-channel mean and SD over time.
- *Zero*: an all-zero input.
- *Time-shuffled*: each channel's samples permuted in time within its window, independently per window and channel;
  the same values per channel, no temporal structure. This is the shuffled input the results pages count.
- *Shuffled pairing*: whole windows swapped between test windows of one participant are not run. Each of these models
  scores every window on its own, so that equals permuting the predictions against the labels, which the measured
  records hold as their null (LibriBrain: the circular-shift null; brainmagick: the pairing null); each controls record
  cites that null per seed.
- Draws: one generator per control and seed (model seed + 1000 for noise, + 3000 for time-shuffled), in the loader's
  fixed order. Records: `results/listening_meg/<method>_input_controls/<run id>.json`. No published target.

### E4.12: timing-cue control for MEG-XL's word retrieval (written 2026-12-16; run 2026-12-16 to 2026-12-21)

Public issue OpenUploading/Synaptext#27, part 3. Written before any E4.12 run; the criteria below are fixed in
`run_e412.py` and may not change once a seed has trained.

**Question.** E4.3 gives MEG-XL all 50 word windows of a segment at once. Each window is 3 s from 0.5 s before its
word's onset, and neighbouring onsets are a few hundred milliseconds apart, so neighbouring windows share most of their
samples, shifted by the onset interval. A model that sees them together can read the word timing from the input
whatever the brain signal holds, and word timing alone (word length, rate, pauses) can predict which word is which.
Jayalath & Parker Jones (arXiv 2609.40359, CC BY 4.0; Fig. 1b, synthetic data in Appendix A.2) showed this in another
joint decoder with a synthetic signal unrelated to the stimulus. E4.12 asks whether E4.3's MEG-XL score rests on the
same cue. **Until E4.12 has run, E4.3's balanced top-10 carries that caveat** (docs/experiments.md says so in E4.3's row).

**Held fixed from E4.3.** The hashed 80/10/10 split for seeds 42, 43, 44 (the export checks its counts against E4.3's
record seed by seed and stops on any difference), 100% of the training split, the vocabulary and its 50 most frequent
words as candidates, the T5-large layer-12 targets, upstream's balanced top-k (`run_megxl.balanced_topk`), MEG-XL's
config, checkpoint (`meg-xl-med`), early stopping and patch series. Balanced top-1 and balanced top-10 are reported
separately for every condition and seed (chance 2% and 20%).

**Conditions** (training input / test input; trained and tested on the same kind):

| Condition | Model | Training input | Test input | Runs |
|---|---|---|---|---|
| real | MEG-XL (E4.3) | MEG | MEG | E4.3's three 100% seeds, re-scored from their saved test predictions; balanced top-10 must equal E4.3's record exactly |
| joint | MEG-XL | synthetic, one continuous signal per segment cut at the MEG windows' own sample bounds: windows share samples as in E4.3 | the same, one fixed signal per test segment | 3 seeds, fine-tuned from `meg-xl-med` |
| isolated | MEG-XL | synthetic, one signal per window, same bounds and lengths, nothing shared | the same, one fixed signal per test window | 3 seeds, fine-tuned from `meg-xl-med` |
| SimpleB2T | SimpleB2T's isolated CNN + MLP | MEG, one window at a time | MEG, one window at a time | 3 seeds |

- *Synthetic signal*: SimpleB2T's `pulse_stream` (neural-processing-lab/SimpleB2T@51ef953, `simpleb2t/synthetic.py`,
  MIT), imported from the pinned clone: Gaussian-smoothed random pulses of three widths, 3 Hz in total, pulse times
  shared across channels, amplitudes per channel, at 50 Hz, with as many channels as the recording's MEG.
  Patch `megxl_02_synthetic_input.diff` replaces only the raw window MEG-XL's LibriBrain dataset cuts from the H5
  (`data.synthetic_input=joint|isolated`, off by default). Everything after that is upstream's and is applied as to
  MEG: the per-window baseline, robust scaling, clipping, and the sensor positions and types. `synthetic_windows.py`
  holds the windowing and is tested on tiny arrays (`tests/test_listening_meg_e412.py`).
- *Draws*: a training segment draws a new signal on every access (a torch draw in the DataLoader worker, so
  `seed_everything(workers=True)` fixes it per seed). A validation or test segment has one fixed signal, from
  `SeedSequence([4120, recording, segment])`, so it is the same in every epoch, every seed and both runs of a
  condition.
- *SimpleB2T*: its model (`ClinicalCNN` around `SimpleConvTimeAgg`, built from `assets/experiment.json`), sensor
  positions, SigLIP loss, AdamW at its learning rate with weight decay 0, cosine schedule over 30 epochs, batch 128,
  and early stopping on validation balanced top-1 with patience 10. The loop is the bench's (`sb2t_train.py`): SimpleB2T's
  own loop reads its own PNPL split and 92-word vocabulary. Its input is E4.3's export (`megxl_e412_export.py`): every
  word window as MEG-XL receives it, after MEG-XL's processing, cut or zero-padded at the end to 150 samples; E4.3's
  split; E4.3's targets. It trains on every training window, whatever its word. SimpleB2T's `positions.npy` is
  assumed to be in the LibriBrain H5 channel order (both are the 306-channel MEGIN layout); this is not verified
  (open item 4 below).
- *Per seed and condition*: balanced top-1 and top-10, each with its own label-permutation null (1,000 permutations of
  the test labels, predictions fixed, generator `[4120, seed, condition]`), and the noise-input score (the trained
  model given Gaussian noise matched per window and channel; for MEG-XL, upstream's `random_noise_test`).
- *Model-free check, before any training* (`cue.json`): on the first 200 test segments of seed 42, the fraction of
  adjacent word pairs sharing at least 25 samples whose onset interval is the lag that maximises the correlation of
  their shared samples, read from the two processed windows alone. Computed for MEG, joint and isolated input; chance
  is about 1 in 126.

**Criteria, fixed before the run**, judged separately for balanced top-10 (E4.3's metric) and balanced top-1:
1. *Timing cue shown in MEG-XL*: mean(joint) - mean(isolated) is at least 2 points (top-10) or 1 point (top-1), every
   joint seed is above every isolated seed, and every joint seed beats its label-permutation null at p <= 0.01.
2. *Isolated floor at chance*: mean(isolated) is within 2 points (top-10) or 1 point (top-1) of chance. Otherwise the
   isolated input carries a cue other than shared samples (for example, window position in the segment, which the
   model also sees). That is reported as such and is not counted as evidence of the shared-sample cue.
3. *Share of E4.3 explained*: (joint - isolated) / (real - isolated), reported with no criterion.
4. *SimpleB2T*: reported beside the real condition, with no criterion. A one-window decoder cannot use the
   shared-sample cue, so its score above its null is a lower bound on what the MEG holds without that cue, for this
   model.

**What counts as evidence of a timing cue.** Criterion 1 met for a metric means MEG-XL scores above the isolated floor
on input that holds no stimulus information beyond the shared-sample timing, so E4.3's score on that metric can rest
partly on that cue. The record states this, and the results pages flag E4.3's row as carrying a timing cue (a
change to `pipeline/figure.toml` and the pages, made after the run). If criterion 1 fails for both metrics and
criterion 2 holds, the cue is not shown at this power. That means not detected at 3 seeds and the 2- and 1-point
margins, not shown to be absent. A `cue.json` fraction near 1 for joint and near chance for isolated confirms that the
two inputs differ in the cue as intended. Otherwise the run is reported as not testing the question.

**Not in this design.** No MEG-XL training on time-shuffled or noise input. No other candidate-set size. No 13% level.
No figure until the run has finished: `pipeline/figure.toml` is unchanged.

**Cost (every figure an estimate).** The basis is E4.3's records on A100 80GB cards.
- *Epoch time*: a fit of 782 training segments (13%) took 24,452-26,654 s for 16-17 epochs (best epoch 5-6, plus
  patience 10), about 1,530 s per epoch. Model each epoch as t per training segment plus e per evaluation segment
  (1,529 validation and test segments). The 13% run and E4.3's 100% resumed attempts (8-9 epochs from epoch 6 in
  45,475-50,739 s, 6,016 training segments) then give t of about 0.8 s and e of about 0.6 s, so about 5,700 s (1.6 h)
  per 100% epoch.
- *Per seed*: a 100% seed stops at best epoch + 10. That is 14-16 epochs if the best epoch is 4-6 as in E4.3, so about
  22-25 h on one card (about 25 card-hours; about 3.1 node-hours of an 8-card node), per condition and seed. The
  synthetic inputs may stop earlier (best epoch 1: 11 epochs, about 17 h) or run longer; upstream's epoch cap would
  allow about 79 h at most.
- *Memory*: E4.3's 100% peak was 43,494 MiB allocated and 66,810 MiB reserved, so `gpu_mem_mib = 79872` (a whole
  card) is kept.
- *Node plan*: one a100x8-lp node (8x A100 80GB). The six MEG-XL trainings (joint and isolated, 3 seeds each) run in
  parallel on cards 0-5. SimpleB2T's three seeds run one after another on card 6, about 1-3 h each (not measured; the
  window export is about 70 GB, read from a memmap). Setup comes first: envs, the 59.7 GB LibriBrain fetch, prepare
  (about 1 h) and the CPU export (about 1 h).
- *Total*: **about 28 node-hours** without preemption (2 h setup + about 25 h of training + aggregate). Plan for
  **28-45 node-hours**, since each of E4.3's 100% seeds needed three attempts on low-priority nodes. Six trainings at
  about 25 card-hours each is about 150 card-hours of the node's 224.
- *Real condition*: re-scored on CPU, with no GPU time.

**Approval and pre-run checks.** Approved on 2026-12-16 by the repository owner (issue OpenUploading/Synaptext#27):
one a100x8-lp node, 28-45 node-hours; past 45 the run stops for a new decision.
1. Licence. SimpleB2T's `simpleb2t/vendor/` (the CNN and the loss) is CC BY-NC 4.0, derived from d'Ascoli et al.
   (Meta). It is fetched at run time from the pinned clone and never committed, as with brainmagick. E4.12's SimpleB2T
   results depend on it, so they are a research control only: its records, its rows on every results page (figure
   labels included) and the vendor path are labelled "CC BY-NC 4.0, non-commercial". The rest of the repository stays
   Apache-2.0.
2. The budget above.
3. `lock/listening_meg_sb2t.txt` is resolved by `azure_e412.sh precheck` and committed before the run. Done: job
   `great_whale_rlmpsvd1gj` (2026-12-16, 35 packages, torch 2.5.1+cu124, torchvision 0.20.1+cu124), which also built
   both envs from scratch under the current patch series (MEG-XL: megxl_resume_rope, megxl_02_synthetic_input) and
   passed their import checks.
4. SimpleB2T's `positions.npy` channel order against the LibriBrain H5 order: `sb2t_channel_check.py` in the same
   precheck rebuilds the array from the H5 `channel_names` exactly as SimpleB2T's own test does (MNE "Vectorview-all",
   x and y scaled to [0, 1]) and compares it element for element. A mismatch stops the run. Done in the same job: two
   serialised H5 files (Sherlock1 ses-10 run-1, Sherlock2 ses-3 run-1) have the same 306 `channel_names`, and the
   rebuilt array equals `positions.npy` exactly (0 of 306 rows differ, largest difference 0.0).
5. Patch 02 sits in the MEG-XL series that E4.3 and E4.10 also apply. It is off unless `data.synthetic_input` is set,
   but it changes those experiments' env marker inputs.

**What ran (added 2026-12-21).** Run `20261216T115004Z-e412`, from 15e62856, on one a100x8-lp node at a time: job
`magenta_lime_wflg8cfmpz`, cancelled at the cap of 60 node-hours, and `olden_oregano_1fjwb69v9r` (10.1 h), which
resumed it on 2026-12-21 under a new cap of 76. Together at most about 70 node-hours. Every MEG-XL seed stopped by its early-stopping
rule. All six were preempted and resumed from their last checkpoint. As in E4.3, a resume restarts the seed's RNG stream
from its start, so the training signals after a resume can repeat earlier ones. No test signal changes.

Balanced accuracy among the 50 words, mean of three seeds (SD over seeds, in points):

| Condition | top-10 (chance 20%) | top-1 (chance 2%) |
|---|---|---|
| real: MEG-XL on MEG | 61.75% (0.22) | 16.94% (0.08) |
| joint: synthetic, windows share samples | 63.36% (0.74) | 19.66% (0.48) |
| isolated: synthetic, nothing shared | 20.03% (0.06) | 2.03% (0.05) |
| SimpleB2T on MEG, one window at a time (CC BY-NC 4.0, non-commercial) | 49.46% (0.69) | 10.50% (0.47) |

1. *Timing cue*: shown for both metrics. Joint minus isolated is 43.3 points (top-10) and 17.6 points (top-1), every
   joint seed is above every isolated seed, and every joint seed has p = 0.001 against its null.
2. *Isolated floor*: at chance for both metrics. These models learned almost nothing: two of the three give every test
   word the same top-1 answer or nearly so (the score is exactly 2% and its null has almost no spread). So the floor
   rules out a second cue near the size of the first, not a weak one. In the paper, independent synthetic windows score
   above chance. The decoder there reads all windows of one sentence together, and here a segment is 50 consecutive
   words, so a word's place in the input says less about it. That is a possible reason; it was not tested.
3. *Share explained*: 1.04 (top-10) and 1.18 (top-1). A ratio above 1 is not a share: joint is above real in every
   seed. The joint models drew new signals during training and trained longer (best epochs 26, 24 and 18, against 4, 4 and
   5 on MEG), so the difference does not measure what the MEG adds or takes away.
4. *Model-free check*: the onset interval was read from 100% of pairs in MEG, 99.9% in joint and 0.4% in isolated input,
   so the two synthetic inputs differ in the cue as intended.

What this says: word timing read from the shared samples is enough to reach E4.3's score at 100% of training, so that
score does not show that words were decoded from brain activity. What it does not say: what the models trained on MEG
use (the timing, brain activity, or both), or how MEG-XL scores at 13% of training on this input. SimpleB2T's score on
the same windows is above its null and its noise input, so the windows hold information about the words that does not
need the overlap. SimpleB2T was not trained on synthetic windows.

---------------------------------------------------------------------------------------------------

## 5. Compute, disk, order, criteria

Disk (550 GB free). Raw data: Gwilliams ~107 GB, LibriBrain serialised ~59.5 GB, Broderick 14.8 GB + 0.4 GB audio, Brennan ~few GB (U). Caches (brainmagick filtered MEG at 120 Hz, wav2vec embeddings; MEG-XL 50 Hz re-preprocessed H5 under `./data/cache`; T5 embeddings): estimate 50-100 GB total [U, not measured]. Checkpoints and logs ~20 GB. **Total about 250-300 GB without MOUS**, which leaves headroom. MOUS raw would add a few hundred GB [U] and is blocked by the DUA anyway.

GPU-time (A100-80GB, all [U] except where cited): Gwilliams 3 seeds ~2-6 days; Broderick/Brennan ~0.5-1 day each; LibriBrain speech detection and phoneme baselines: phoneme <12 h/H100 per experiment [V-paper], run only the `full-training` config at 3 seeds; MEG-XL ~2-3 days total for 3 seeds x 2 fractions. Whole programme about 2 weeks of one A100.

**No model training on CPU** (every phase): CPU is only for light checks, I/O, recomputes and unit tests. A run that trains, smoke tests included, needs a gated GPU, and when no card passes the gate it does not start. `cpu_rule.py` enforces this at both ends:
- the runners accept `--device cpu` only for `--stage prepare` (run_megxl, run_brainmagick), which builds caches and trains nothing, and for the aggregate pass of a run whose seeds trained in separate GPU invocations (run_libribrain `--resume <run_id>`, run_brainmagick `--stage aggregate --resume <run_id>`), which only reads the saved per-seed outputs and writes the record;
- `hpo_launch.py` and `bm_launch.py` (train, eval) refuse to start upstream without a usable CUDA device unless the runner declared that stage (`SYNAPTEXT_CPU_STAGE=prepare`).

The launcher check matters because upstream would otherwise drop to CPU by itself. libribrain-experiments builds its Trainer with `accelerator="auto"`, and our `hpo.py` patch moves the best model to `"cpu"` when no card is visible (run note 1 in B1).

Recommended order:
0. Smoke tests: brainmagick `pytest bm` and a `dset.n_recordings=4` Gwilliams run (`bm/studies/fake.py` and `bm/mockdata` exist [V]); MEG-XL `tests/` on a single H5 file.
1. Gwilliams, A-G: the only dataset with a headline target that is openly downloadable (about 107 GB; the smallest in hours is Brennan, but its download is blocked, see section 1). Controls on this run first.
2. LibriBrain B-SD then B-PC (cheap, with `frozen-pnpl`), then B-W13, B-W100 with MEG-XL. Run after the file check in section 1.
3. Brennan A-Bn if the Deep Blue download can be done from the server (or via NEMAR with an adapter).
4. Broderick A-Br once a Dryad token is available.
5. MOUS A-S only after the data-sharing agreement.
6. A-D recipe-level on `ds007523` (optional); the exact 37% needs the authors' supplementary code and is not planned.

Criteria (tolerances are our proposal, set before running, [U]):
- **A-G**: mean top-1 over 3 seeds on Gwilliams with all 1,363 test segments is within 3 percentage points of 41.3% (>= 38.3%) and the shuffled-pairing control is below 2x chance (<0.15%).
- **A-S, A-Br, A-Bn**: mean top-10 within 3 pp of the table value above, with the shuffled control at chance; reported as secondary.
- **A-D**: cannot be run from public code; its state is "Blocked" (the code exists only in a zip in the paper's supplementary material, as E4.9 in docs/experiments.md records) unless the supplementary code is obtained, then top-10 on 250 words within 3 pp of 37% (best config).
- **B-W13 / B-W100**: mean balanced top-10 over 3 seeds among 50 words within 3 pp of 57.3 / 63.0, using the released checkpoint, with the shuffled control at 20% +/- 2 pp.
- **B-SD**: mean F1 over seeds within 0.02 of 0.8989 on the held-out S1 ses-12 test run, above the 0.7848 random baseline.
- **B-PC**: micro-F1 within 0.02 of 0.1168; macro-F1 is reported but is not a pass criterion because the published value equals the random baseline.
- Any run that deviates from upstream settings (1 GPU vs 2, a different mne/torch version, a different checkpoint) records each deviation as a setup difference.

## 6. Open items / blockers
1. ~~Existing 134 GB copy~~: resolved (E4.0, see section 1).
2. Deep Blue (Brennan) Cloudflare challenge: also from the retired shared server and Azure; E4.6 reads NEMAR nm000180 instead (section 1, "Brennan 2019 from NEMAR"), 31 of 33 recordings. Dryad 401 (Broderick) blocks non-interactive download; test from the server.
3. MOUS needs a Donders data-sharing agreement and credentials.
4. d'Ascoli 2025: no public repo (code only in the paper's supplementary zip).
5. MEG-XL: checkpoint choice (`meg-xl-med` vs `-v2`) and the session filter in the LibriBrain config are unresolved. The 13% fraction is `data.train_pct=0.13` (section B2), which E4.3's 13% run used.
6. Targets in section 3 marked V-paper came from a summarising fetch tool (ar5iv, arXiv HTML, PMC), not from PDFs read by us; confirm the A-G numbers in the NMI PDF before publishing them as targets.
7. E4.12 (section 4, "E4.12"): approved on 2026-12-16 (issue OpenUploading/Synaptext#27; 28-45 node-hours; SimpleB2T kept, labelled CC BY-NC 4.0, non-commercial). Run; its results are in that section.

---------------------------------------------------------------------------------------------------

## Open-vocabulary decoding on the MAD story split (E4.13-E4.15; sections 1-7 written 2026-12-16, before any run)

OpenUploading/Synaptext#27, part 4. Three open-vocabulary MEG-to-text methods on one story split of MEG-MASC, each
run from its authors' code, each scored by one bench scorer with the same tokenizer and the same two text controls.
Sections 1-7 fixed the split, scorer, controls and criteria before any run was scored. E4.13 and E4.14 have run since,
after the budget in section 9 was approved; E4.15 has not, and is blocked until the Llama-3.2-1B token is decided
(section 10, decision 2). Section 10 includes what the first runs found and what the review of those runs changed for
later runs, and section 11 says what ran. Dated notes added to sections 1-7 after the runs say where a statement there
does not describe what the code does; the text they annotate is kept as written. One note changes a criterion:
E4.14's compared metric, changed on 2026-12-28 after both runs were scored (section 7). Values quoted from papers are
rows of `pipeline/published/targets.csv`, never this text.

Files: `megmasc_story_split.py` (split manifest, overlap check), `openvocab_scores.py` (scorer, controls),
`run_megmasc_openvocab.py` (stages, record), `mad_bleu.py` (MAD's BLEU-1 as upstream computes it),
`rescore_mad_bleu.py` and `azure_mad_bleu_rescore.sh` (a finished MAD run's saved texts scored again, CPU only),
`setup_openvocab.sh` (envs, clones, weights, manifest),
`pipeline/pipelines/megmasc_openvocab.toml`, `azure_megmasc_openvocab.sh`, patches `neuspeech1_01` to `neuspeech1_04`,
`mad_01` to `mad_04`, `unlocking_b2t_01` and `unlocking_b2t_02` (`patches/<name>.diff`, applied in the order of
`patches/series`), tests `tests/test_listening_meg_openvocab.py` and `tests/test_listening_meg_mad_bleu.py`.
Records: `results/listening_meg/{neuspeech,mad,beamfill}_megmasc_story/<run id>.json`.

### 1. Split

The MAD story split (Yang et al., arXiv 2406.01512v2, section 4.1, p.2): train on `easy_money` (task 2) and
`the_black_willow` (task 3), validate on `lw1` (task 0), test on `cable_spool_fort` (task 1). The task-to-story map is
the MEG-MASC README's (OSF ag3kj; the README spells task 3 "The_Black_Widow"), and the manifest checks it against the
`story` of every recording's word events. Held-out unit: the story, its text and all its recordings. Every participant
heard every story, so the same 27 participants are in every partition; this split holds out text, not people.

- NeuSpeech and MAD: their own sample lists (`info.jsonl`) are cut by `story` with `split_jsonl`, the rule of MAD's
  `process_dataset/filter_story_jsonl.py` (hold-out `cable_spool_fort`, validation `lw1`).
- Beam + fill: its own config `gwilliams2022_yang` (train tasks 2, 3; validation 0; test 1), which
  `check_task_split` compares with the split above before a run. The paper's Appendix D, Table 6 caption (p.16)
  describes the comparison as validated on task 1 and tested on task 0; its general MEG-MASC split and the code say
  validation 0, test 1. The bench runs the code. This is the reason E4.15 has no registered target (section 7).
- NeuSpeech's paper used a random 8:1:1 split of sentence-recording pairs; on that split the same sentence is in
  training and test through other recordings. E4.13 does not use it; the MAD authors ran NeuSpeech on the story split
  (target `neuspeech-megmasc-story-bleu1`).

### 2. Overlap check (before any model)

`setup_openvocab.sh prepare` writes `$SYNAPTEXT_RUNS/listening_meg/megmasc_openvocab/split.json` from all 196
events files and stops if a task holds another story or if a story's recordings carry different word sequences. For
train vs validation, train vs test, validation vs test and train + validation vs test it counts: sequences
(MEG-MASC `sequence_id`) whose normalised text is identical, word lists identical to a sequence of the other side,
shared word types and their share of the later side's types (all words, and sentence words only), and shared 4- and
8-grams inside sentences, with examples. The step script prints the train + validation vs test block into the job log
before the first GPU stage. The record carries the manifest's sha256. MAD's Table 1 (p.2) reports no sentence shared
across its partitions and fewer than half of the test word types in training; the manifest recounts both on the
bench's tokenizer. Each method's own unit adds one more count in its record: test units whose reference text also
occurs among its training units (`reference_overlap_with_train`; NeuSpeech and MAD).

Known by design: MEG-MASC inserts word lists (the content words of the preceding story passage, shuffled) in every
story. All three methods train and test on them as upstream does (NeuSpeech: one sequence each; MAD: windows over
their audio; Beam + fill: their word events inside the 64-word units). They repeat words within a story, not across
stories.

### 3. What each method is given at test time (kept apart)

| | E4.13 NeuSpeech | E4.14 MAD | E4.15 Beam + fill |
|---|---|---|---|
| Upstream, licence | NeuSpeech/NeuSpeech1 @ 81580dc, Apache-2.0 | NeuSpeech/MAD-MEG2text @ aec547d, Apache-2.0 | neural-processing-lab/unlocking-b2t @ 175d8a7, MIT |
| Unit | one MEG-MASC sequence (sentence or word list) | fixed MEG window (code: 3 s, stride 1 s +- 0.5 s) | 64 consecutive word events, non-overlapping at test |
| Word boundaries | sequence start and end (gold onsets) | none | every word's onset (gold) |
| Word count | implied by the sequence | no | 64 per unit |
| Out-of-vocabulary positions | no | no | oov-given: gold; oov-predicted: upstream's XGBoost (separate summary) |
| Reference text | MEG-MASC words | whisperX large-v2 transcript of the window's audio | MEG-MASC words |
| Language model | Whisper-base decoder (LoRA) | Whisper-base decoder | T5-large word targets, Llama-3.2-1B beam rescoring and fill |
| Teacher forcing at test | no | no (`--teacher_forcing=False`) | no |

**Note (2026-12-28), E4.13's sequence end.** The table says "start and end (gold onsets)". Upstream's `get_sequences`
sets the end to the last word's onset plus its duration, and the MEG is cut from the first word's gold onset to the
last word's gold offset (`process_dataset/gwilliams2023_process.py` at 81580dc, lines 77-79 and 154-156). NeuSpeech is
therefore given the last word's gold offset at test time.

None of the three receives a gold prefix. The record of each method lists its row of this table
(`test_time_information`), its unit, the number of test units, the words per unit, and the out-of-vocabulary
positions under Beam + fill's 250-word vocabulary and under the training stories' word types. Results under
different rows are never pooled or ranked as one protocol: the comparisons in section 6 are within a method (model vs
its controls), and across methods only with the protocol named.

### 4. Commands (authors' code, with the patches)

Every command is the one upstream gives (NeuSpeech README "train the gwilliams dataset"; MAD
`commands/MAIN_exp/exp_main.sh`; unlocking-b2t README) with the bench's paths, `--seed`, and these stated changes:

- NeuSpeech: early stopping on the validation loss, patience 5 (paper section 4; absent from the published code;
  patch `neuspeech1_01`, off by default); `save_total_limit` 7 so the best checkpoint survives the five evaluations
  after it; the checkpoint evaluated is the saved one with the lowest validation loss (the README names one by hand).
- MAD: the code's preprocessing and losses, which differ from the paper (code: 3 s windows, 120 Hz, 1-58 Hz,
  `--mmd_bm=0.1 --mmd=0.1`; paper: 4 s, 100 Hz, 1-40 Hz, CLIP with lambda_e = 0.01; the MAD README says its
  preprocessing differs from the paper's); labels from upstream's whisperX pipeline; `evaluation.py` with its default
  `--base_model openai/whisper-base.en`, as `exp_main.sh` calls it, while training loads `openai/whisper-base` (run as
  the code does, decided 2026-12-16; a question for the authors; the results page states both). The evaluated checkpoint is the newest `full_model.pth`, which MAD's
  callback writes only at a new lowest validation loss.
- Beam + fill: `--vocab_size 250 --dset gwilliams2022_yang --post_proc --no_llm_api`; the in-context variants that call
  the Claude or Gemini APIs are not run. The patch makes the module import without API keys and writes the test texts
  (all hypotheses) with the out-of-vocabulary mask, and the vocabulary, to files.
- All: 8 DataLoader workers per seed instead of 16 (nine seeds on 96 cores); seeds 42, 43, 44 (42 is every upstream's
  default).

Beam + fill's vocabulary: upstream takes the 250 most frequent words of the word events of the first events file that
`glob()` returns under `sub-01/ses-0/meg` (one story, chosen by directory order), and the other words from the same file.
On a node that file may be the test story's, which would put test words in the vocabulary. Decided on 2026-12-16
(issue Synaptext#27): patch `unlocking_b2t_02` pins the file to `sub-01_ses-0_task-2_events.tsv`, easy_money, a training story
of the split. This differs from upstream, whose vocabulary story is whichever file the file system lists first. The
record names the file (`vocabulary.source_file`), and the bench's random-words control reads the same file
(`run_megmasc_openvocab.VOCABULARY_FILE`).

**Note (2026-12-18, issue Synaptext#27).** Two statements above about checkpoints do not describe what upstream's code
does. Both upstreams save through their own callback (`utils/callback.py`), which at step s looks at the evaluation
before it: `checkpoint-s` is written only when the evaluation one interval (1,000 steps) earlier was the lowest
validation loss so far, and it holds the weights of step s. Neither sets a metric for the Trainer's best checkpoint
(`load_best_model_at_end=False`), so no `trainer_state.json` names one.
- `save_total_limit` 7 does not decide whether the checkpoint with the lowest validation loss survives: the five
  evaluations early stopping waits for write no checkpoint. Saves follow only new lowest losses, so the step with the
  lowest validation loss, if it was saved, is always one of the two newest checkpoints, and any limit of two or more
  keeps it. That step is saved only when the evaluation before it was also a new lowest; otherwise it was never
  written. Upstream's `finetune.py` fixes the limit at 5 (section 10, item 5b).
- MAD's newest `full_model.pth` is the save one evaluation after its lowest logged validation loss, with a higher loss
  of its own, not the checkpoint with the lowest validation loss (unless training's last evaluation was itself a new
  lowest).

E4.13 evaluated, per seed, the saved checkpoint with the lowest validation loss. E4.14's committed run evaluated MAD's
newest `full_model.pth` (section 11). Later runs of both methods evaluate the saved checkpoint with the lowest
validation loss, and their records name its step, the step with the lowest validation loss logged up to the newest
saved checkpoint and whether that step was saved (section 10, item 5c).

### 5. Scoring unit and tokenizer

The bench scores the texts each method saved (NeuSpeech, MAD: `label`/`pred` in upstream's evaluation output; Beam +
fill: `true`/`beam_filled`), in each method's own unit, with one tokenizer: NFKC, lower case, every character other
than a letter, digit or apostrophe becomes a space, whitespace split. Primary metric: corpus BLEU-1 (clipped unigram
matches summed over units over the summed hypothesis length, times the corpus brevity penalty). Secondary: mean
sentence BLEU-1 (as nltk with weights (1,), Beam + fill's scorer), corpus WER, mean ROUGE-1 F1. Upstream's own metrics
are kept beside them (`upstream_own_metrics`); E4.13 and E4.14 compare upstream's own BLEU-1 with their targets
(section 7), because the published values were computed with that code (torchmetrics BLEUScore).

**Note (2026-12-28), E4.14's target.** For MAD the reason "because the published values were computed with that code" is
wrong: upstream has two BLEU-1 codes, and the published value matches the result upstream gives for the other one, not
for the one `evaluation.py` runs.
- `evaluation.py` saves as `bleu-1` what `metrics/bleu.py` returns (`new_compute_metrics`): the mean over test windows
  of each window's own torchmetrics `BLEUScore(1)`. The corpus version in the same file, `compute_metrics`, is not
  called.
- That the published value is a corpus BLEU-1 is our inference; upstream does not state it. The README's "Correction"
  section takes its torchmetrics result from `repeat_result.ipynb`, which lower-cases the texts of
  `final_result.jsonl`, removes every character that is not an ASCII letter, a digit or white space, and makes one
  `BLEUScore(1)` call on the whole list. That result is the value Table 2 of the paper's v2 prints for MAD, and
  `final_result.jsonl` has as many pairs as the paper has test segments (31,115). The scores of the paper's first
  version were, by the README, computed with an NLTK corpus BLEU. The README's number and the notebook's saved output
  differ by 0.08 points, and upstream does not say why (the target's note in
  `pipeline/published/targets.csv` gives both). Scored again here, `final_result.jsonl` gives the notebook's output:
  corpus BLEU-1 0.0694 with either code's text preparation, and 0.0549 as the mean over windows. Neither is the
  published value.

`mad_bleu.py` computes both on the texts a run saved, and MAD's comparison takes the corpus value (section 7, note of
2026-12-28). NeuSpeech's `metrics/bleu.py` returns its corpus version, so the `bleu-1` of E4.13 is a corpus BLEU-1.

**Note (2026-12-28), E4.13's target.** The reason "because the published values were computed with that code" is not
established for NeuSpeech's published value (`neuspeech-megmasc-story-bleu1`): neither the MAD paper nor its README
states which BLEU code or aggregation gave it. The value is the same in v1 and v2 of the paper. The MAD README at
aec547d (section "Correction") is from November 2024, before v2. It says the BLEU scores of the first version were
computed with an NLTK corpus BLEU in which one line had been changed, and gives a torchmetrics value for MAD's result
only. Two more differences between E4.13 and that table row:
- *Unit*: the paper describes 4 s windows with a 1 s stride and 31,115 test segments (section 4.1, Table 1). E4.13
  scores 5,632 gold-bounded sequences.
- *Text*: NeuSpeech's `evaluation.py` runs without `--post_processing`, as its README runs it, so upstream's BLEU-1
  (0.0647) is scored on text with case and punctuation. MAD's `evaluation.py` (lines 352-355) first keeps only letters
  and spaces and lower-cases the text. The source does not state which script gave the published value. On the bench's
  normalised text the same outputs have corpus BLEU-1 0.0742. Both values are within the 2-point tolerance of the
  target.

### 6. Controls

For every method, on its own test references:
- **Random sentence** (MAD Table 2 "RS", p.3; MAD's `evaluation.py --random_choice`): each prediction replaced by a test
  reference drawn uniformly with replacement; 1,000 draws give the null of corpus BLEU-1.
- **Random words** (Beam + fill Appendix I, p.20): at each reference word position, a word drawn uniformly from the
  250-word vocabulary if the reference word is in it, else from the other words; 1,000 draws. It knows each unit's
  word count and out-of-vocabulary positions, so it is a stronger control for methods given those (Beam + fill) and a
  generous one for those not given them.
- **Noise input**: the trained model on noise of the input's shape (NeuSpeech, MAD `--noise=True`; Beam + fill
  `--random_noise_inputs`), each seed.

**Note (2026-12-28), noise input of NeuSpeech and MAD.** Upstream's `--noise=True` replaces each batch with
`torch.randn_like(input_features)` (NeuSpeech `evaluation.py` lines 354-355, MAD `evaluation.py` lines 212-213) and
sets no seed. The noise is standard normal over the whole input and is not matched to the recording in scale.
NeuSpeech's real input lies between -1 and 1: `gwilliams2023_process.py` scales each sequence, clips it at 10 and
divides it by 10. `utils/reader.py` then pads each sequence with zeros to 30 s (6,000 samples). The noise fills the
padding too, so it also hides the sequence length. In E4.13's record, for 67,964 reference words (seeds 42 / 43 / 44):

| | noise input | MEG |
|---|---|---|
| words written | 12,938 / 29,231 / 17,813 | 75,726 / 64,908 / 57,911 |
| brevity penalty | 0.014 / 0.266 / 0.060 | 1.000 / 0.954 / 0.841 |
| unigram precision before the penalty | 0.138 / 0.062 / 0.179 | 0.085 / 0.077 / 0.076 |
| mean ROUGE-1 F1 | 0.037 / 0.027 / 0.064 | 0.070 / 0.057 / 0.051 |

The brevity penalty is exp(1 - reference words / words written) when fewer words are written than the references hold,
else 1; the precision is corpus BLEU-1 divided by it. The noise score of 0.0097 is low mainly because the model writes
far fewer words on noise. The gap between 0.0742 on MEG and 0.0097 on noise does not show that the model uses the
recorded waveform. A noise input matched per sequence and channel over the sequence's own samples, with the padding
kept as zeros and a fixed seed, has not been run.

Beam + fill's own random baseline (upstream's `random` column, one draw) is kept in the record as given.

### 7. Criteria

- **Signal**: a method is *separated* from a control when its mean corpus BLEU-1 over the three seeds exceeds the
  control's mean by more than max(2 x seed SD, 0.01) (docs/research.md), separately for random sentence, random words
  and noise input; each seed's p-value against the 1,000-draw nulls is in the record. A method separated from none is
  reported as not distinguishable from text priors on this split.
- **Published values**: E4.13 and E4.14 against MAD Table 2 (`neuspeech-megmasc-story-bleu1`,
  `mad-megmasc-story-bleu1`), mean over seeds of upstream's own BLEU-1, within 2 BLEU-1 points (the bench's tolerance).
  E4.15: measured only (section 1: the paper's caption and its code name different validation/test stories; its
  values are not registered until the authors say which split produced them).
- Rankings across methods are not a criterion: the protocols differ (section 3).

**Note (2026-12-18, issue Synaptext#27).** The Signal criterion above says each seed's p-value against the 1,000-draw
nulls is in the record. The aggregate stage computes one p-value per text control instead: that of the mean corpus
BLEU-1 over the three seeds (`run_megmasc_openvocab.aggregate` passes the seed mean to `openvocab_scores.null`). The
E4.13 and E4.14 records hold it as `controls.random_sentence.p` and `controls.random_words.p`, beside each null's mean,
SD and maximum. They hold no per-seed p-value, and none for noise input, which is one test pass per seed with no null
distribution (`summary.separated_from.noise_input`). The null draws are not stored; they are seeded and can be drawn
again from the saved test texts. Separation, by more than max(2 x seed SD, 0.01), uses the control means and not the
p-values, so it is applied as written.

**Note (2026-12-28).** E4.14 is compared on a corpus BLEU-1, which we take the published value to be (section 5, note
on E4.14's target): target `mad-megmasc-story-bleu1-corpus`, metric `bleu1_corpus_notebook`, mean over the seeds,
within the same 2 BLEU-1 points. This replaces target `mad-megmasc-story-bleu1`, under which the two E4.14 records
compared the published value with the mean of per-window scores: gaps of -2.80 points (run `20261216T153156Z-mad`) and
-2.78 points (run `20261218T124207Z-mad`), outside the tolerance. The records keep those rows. The target has a new id, so
`synaptext report`, which joins records to targets by id, does not list those two gaps as gaps of the corpus BLEU-1.
The change was made after both runs were scored, and it moves the result from outside to inside the tolerance: 0.0539,
a gap of -1.47 points. The published value, the tolerance and E4.13's target and metric are unchanged. The compared
value comes from `rescore_mad_bleu.py`, which scores the saved texts of run `20261218T124207Z-mad` again without running
a model (section 10, item 5j). A small gap to the published value is no evidence that the model reads the MEG: with
noise input the same models score 0.0519 on this scorer, and two of the three seeds score higher on noise than on MEG.

### 8. Missing prerequisites and runnability

| | Code | Weights | Licence | Runnable |
|---|---|---|---|---|
| NeuSpeech | public | none released; trained here | Apache-2.0 | yes, after the env lock (section 10) |
| MAD | public | none released; trained here | Apache-2.0 | yes, after the env lock |
| Beam + fill | public | none released; trained here | MIT; Llama 3.2 Community Licence for Llama-3.2-1B (gated) | yes, once an HF account has accepted Meta's terms and its token is in the workspace Key Vault (`hf-token`) |
| NeuGPT | **none**: NeuSpeech/NeuGPT (MIT) has no code at 2026-12-16 | none | MIT (empty) | **no**: missing the code; not registered (docs/COVERAGE.md) |

Also needed, each fetched by `setup_openvocab.sh` unless said otherwise (the names are its variables and those of
`families/lib/workspace.sh`):
- MEG-MASC (OSF, CC0, no login): E4.4's download (`setup.sh data gwilliams2022`), which `setup_openvocab.sh prepare`
  requires.
- The three upstream clones at the commits in `upstream.lock`, with `patches/series` applied.
- Python `PY_WHISPER` (3.12.12; NeuSpeech, MAD) and `PY_UB2T` (3.11.14; Beam + fill) through uv, and the packages
  synced exactly to `lock/listening_meg_whisper.txt` and `lock/listening_meg_ub2t.txt`, from `PYPI_INDEX`,
  `TORCH_CU121_INDEX` and `TORCH_CU126_LINKS`.
- Hugging Face models at pinned revisions: `WB_HF` (whisper-base), `WBEN_HF` (whisper-base.en), `FW_HF`
  (faster-whisper large-v2, for MAD's whisperX labels), `RB_HF` (roberta-large, for BERTScore), `T5_HF` (t5-large) and
  `LLAMA_HF` (Llama-3.2-1B, gated). `hf_fetch.py` checks each file against the hash the Hub reports for that revision;
  Llama-3.2-1B, for E4.15 only, goes through `huggingface_hub` with the Hugging Face token (section 10, item 5d).
  After the whisper env's models are fetched, the setup loads them with Hugging Face offline (item 5d).
- PyAV's own FFmpeg 6.0 build, which `av==11.0.0` is built against: `PYAV_FFMPEG_URL` (PyAV-Org/pyav-ffmpeg release
  6.0.0-1), checked against `PYAV_FFMPEG_SHA256`, the value lock job `amiable_drawer_y23thjdm0w` printed (the release
  lists no digest), with the Ubuntu packages its build and libraries need (`PYAV_FFMPEG_APT`).
- whisperX's VAD model: `VAD_URL` (`whisperx/assets/pytorch_model.bin` at whisperX's tag v3.3.0), checked against
  `VAD_SHA256`, the sha256 whisperX 3.1.3 checks, and stored where 3.1.3 looks for it (`VAD_FILE`, under `TORCH_HOME`;
  section 10, item 5a).
- Ubuntu's `ffmpeg` program, through apt, which whisperX runs to read the story audio: not pinned; the setup logs its
  version.
- NLTK's wordnet, omw-1.4 and punkt (`NLTK_PKGS`), for the METEOR in NeuSpeech's evaluation: no pin and no checksum;
  the setup checks that WordNet loads.

Not fetched by setup: whisperX's English alignment model (torchaudio `WAV2VEC2_ASR_BASE_960H`), which whisperX
downloads from download.pytorch.org into `$TORCH_HOME` at MAD's ASR stage, with no revision or digest check by the
bench. It is not a Hugging Face download, so the offline flags of item 5d do not cover it.

Conflict of interest (docs/for-authors.md): NeuSpeech and MAD (and NeuGPT) are by survey authors Yang and Duan;
Parker Jones, a Beam + fill author, collaborates with the survey authors.

### 9. Compute estimate (estimates, not measurements)

On `a100x8-lp` (8 x A100 80 GB per node, 96 cores, low priority, billed per whole node):

| | per seed, GPU-hours | basis |
|---|---|---|
| NeuSpeech train | 24-72 | paper: about 48 h per model on one H800 with early stopping; our training split is of similar size (two of four stories, sentence units) |
| NeuSpeech test passes (real, noise) | 1 | about 5,000 test sequences, beam 5, batch 4 |
| MAD train | 2-6 | 5 epochs of about 4,200 steps (batch 32) plus about 20 validation passes |
| MAD test passes (real, noise) | 2-4 | about 31,000 windows, beam 5, batch 4 |
| MAD whisperX labels (once) | 0.5 | the four stories' audio |
| Beam + fill train and first test | 8-16 | paper: at most 12 h training on a V100, at most 4 h beam post-processing |
| Beam + fill noise and oov-predicted passes | 5-9 | two more beam post-processings, plus XGBoost on the training predictions |

Node time: node setup about 1 h (E4.4's job `sleepy_shelf_r16n58r25n`: envs, CLI and the 107 GB MEG-MASC download in
54 min) plus about 0.5 h for the two envs and the weights; CPU preprocessing 1-4 h per method, overlapping.

- **The approved run (2026-12-16, issue Synaptext#27): NeuSpeech and MAD in one job** (OPENVOCAB_METHODS unset, its default
  `neuspeech mad`): six seeds on six cards, and MAD's whisperX labels on a seventh. Wall time is NeuSpeech's, as below:
  **29-77 node-hours**, the approved ceiling 77. AZ_TIMEOUT 288000 s (80 h). Beam + fill is not in it (section 10).
- One job, all three methods (OPENVOCAB_METHODS="neuspeech mad beamfill"): nine seeds on eight cards (the ninth starts when a MAD seed
  ends). Wall time is NeuSpeech's: about 1.5 + 2 + (24-72) + 1 = **29-77 node-hours**, i.e. 230-620 GPU-hours billed.
  AZ_TIMEOUT must cover it: 288000 s (80 h).
- Per method, each alone on a node (3 seeds in parallel): NeuSpeech 28-77, MAD 8-15, Beam + fill 12-28 node-hours;
  48-120 in all. One combined job is cheaper.
- Preemption (low priority): NeuSpeech and MAD seeds resume from the newest complete Trainer checkpoint
  (`--resume_from_checkpoint`); a Beam + fill seed trains again. Both upstreams save a checkpoint only after a new
  lowest validation loss (section 4, note), so the newest complete checkpoint is the save after the latest new lowest
  loss, and a preemption costs the training done since that save, which can be many checkpoint intervals (E4.14's seeds
  resumed from `checkpoint-4000`, `checkpoint-3000` and `checkpoint-4000`; section 11). On a resume, patch
  `neuspeech1_04` rebuilds NeuSpeech's early-stopping count from the checkpoint's logged evaluations, and patch `mad_04`
  loads the checkpoint's MAD weights, which upstream's resume does not load (section 10, item 5e). A Beam + fill
  preemption costs one seed (at most about 16 h).

Disk: MEG-MASC 107 GB; each method's preprocessed copy under `$SYNAPTEXT_RUNS` (estimate 50-150 GB for MAD's
windows, less for the others); envs and weights about 40 GB.

### 10. Decisions and open questions (issue OpenUploading/Synaptext#27, or for the authors)

Decided on 2026-12-16 (issue Synaptext#27):

1. GPU budget (section 9): NeuSpeech and MAD in one job on one `a100x8-lp` node, up to 77 node-hours, preemption
   reruns included; the run stops for a new decision if the projection passes 77.
2. Llama-3.2-1B: deferred. Beam + fill (E4.15) stays registered and prepared but is not run until a Hugging Face
   account has accepted Meta's licence and its token is in the workspace Key Vault as `hf-token`. Until then E4.15 is
   marked blocked in docs/experiments.md and docs/COVERAGE.md.
3. Beam + fill's vocabulary file (section 4): pinned to a training story's events file (patch `unlocking_b2t_02`).
   The patch is in the series now, so it is ready when E4.15 runs.
4. MAD: run as the code does (3 s windows at 120 Hz; `whisper-base.en` at evaluation, `whisper-base` in training).
   E4.14's setup differences in `pipeline/experiments.toml` state both against the paper (4 s windows at 100 Hz; one
   model), and `results/index.json` carries both on the experiment's row. The results page shows the evaluation-model
   one and counts the other.

Done:

5. Env locks: resolved on a node by the lock job `sad_ticket_d5cfbt274t` (2026-12-16) and committed:
   `lock/listening_meg_whisper.txt` (234 packages, sha256 2eab17db419a3ca6...) and `lock/listening_meg_ub2t.txt`
   (140, 3b5a0ab5b2d45db8...). MAD's pinned av==11.0.0 has only its source on PyPI; it is built against PyAV's own
   FFmpeg 6.0.0-1 build (`setup_openvocab.sh`, `pyav_ffmpeg`). Their second header line still says `rebuild: bash
   families/listening_meg/setup.sh env`, because the lock helper wrote it before it took the script's name; the files
   are kept byte for byte as the runs used them, and they are built and re-resolved with `setup_openvocab.sh env` and
   `setup_openvocab.sh lock`, the name the next re-resolve writes.

5a. Upstream faults found by the first runs (2026-12-16), fixed without changing a method: NeuSpeech's
   `process_dataset/gwilliams2023_process.py` uses `random` and `torch` without importing them (patch
   `neuspeech1_02`); whisperX 3.1.3's VAD model address no longer serves the file, so `setup_openvocab.sh` fetches the
   same file (sha256 `0b5b3216...`, the one 3.1.3 checks) from whisperX's own repository and `TORCH_HOME` points
   whisperX at it. MAD's code reads files relative to its repository root (`layout.pkl`, the metric scripts and a
   configuration file), so its training runs from that root, as `exp_main.sh` runs it, and patch `mad_02` writes
   each seed's outputs under that seed's directory (`MAD_OUTPUT_ROOT`). Upstream ships a key file used only by the
   unused augmentation client: `--augment_config_path=None` (no augmentation) never calls it, the runs send nothing
   to it, nothing here copies the file, and a failed step's log lines are printed with key-shaped tokens masked.
   MAD's preprocessing makes its speech mels with `hop_length=128` (3750 frames for Whisper's 30 s window), and its
   MMD loss passes them through Whisper's encoder, which takes 3000 frames: transformers 4.39.3, MAD's own pin,
   refuses the call. Patch `mad_03` cuts them to 3000 frames there. A segment is 3 s (375 frames) and the losses read
   the first 400 frames, so only padding is cut. NeuSpeech's `evaluation.py` gives `generate()` no language for English,
   so Whisper detects one per sample and transformers 4.39.3 refuses a batch where they differ; patch `neuspeech1_03`
   passes English and transcribe, the prefix of the training labels. (MAD's evaluation loads the English-only
   whisper-base.en and detects no language.) NeuSpeech's evaluation also scores METEOR and BERTScore: the whisper env
   step fetches NLTK's wordnet, omw-1.4 and punkt (as `families/semantic_fmri/setup.sh` does) and the pinned
   roberta-large, and checks that WordNet loads; the first evaluations stopped on the missing WordNet. MEG-MASC's events files on OSF begin with a UTF-8 byte order mark; the bench reads them as
   utf-8-sig.

Found in the review of the E4.13 and E4.14 runs (2026-12-18, issue Synaptext#27) and changed for later runs; the
committed records stay as they are (section 11):

5b. `save_total_limit`: NeuSpeech's `finetune.py` fixes `save_total_limit=5` (line 246 at 81580dc) and its README's
   command passes none; patch `neuspeech1_01` adds a `--save_total_limit` flag whose default, 5, keeps the published
   behaviour, and E4.13 passes 7 (section 4 and its note: any limit of two or more keeps the step with the lowest
   validation loss when it was saved).
5c. Checkpoint choice, one rule for NeuSpeech and MAD (section 4, note). A complete checkpoint is a `checkpoint-<step>`
   directory that holds `trainer_state.json` (MAD: and `full_model.pth`). The eval stage reads the log history of the
   newest complete `trainer_state.json` and takes the complete checkpoint whose own step has the lowest validation
   loss (on a tie, the earlier step): the saved checkpoint with the lowest validation loss. It stops when two complete
   directories share a step, when there is no complete checkpoint, when that history logs no validation loss, or when
   a logged loss is not finite. When the step with the lowest validation loss was never saved, it does not stop: the
   eval stage prints a line saying so, and the record's per-seed `checkpoint` names the path and step evaluated, the
   validation loss at that step, the step and value of the lowest validation loss logged up to the newest saved
   checkpoint, whether that step was saved, the saved steps and any incomplete directories. A new lowest at MAD's last
   evaluation, after which nothing is saved (it trains a fixed number of epochs), is in no `trainer_state.json`. This
   replaces NeuSpeech's former choice, which passed over an unsaved lowest step without saying so, and MAD's newest
   `full_model.pth`, the rule E4.14's first run (`20261216T153156Z-mad`) used. The MAD aggregate stops unless it finds
   exactly one real and one noise result file per seed.
5d. Hugging Face offline, and the token. Every stage of every method runs with `HF_HUB_OFFLINE`,
   `TRANSFORMERS_OFFLINE`, `HF_DATASETS_OFFLINE` and `HF_EVALUATE_OFFLINE` set to 1 (`run_megmasc_openvocab.base_env`),
   so `from_pretrained` and faster-whisper load the revisions the setup pinned, through the cache's `refs/main`, and
   never the Hub's current one. Upstream's `--local_files_only=False` stays in the commands as upstream gives it;
   `TRANSFORMERS_OFFLINE` overrides it. E4.13 and E4.14's first run ran without these flags (E4.14's second run had
   them); no record holds a model revision. Right after the whisper env's models are fetched, the setup loads, with Hugging Face offline, the
   whisper-base and whisper-base.en processors and models, roberta-large's tokenizer and config, and faster-whisper
   large-v2, which must resolve to the pinned snapshot. whisperX's alignment model is not a Hugging Face download and
   is still fetched at MAD's ASR stage (section 8). The step script reads the Hugging Face token from the Key Vault
   only when Beam + fill is selected and gives it only to `setup_openvocab.sh env E4.15`, which tests that it is set
   without expanding it and unsets it after the Llama download; the run module drops `HF_TOKEN` and
   `HUGGING_FACE_HUB_TOKEN` from the environment it hands to upstream. Upstream's output is masked as it is written to
   the log files (`sk-` keys and `hf_` tokens), so the failure tail, the pipeline's failure report and the job's
   progress lines all show masked text.
5e. Resume. Patch `neuspeech1_04`: on `--resume_from_checkpoint`, transformers 4.39.3 loads the checkpoint's Trainer
   state, its log history included, before it calls the callbacks' `on_train_begin`, while patch `neuspeech1_01`'s
   early-stopping count lives only in the process. The patch replays the logged validation losses through the same
   rule, so a resumed seed has the count an uninterrupted run had at that checkpoint; a fresh run is unchanged, and
   `neuspeech1_01` stays byte for byte as the E4.13 record names it. Patch `mad_04`: MAD's `finetune.py` replaces the
   Trainer's checkpoint loading with a no-op (`utils/model_utils.py`) and loads no weights for
   `--resume_from_checkpoint`, so a resumed run went on from the checkpoint's optimizer, scheduler and step with the
   model as initialised at the start of training (Whisper's pretrained weights and a newly initialised brain module).
   The patch loads the checkpoint's `full_model.pth` into the model (strict) before training resumes. E4.14's
   first run was resumed without it (section 11). Both patches come last in their clone's line of
   `patches/series`, and later records name them.
5f. MAD's whisperX labels. Upstream's `asr_pipeline.py` writes one `wav16/<stem>_16kHz.wav` and one
   `transcription/<stem>_16kHz.json` per input `.wav`, creates `transcription/` with its first file, writes each JSON
   in place and skips nothing, so the former test, that `transcription/` exists, passed after a cut-off run. The ASR
   stage now checks one complete WAV and one parseable transcription (a language, and segments with words) per input;
   when any is missing it runs upstream again over all inputs, checks again and stops if outputs are still missing.
   MAD's prepare stage stops on incomplete labels too, which covers an ASR stage a pipeline marked done before this
   check.
5g. Split manifest. Section 2 says the manifest stops when a story's recordings carry different word sequences; it
   only listed them (`recordings_with_another_word_sequence`) and went on. It now stops with an error that names the
   story, the recordings whose sequences differ and the recording the text is taken from, and no stimulus words. The
   key stays, always an empty list, so a rerun's manifest and its sha256 are unchanged.
5h. Record fields. The train and eval stages write per seed `stage_train.json` and `stage_eval.json` after upstream
   exits 0 (device; the granted card, with its model when visible; start and end; seconds; attempts and the checkpoint
   resumed from, each attempt logged before it starts; the torch, transformers and peft versions of the method's env;
   for the test passes also the sha256 of the `test.jsonl` scored). The aggregate stage stops for a seed without both
   and writes `device`, `gpu` (per seed, train and eval), `upstream_env`, `wall_secs` (first training start to last
   test pass end), `seed_invocations` and `aggregate` (its own CPU step). It also counts participants from the scored
   units: `split/test.jsonl` holds one row per scored unit, in upstream's output order, with its participant and MEG
   segment. The aggregate checks the number of rows, that each reference matches its row's sentence on letters and
   digits, and that each segment belongs to the test story's task, and writes `n_participants`, `subjects`,
   `test_units` (units by participant and by recording, the test story's recordings with and without units, and for
   NeuSpeech the sequences per recording in the manifest) and, when a participant has no unit, `excluded_recordings`
   with the reason. It also checks that every seed scored the current `test.jsonl` and that the noise pass's
   references equal the real pass's. `pipeline/published/targets.csv` and the pages' n column are unchanged.
5i. MAD's BLEU-1 (2026-12-28; sections 5 and 7, notes). The aggregate stage scores MAD's texts with `mad_bleu.py` in
   MAD's env too and compares the corpus value, `bleu1_corpus_notebook`, with the target. The `bleu-1` that upstream's
   `evaluation.py` saved stays in `upstream_own_metrics`, and the summary names it `bleu1_sentence_mean_upstream`. The
   run stops when the target registers another metric than the one compared.
5j. E4.14's saved texts scored again (2026-12-29; `azure_mad_bleu_rescore.sh`, no model run): each seed's texts of run
   `20261218T124207Z-mad`, real and noise input, and upstream's `final_result.jsonl`, each with both aggregations and
   both text preparations (`mad_bleu.py`). The record, `20261229T030004Z-mad-bleu-rescore`, names the run in
   `rescored_from`. The step first checks that it gets the run's own two values back (difference 0), and that
   `final_result.jsonl` gives the notebook's 0.0694.

Open:

6. Beam + fill's MEG-MASC comparison: which validation/test assignment produced its paper's values (Appendix D caption
   vs code)? A question for the authors.
7. Experiment ids: E4.13 and E4.14 are fixed, since their records carry them; E4.15 may still be renumbered if
   another PR takes it first.

### 11. Runs

- **E4.13 (NeuSpeech)**: run `20261217T084340Z-neuspeech`, job `bubbly_pump_cv1df23rl8` (bench commit `a0ec072c`).
  Each of the three seeds trained once, in about 48 minutes, with no checkpoint resume, so patience 5 counted from the
  first evaluation (the early-stopping callback of patch `neuspeech1_01` keeps its count in memory only; patch
  `neuspeech1_04` rebuilds it on a resume in later runs). Each seed evaluated `checkpoint-2000`, its saved checkpoint
  with the lowest validation loss; the record does not say whether the step with the lowest validation loss was saved
  (later records do, section 10, item 5c). Note (2026-12-28): two fields of this record describe the sequence end
  wrongly. `split_units.test` says the MEG is cut "from its first to its last gold word onset", and
  `test_time_information` says "start and end from the word onsets". The MEG runs to the last word's gold offset
  (section 3, note).
- **E4.14 (MAD)**: run `20261216T153156Z-mad`, written by job `silly_frog_jqqrrgjnqc` (bench commit `3aefcb40`). It
  resumed all three seeds from the Trainer checkpoints on the state of an earlier job of the same run,
  `crimson_wolf_rqxg1k7b3z` (bench commit `fb2f5cae`), which a low-priority node lost after about 4 h of training: seed
  42 from `checkpoint-4000`, seed 43 from `checkpoint-3000` and seed 44 from `checkpoint-4000`. MAD trains a fixed 5
  epochs, so the resume does not change when it stops. Upstream's resume loads no model weights (section 10, item 5e),
  so each seed went on from its checkpoint's optimizer, scheduler and step with the model as initialised at the start of
  training. The run evaluated each seed's newest `full_model.pth`, which is the save one evaluation after its lowest
  logged validation loss (section 4, note). Seed 42's (`checkpoint-8000`) is in an output directory the later job
  started at 12:38Z: that model was trained from the initial weights, from step 4000 to step 8000 after the resume.
  Those of seeds 43 and 44 (`checkpoint-3000`, `checkpoint-4000`) are in output directories the earlier job started at
  05:08Z and 05:09Z: the earlier job wrote them before the preemption. The measured values stand as measured; in later
  runs patch `mad_04` loads the checkpoint's weights on a resume. Between the two commits MAD's code, patches and pins
  did not change (the setup step gained NeuSpeech's evaluation data). Training in the later job took 4 h 33 min to 4 h
  46 min per seed, the test passes about 1.5 h.
- **E4.14 (MAD), second run (2026-12-18)**: run `20261218T124207Z-mad`, job `quirky_arm_sfcxn3jrvq` (bench commit
  `31e724bf`), MAD only. It was run again because the first run's seeds went on without their model weights after the
  resume (above). No seed was preempted: each trained once, in 5 h 37 min to 5 h 41 min, and its test passes took
  1 h 16 min to 1 h 25 min. The eval stage took, per seed, the saved checkpoint with the lowest validation loss:
  `checkpoint-16000`, `checkpoint-4000` and `checkpoint-12000` (seeds 42, 43, 44). In every seed the step with the
  lowest validation loss logged up to the newest saved checkpoint (15000, 13000, 11000) was not saved, since upstream
  saves a checkpoint one evaluation after a new lowest (section 4, note); the record's per-seed `checkpoint` names both.
  By that save rule no later evaluation before step 21000 was lower; the last evaluation, at step 21000, is in no saved
  checkpoint (section 10, item 5c). The pages show this run; the first run's record stays under
  `results/listening_meg/mad_megmasc_story/`. The second run's comparison with the paper is in
  `20261229T030004Z-mad-bleu-rescore`, job `helpful_shirt_vdhkqdpvl0` (bench commit `0260a267`, section 10, item 5j).
- **Node-hours**: at most 32.7 for the first runs of both, failed setup attempts included (the sum of the jobs'
  wall-clock times on `a100x8-lp`, queued time after preemptions included), and 8.6 for E4.14's second run (its job's
  wall-clock time on the node, 11:40Z to 20:15Z): at most 41.3 of the approved 77.
- The values, with their controls and per-seed spread, are on [`results/README.md`](../../results/README.md); the
  records under `results/listening_meg/neuspeech_megmasc_story/` and `results/listening_meg/mad_megmasc_story/` hold
  every per-seed value.
