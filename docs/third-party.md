# Third-party code, data and models

<!-- description: Licences and terms of the upstream code, patches, datasets and pretrained models Synaptext uses; none is relicensed or redistributed here. -->
<!-- nav: Third-party code and data -->

Synaptext's own code is licensed under Apache-2.0 ([LICENSE](../LICENSE)) and its result records under CC BY 4.0
([LICENSES/CC-BY-4.0.txt](../LICENSES/CC-BY-4.0.txt)). Everything listed on this page keeps its own terms; nothing here is relicensed.
[REUSE.toml](../REUSE.toml) gives the licence of every file in this repository.

## Upstream code

Each upstream repository is fetched at the commit pinned in `families/<family>/upstream.lock` and is not copied into
this repository. Where a run needs a change, the change is a patch file in `families/<family>/patches/`, applied to
a fresh copy of the upstream code; for HuthLab/semantic-decoding it is span edits instead, and for NeuSpeech/EEG-To-Text
a path map at run time. A patch holds lines of the upstream code as well as ours, so it carries the upstream's
terms. The patches of three upstreams with no licence file are not in the public release (status "not
distributed"). For HuthLab/semantic-decoding the release holds the same changes as span edits, which carry no line
of upstream code; see [HuthLab changes](#huthlab-changes-semantic_fmri).

| Upstream | Pinned commit | Family | Licence at the pinned commit | Patch files | Status |
|---|---|---|---|---:|---|
| [HuthLab/semantic-decoding](https://github.com/HuthLab/semantic-decoding) | `6b25dd5` | semantic_fmri | no licence file | 6 | span edits, no upstream line; the patches are not distributed |
| [Neuroprosthetics-Lab/nejm-brain-to-text](https://github.com/Neuroprosthetics-Lab/nejm-brain-to-text) | `980a5b7` | attempted_speech | no licence file | 4 | not distributed in the public release; not needed by any record |
| [cffan/neural_seq_decoder](https://github.com/cffan/neural_seq_decoder) | `e01c313` | attempted_speech | no licence file | 1 | not distributed in the public release; not needed by any record |
| [fwillett/speechBCI](https://github.com/fwillett/speechBCI) | `522a960` | attempted_speech | no licence file | 0 | fetched at run time only |
| [NeuSpeech/EEG-To-Text](https://github.com/NeuSpeech/EEG-To-Text) | `0158240` | reading_eeg | no licence file | 0 | fetched at run time only |
| [MikeWangWZHL/EEG-To-Text](https://github.com/MikeWangWZHL/EEG-To-Text) | `a07cf91` | reading_eeg | no licence file | 0 | fetched at run time only |
| [justin-xzliu/GLIM](https://github.com/justin-xzliu/GLIM) | `e1f202c` | reading_eeg | CC BY-NC-SA 4.0 | 0 | fetched at run time only (non-commercial, share-alike) |
| [facebookresearch/brainmagick](https://github.com/facebookresearch/brainmagick) | `1aa77d2` | listening_meg | CC BY-NC 4.0 | 3 | patches under CC BY-NC 4.0 (non-commercial) |
| [neural-processing-lab/frozen-pnpl](https://github.com/neural-processing-lab/frozen-pnpl) | `dc85ce0` | listening_meg | BSD-3-Clause | 1 | patch under BSD-3-Clause |
| [neural-processing-lab/libribrain-experiments](https://github.com/neural-processing-lab/libribrain-experiments) | `08e4d8f` | listening_meg | BSD-3-Clause | 1 | patch under BSD-3-Clause |
| [neural-processing-lab/MEG-XL](https://github.com/neural-processing-lab/MEG-XL) | `97da041` | listening_meg | MIT | 2 | patches under MIT |
| [neural-processing-lab/SimpleB2T](https://github.com/neural-processing-lab/SimpleB2T) | `51ef953` | listening_meg | MIT | 0 | fetched at run time only; its `simpleb2t/vendor/` model code is CC BY-NC 4.0 (non-commercial) |
| [NeuSpeech/NeuSpeech1](https://github.com/NeuSpeech/NeuSpeech1) | `81580dc` | listening_meg | Apache-2.0 | 4 | patches under Apache-2.0 |
| [NeuSpeech/MAD-MEG2text](https://github.com/NeuSpeech/MAD-MEG2text) | `aec547d` | listening_meg | Apache-2.0 | 4 | patches under Apache-2.0 |
| [neural-processing-lab/unlocking-b2t](https://github.com/neural-processing-lab/unlocking-b2t) | `175d8a7` | listening_meg | MIT | 2 | patches under MIT |
| [neuralinterfacinglab/SingleWordProductionDutch](https://github.com/neuralinterfacinglab/SingleWordProductionDutch) | `cfb5636` | intracranial | MIT | 1 | patch under MIT |
| [cronelab/delayed-speech-synthesis](https://github.com/cronelab/delayed-speech-synthesis) | `643d7d4` | intracranial | MIT | 2 | patches under MIT |
| [xiph/LPCNet](https://github.com/xiph/LPCNet) | `2159b4f` | intracranial | BSD-3-Clause | 0 | fetched at run time only |
| [facebookresearch/universal-brain](https://github.com/facebookresearch/universal-brain) | `8c70c63` | foundation | MIT | 0 | fetched at run time only |
| [facebookresearch/neuroai](https://github.com/facebookresearch/neuroai) | `d275466` | foundation | MIT | 0 | fetched at run time only |

The full commits are in each family's `upstream.lock`. "No licence file" means the repository had no licence file at
the pinned commit and its README states no licence. The status column says how this release handles our changes:
"span edits, no upstream line" (the release holds them as span edits, and not the patches), "not distributed in the
public release" (the patch files are counted and listed here, and kept in the project's development repository, but
this release does not hold them), or "fetched at run time only" (no change is needed). No upstream author has been
asked for permission yet. We intend to ask the HuthLab/semantic-decoding authors for permission to publish our
patches, and this column will say so when the request is sent and when it is answered. NeuSpeech/EEG-To-Text needs
no patch: `families/reading_eeg/upstream_shim.py` maps the four pickle paths its scripts open to the ones the bench
prepares, at run time.

`families/inner_speech_eeg` has no external upstream: its code was written by the repository's maintainer and is
released under Apache-2.0, like the rest of Synaptext's code.

### What these terms mean for you

- **No licence file** (HuthLab, Neuroprosthetics-Lab, cffan, fwillett, NeuSpeech/EEG-To-Text, MikeWangWZHL): the
  upstream code is all rights reserved by its authors. This release holds none of it: their code is fetched from
  GitHub at the pinned commit when a method runs, and a run uses it under its authors' terms. Our changes to the
  HuthLab code are span edits, which hold only our text and are Apache-2.0 like the rest of Synaptext's code; they
  license nothing of the upstream's. One exception: edit 0006 moves `train_EM.py`'s two-line residual covariance into
  a function of `utils_ridge/ridge.py`, so it restates those two lines (`resids = hresp - hstim.dot(wt)` and
  `resids.T.dot(resids)`, with `bs_weights` renamed `wt`).
- **Non-commercial** (brainmagick under CC BY-NC 4.0; GLIM under CC BY-NC-SA 4.0): our three brainmagick patches are
  under CC BY-NC 4.0, as the code they change. GLIM is fetched at run time and not patched; `glim_shim.py` is ours.
  Neither may be used commercially under those licences.
- **Permissive** (BSD-3-Clause, MIT, Apache-2.0): the patches keep the upstream's licence and its copyright notice.
  NeuSpeech/NeuSpeech1 and NeuSpeech/MAD-MEG2text are Apache-2.0 upstreams, so their patches are Apache-2.0 under
  those projects' terms. neural-processing-lab/unlocking-b2t is an MIT upstream, so its two patches are MIT and keep
  its copyright notice.

Synaptext's own Apache-2.0 licence covers its own code only. A run of a method uses that method's code under its own
terms.

### HuthLab changes (semantic_fmri)

The six patches to HuthLab/semantic-decoding (`0001` to `0006`, listed below) are not in this release: they hold lines
of that repository's code, which has no licence file. We intend to ask its authors for permission to publish them.
The release holds the same changes as span edits in `families/semantic_fmri/edits/` ([span-edits.md](span-edits.md)),
one edit file per patch:

- **What an edit file holds.** Each edit names a file of the upstream, a range of its lines and the sha256 of their
  bytes, then gives our replacement text for parts of those lines. Where we changed part of a line, the edit holds
  only the changed characters. The tests fetch the pinned commit and check that no whole line of the upstream file an
  edit changes appears in its text. The GPU ridge, `families/semantic_fmri/ridge_torch.py`, is our own file, and the
  last edit file adds it to the upstream tree.
- **How it is applied.** `families/semantic_fmri/setup.sh` `prepare` fetches the upstream at the pinned commit, as
  before, and applies `edits/series` to it with `synaptext _span_edits apply`. That checks the sha256 of every
  upstream passage it changes, and of each changed file before and after, and stops without writing anything when
  one differs.
- **What it gives.** The same files, byte for byte, as `git apply` of the six patches: the project's development
  repository, which keeps the patches, checks this in its tests. The records under `results/semantic_fmri/` name the
  patches they ran (`patches`); the edit file with the same name stands for each.

So E5.2-E5.6 can be set up and run from this release (`synaptext measure E5.x`). A tree with neither a whole set of
edit files nor a whole set of patches stops at `setup.sh` `env`, `data` or `prepare` with exit 3 and a message pointing
here. The edit files are ours alone and are licensed under Apache-2.0. They do not license the upstream code: a run
uses that code as fetched from GitHub, under its authors' terms.

The Neuroprosthetics-Lab and cffan patches (attempted_speech) are not in this release either. No run record used
them: the attempted-speech experiments have not been run.

### Patch files

The patch files of the development repository. A row that says "not in this release" lists files this release does
not hold (status above); for HuthLab/semantic-decoding it holds `families/semantic_fmri/edits/` instead.

| Upstream | Files |
|---|---|
| HuthLab/semantic-decoding | not in this release: `families/semantic_fmri/patches/0001-config-cpu-default-and-output-dirs.patch`, `0002-utils_eval-wer-join-words.patch`, `0003-evaluate-story-score-mean-keep-nulls.patch`, `0004-evaluate-null-required.patch`, `0005-run_decoder-perceived-movie-typo.patch`, `0006-ridge-on-the-GPU-in-float64-torch-no-fit-decode-or-e.patch` |
| Neuroprosthetics-Lab/nejm-brain-to-text | not in this release: `families/attempted_speech/patches/b2t25_download_data_bearer_token.patch`, `b2t25_evaluate_redis_port.patch`, `b2t25_lm_build_jobs.patch`, `b2t25_rnn_args_gpu0.patch` |
| cffan/neural_seq_decoder | not in this release: `families/attempted_speech/patches/cffan_local_paths.patch` |
| facebookresearch/brainmagick | `families/listening_meg/patches/brainmagick_02_brennan_nemar.diff`, `brainmagick_03_e45_controls.diff`, `brainmagick_emulate_gpus.diff` |
| neural-processing-lab/frozen-pnpl | `families/listening_meg/patches/frozen_pnpl_readonly_stats.diff` |
| neural-processing-lab/libribrain-experiments | `families/listening_meg/patches/libribrain_experiments_validation.diff` |
| neural-processing-lab/MEG-XL | `families/listening_meg/patches/megxl_02_synthetic_input.diff`, `megxl_resume_rope.diff` |
| NeuSpeech/NeuSpeech1 | `families/listening_meg/patches/neuspeech1_01_paths_seed.diff`, `neuspeech1_02_missing_imports.diff`, `neuspeech1_03_eval_language.diff`, `neuspeech1_04_resume_early_stop.diff` |
| NeuSpeech/MAD-MEG2text | `families/listening_meg/patches/mad_01_paths_seed.diff`, `mad_02_output_root.diff`, `mad_03_encoder_mel_length.diff`, `mad_04_resume_weights.diff` |
| neural-processing-lab/unlocking-b2t | `families/listening_meg/patches/unlocking_b2t_01_configs_outputs.diff`, `unlocking_b2t_02_pinned_vocabulary.diff` |
| neuralinterfacinglab/SingleWordProductionDutch | `families/intracranial/patches/0001-reconstruction_minimal-PCA-and-regression-on-the-GPU.patch` |
| cronelab/delayed-speech-synthesis | `families/intracranial/patches/angrick-0001-decode_online-ZMQ-port-from-the-config.patch`, `angrick-0002-development_amplifier-port-option.patch` |

## Vendored code

`docs/site/vendor/d3/` is d3 7.9.0 under the ISC licence, with its licence file beside it.

## Software dependencies

None of these is copied into this repository: each is installed from its registry, under its own licence.

- **The `synaptext` binary** is built from the crates in `crates/bench-cli/Cargo.lock`, so the release binaries and the
  wheel include them. [`crates/bench-cli/deny.toml`](../crates/bench-cli/deny.toml) lists the licences they may use,
  all permissive: Apache-2.0, MIT, BSD, ISC, Zlib, BSL-1.0, Unicode-3.0, and CDLA-Permissive-2.0 for the Mozilla root
  certificates in `webpki-roots`. `cargo deny` checks every crate against that list (`tests/deps_audit_azure.sh`,
  [ci.md](ci.md)).
- **The core Python env** (`synaptext setup core`) installs the packages in `pyproject.toml` and what they require
  from PyPI into the user's workspace. Most are under BSD, MIT or Apache-2.0 licences. Two packages that the
  scientific stack pulls in are under the Mozilla Public License 2.0:
  - `certifi` (the Mozilla root certificates, MPL-2.0);
  - `tqdm` (MPL-2.0 AND MIT).

  MPL-2.0 applies file by file: whoever distributes those files must keep their source available under MPL-2.0.
  The bench installs them unchanged from PyPI and distributes none of them.
- **The `synaptext` wheel** has no Python dependencies; [maturin](https://www.maturin.rs/) (MIT OR Apache-2.0) builds
  it.

`chrono`, which the CLI uses to format and parse UTC timestamps, is marked unmaintained by RustSec
(RUSTSEC-2026-0543). That advisory reports no vulnerability, and no version fixes it. The CLI keeps `chrono` for
v0.1.0 and is to move to `jiff` or `time` after it; until then `deny.toml` ignores that one advisory, with its reason.

### Known advisories

`tests/deps_audit_azure.sh` audits the core env on the Python that `synaptext setup core` uses (3.11; the container
images use it too), and fails on any advisory there. `pyproject.toml` also allows Python 3.10, where one package has
known advisories that no release for that Python fixes:

- **Pillow 12.3.0.** The newest Pillow that installs on Python 3.10 is 12.3.0. The audit finds 42 advisories against
  it (pip-audit, 2026-12-12), published in 2026, all in Pillow's image file decoders (TIFF, JPEG, PDF, GIF, PNG and
  others) and all fixed in Pillow 13.0.0, which needs Python 3.11. Pillow arrives through matplotlib, which MNE requires. Synaptext's code and tests
  never import Pillow and open no image files, so no code path of ours reaches those decoders. An env built by
  `synaptext setup core` gets Pillow 13.0.0. If you build the core env yourself on Python 3.10, do not open untrusted
  images in it.

The method families' own environments (`families/*/lock/`) run the authors' code under the authors' terms (above);
this repository does not distribute them. The audit lists their known advisories without failing; the security
notes ([SECURITY.md](../.github/SECURITY.md)) say what they mean.

The env of the listening family's E4.13 and E4.14 (`families/listening_meg/setup_openvocab.sh`) also takes two
native pieces from outside PyPI. One is PyAV's own FFmpeg 6.0 build (PyAV-Org/pyav-ffmpeg release 6.0.0-1, checked
by sha256), which `av==11.0.0` (PyAV, BSD-3-Clause) is compiled against. That build is configured with
`--enable-gpl --enable-version3`, so its FFmpeg libraries are under the GNU GPL version 3 or later; the pyav-ffmpeg
repository has no licence file. The other is Ubuntu's `ffmpeg` package, which whisperX runs to read audio. Both are
installed on the machine that runs the experiment; this repository distributes neither.

## Data

This repository redistributes no data. Each dataset is downloaded from its host onto the machine that runs the
experiment, and is used under the terms its host states. When an experiment is run with one command, Synaptext
shows the dataset's size and the terms line recorded in `pipeline/datasets/<name>.toml`, and asks before it
downloads. Check the host page for the terms that apply to you; several of these datasets restrict commercial use.

| Dataset | Family | Host page (terms) | Terms as recorded | Paper |
|---|---|---|---|---|
| Nieto et al. 2022, inner speech EEG | inner_speech_eeg | [OpenNeuro ds003626](https://openneuro.org/datasets/ds003626) | CC0 | [doi:10.1038/s41597-022-01147-2](https://doi.org/10.1038/s41597-022-01147-2) |
| ZuCo 1.0 | reading_eeg | [OSF q3zws](https://osf.io/q3zws/); most files come from the Hugging Face copy [usst-ziyi/ZuCo1.0](https://huggingface.co/datasets/usst-ziyi/ZuCo1.0) | not yet confirmed | [doi:10.1038/sdata.2018.291](https://doi.org/10.1038/sdata.2018.291) |
| ZuCo 2.0 | reading_eeg | [OSF 2urht](https://osf.io/2urht/); most files come from the Hugging Face copy [usst-ziyi/ZuCo2.0](https://huggingface.co/datasets/usst-ziyi/ZuCo2.0) | not yet confirmed | [arXiv:1912.00903](https://arxiv.org/abs/1912.00903) |
| LeBel et al. 2023 and Tang et al. 2023 | semantic_fmri | [OpenNeuro ds003020](https://openneuro.org/datasets/ds003020), [OpenNeuro ds004510](https://openneuro.org/datasets/ds004510); the three archives linked from the [HuthLab/semantic-decoding](https://github.com/HuthLab/semantic-decoding) README | CC0 (OpenNeuro); the three archives state no licence | [doi:10.1038/s41597-023-02437-z](https://doi.org/10.1038/s41597-023-02437-z), [doi:10.1038/s41593-023-01304-9](https://doi.org/10.1038/s41593-023-01304-9) |
| Gwilliams et al. MEG-MASC | listening_meg | [OSF ag3kj](https://osf.io/ag3kj/), [h2tzn](https://osf.io/h2tzn/), [u5327](https://osf.io/u5327/) | CC0 per OSF, not yet confirmed | [doi:10.1038/s41597-023-02752-5](https://doi.org/10.1038/s41597-023-02752-5) |
| LibriBrain 2025 | listening_meg | [Hugging Face pnpl/LibriBrain](https://huggingface.co/datasets/pnpl/LibriBrain) | CC BY-NC 4.0 (non-commercial) | [arXiv:2506.02098](https://arxiv.org/abs/2506.02098) |
| Brennan & Hale 2019 EEG | listening_meg, foundation | [NEMAR nm000180](https://doi.org/10.82901/nemar.nm000180); [Deep Blue Data](https://doi.org/10.7302/Z29C6VNH); copies of Deep Blue's `AliceChapterOne-EEG.csv` and `proc.zip` from [SeanNobel/speech-decoding](https://github.com/SeanNobel/speech-decoding) at `1a4c61d` | CC BY 4.0 | [doi:10.1371/journal.pone.0207741](https://doi.org/10.1371/journal.pone.0207741) |
| DECOMEG, EEG part (Lévy et al. 2026) | foundation | [Hugging Face bcbl190626/SpanishBCBL](https://huggingface.co/datasets/bcbl190626/SpanishBCBL) | CC BY-NC 4.0 (non-commercial) | families/foundation/SPEC.md |
| Willett et al. 2023 (Brain-to-Text '24) | attempted_speech | [Dryad](https://doi.org/10.5061/dryad.x69p8czpq) | CC0 | [doi:10.1038/s41586-023-06377-x](https://doi.org/10.1038/s41586-023-06377-x) |
| Card et al. 2024 (Brain-to-Text '25) | attempted_speech | [Dryad](https://doi.org/10.5061/dryad.dncjsxm85) | CC0 | [doi:10.1056/NEJMoa2314132](https://doi.org/10.1056/NEJMoa2314132) |

The "Terms as recorded" column is the `license` line of each dataset's `pipeline/datasets/<name>.toml`; "not yet
confirmed" means no licence statement has been located on the host page. We thank the creators of these datasets
and the hosts that keep them available.

## Models

Pretrained models and tokenizers that the upstream code loads are downloaded at run time from their hosts and used
under their own terms. None is stored in this repository. The foundation family's checkpoints are under CC BY-NC 4.0
(non-commercial), and w2v-BERT 2.0 is under MIT ([families/foundation/SPEC.md](../families/foundation/SPEC.md),
section 9); each record names the checkpoint, its revision and its licence. The intracranial family's E10.2 builds
the LPCNet vocoder (xiph/LPCNet, BSD-3-Clause) with the pretrained weights its build script names
(`lpcnet_data-72061bc.tar.gz` from media.xiph.org), checked against the sha256 in `families/intracranial/setup.sh`.
The listening family's E4.15 (Beam + fill, not yet run) rescores and fills its beams with meta-llama/Llama-3.2-1B,
which is under the Llama 3.2 Community License and gated on Hugging Face: the account that downloads it must accept
Meta's terms first (`families/listening_meg/setup_openvocab.sh`).

The listening family's E4.13 and E4.14 load openai/whisper-base and openai/whisper-base.en (Whisper's README
releases its code and weights under MIT), Systran/faster-whisper-large-v2 for MAD's whisperX labels, and
FacebookAI/roberta-large for the BERTScore in NeuSpeech's evaluation; E4.15 also loads google-t5/t5-large. Each is
fetched at the revision pinned in `families/listening_meg/setup_openvocab.sh` and used under its model card's terms.
whisperX 3.1.3 needs its voice-activity model, which its download address no longer serves; the setup fetches the
same file from whisperX's repository (`whisperx/assets/pytorch_model.bin` at tag v3.3.0) and checks the sha256
whisperX 3.1.3 expects. That repository is BSD-2-Clause and credits pyannote-audio for its voice-activity model; it
states no separate licence for the weights. whisperX downloads its English alignment model (torchaudio's
`WAV2VEC2_ASR_BASE_960H`) itself at MAD's labelling stage, under that model's terms; the setup does not fetch it.
