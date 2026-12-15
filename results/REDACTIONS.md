# Redactions

The run records name the machines and workspaces their runs used. Before publication, the names of internal
infrastructure (hosts, workspace paths, the cloud workspace, home directories) and of internal roles were
replaced in them by tokens in angle brackets, such as `<host>`. Measured values, ids and hashes are
unchanged. Each replacement, by file and token:

| File | Token | Replacements |
|---|---|---:|
| `results/inner_speech_eeg/eegnet_h4/20261204T023726Z-h4.json` | `<host>` | 1 |
| `results/inner_speech_eeg/eegnet_h4/20261204T023726Z-h4.json` | `<workspace>` | 1 |
| `results/inner_speech_eeg/riemann_lr_h1/20261203T232341Z-h1.json` | `<host>` | 1 |
| `results/inner_speech_eeg/riemann_lr_h1/20261203T232341Z-h1.json` | `<workspace>` | 1 |
| `results/inner_speech_eeg/riemann_lr_h11/20261204T015032Z-h11.json` | `<host>` | 1 |
| `results/inner_speech_eeg/riemann_lr_h11/20261204T015032Z-h11.json` | `<workspace>` | 1 |
| `results/inner_speech_eeg/riemann_lr_h12/20261204T022237Z-h12.json` | `<host>` | 1 |
| `results/inner_speech_eeg/riemann_lr_h12/20261204T022237Z-h12.json` | `<workspace>` | 1 |
| `results/inner_speech_eeg/riemann_lr_h2/20261204T043240Z-h2.json` | `<host>` | 1 |
| `results/inner_speech_eeg/riemann_lr_h2/20261204T043240Z-h2.json` | `<workspace>` | 1 |
| `results/inner_speech_eeg/riemann_lr_h3/20261204T045857Z-h3.json` | `<host>` | 1 |
| `results/inner_speech_eeg/riemann_lr_h3/20261204T045857Z-h3.json` | `<workspace>` | 1 |
| `results/inner_speech_eeg/riemann_lr_h6/20261204T050143Z-h6.json` | `<host>` | 1 |
| `results/inner_speech_eeg/riemann_lr_h6/20261204T050143Z-h6.json` | `<workspace>` | 1 |
| `results/inner_speech_eeg/riemann_lr_h7/20261204T025219Z-h7.json` | `<host>` | 1 |
| `results/inner_speech_eeg/riemann_lr_h7/20261204T025219Z-h7.json` | `<workspace>` | 1 |
| `results/listening_meg/libribrain_phoneme/20261204T103150Z-phoneme-smoke.json` | `<host>` | 1 |
| `results/listening_meg/libribrain_phoneme/20261204T103150Z-phoneme-smoke.json` | `<workspace>` | 1 |
| `results/listening_meg/libribrain_speech/20261204T103047Z-speech-smoke.json` | `<host>` | 1 |
| `results/listening_meg/libribrain_speech/20261204T103047Z-speech-smoke.json` | `<workspace>` | 1 |
| `results/listening_meg/libribrain_speech/20261204T103328Z-speech.json` | `<host>` | 1 |
| `results/listening_meg/libribrain_speech/20261204T103328Z-speech.json` | `<workspace>` | 1 |
| `results/reading_eeg/disjoint_split_e25/20261208T224706Z-e25.json` | `<host>` | 1 |
| `results/reading_eeg/eeg_to_text_wang_e22/20261204T131905Z-e22.json` | `<host>` | 1 |
| `results/reading_eeg/eeg_to_text_wang_e22/20261204T131905Z-e22.json` | `<workspace>` | 11 |
| `results/reading_eeg/neuspeech_e24/20261208T224706Z-e24.json` | `<host>` | 1 |
| `results/semantic_fmri/tang2023_controls/20261210T035537Z-controls-s2.json` | `<cloud-workspace>` | 1 |
| `results/semantic_fmri/tang2023_controls/20261210T041758Z-controls-s3.json` | `<cloud-workspace>` | 1 |
| `results/semantic_fmri/tang2023_controls/20261210T103739Z-controls-s2-seed3.json` | `<cloud-workspace>` | 1 |
| `results/semantic_fmri/tang2023_controls/20261210T103739Z-controls-s2-seed3.json` | `<reviewer>` | 1 |
| `results/semantic_fmri/tang2023_controls/20261210T104131Z-controls-s2-seed1.json` | `<cloud-workspace>` | 1 |
| `results/semantic_fmri/tang2023_controls/20261210T104131Z-controls-s2-seed1.json` | `<reviewer>` | 1 |
| `results/semantic_fmri/tang2023_controls/20261210T104803Z-controls-s2-seed2.json` | `<cloud-workspace>` | 1 |
| `results/semantic_fmri/tang2023_controls/20261210T104803Z-controls-s2-seed2.json` | `<reviewer>` | 1 |
| `results/semantic_fmri/tang2023_controls/20261210T145029Z-controls-s3-seed2.json` | `<cloud-workspace>` | 1 |
| `results/semantic_fmri/tang2023_controls/20261210T145029Z-controls-s3-seed2.json` | `<reviewer>` | 1 |
| `results/semantic_fmri/tang2023_controls/20261210T145053Z-controls-s3-seed3.json` | `<cloud-workspace>` | 1 |
| `results/semantic_fmri/tang2023_controls/20261210T145053Z-controls-s3-seed3.json` | `<reviewer>` | 1 |
| `results/semantic_fmri/tang2023_controls/20261210T145219Z-controls-s3-seed1.json` | `<cloud-workspace>` | 1 |
| `results/semantic_fmri/tang2023_controls/20261210T145219Z-controls-s3-seed1.json` | `<reviewer>` | 1 |
| `results/semantic_fmri/tang2023_controls/20261211T174158Z-controls-s1-seed1.json` | `<reviewer>` | 1 |
| `results/semantic_fmri/tang2023_controls/20261211T174158Z-controls-s1-seed2.json` | `<reviewer>` | 1 |
| `results/semantic_fmri/tang2023_controls/20261211T192824Z-controls-s1-seed3.json` | `<reviewer>` | 1 |
| `results/semantic_fmri/tang2023_decoder_s1/20261204T132941Z-tang2023-s1.json` | `<host>` | 2 |
| `results/semantic_fmri/tang2023_decoder_s1/20261204T132941Z-tang2023-s1.json` | `<workspace>` | 14 |
| `results/semantic_fmri/tang2023_decoder_s2/20261209T050232Z-tang2023-s2.json` | `<cloud-workspace>` | 1 |
| `results/semantic_fmri/tang2023_decoder_s3/20261209T021409Z-tang2023-s3.json` | `<cloud-workspace>` | 1 |
| `results/semantic_fmri/tang2023_timepoints/20261210T050508Z-timepoints-s3.json` | `<cloud-workspace>` | 1 |
| `results/semantic_fmri/tang2023_timepoints/20261210T051106Z-timepoints-s2.json` | `<cloud-workspace>` | 1 |
