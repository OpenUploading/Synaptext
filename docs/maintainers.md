# Maintainers

<!-- description: Who maintains each part of Synaptext, how to become a maintainer, and where questions, problems and security or conduct reports go. -->

Maintainers review and merge pull requests, run the test batch, and decide proposals for the parts they maintain.
[.github/CODEOWNERS](../.github/CODEOWNERS) asks for their review automatically.

| Area | Paths | Maintainers |
|---|---|---|
| Toolkit | `crates/`, `synaptext/`, `packaging/`, `scripts/`, `docs/site/` | Xinliang Zhou ([@xinliangzhou](https://github.com/xinliangzhou)) |
| Results | `results/`, `pipeline/published/`, `pipeline/experiments.toml`, `results/submissions/` | Xinliang Zhou ([@xinliangzhou](https://github.com/xinliangzhou)) |
| Protocols | `pipeline/protocols/` (two maintainers approve each new protocol) | Xinliang Zhou ([@xinliangzhou](https://github.com/xinliangzhou)) |
| Inner speech · EEG | `families/inner_speech_eeg/` | Xinliang Zhou ([@xinliangzhou](https://github.com/xinliangzhou)) |
| Reading · EEG → text | `families/reading_eeg/`, `pipeline/zoo/wang_bart/` | Xinliang Zhou ([@xinliangzhou](https://github.com/xinliangzhou)) |
| Listening · MEG / EEG | `families/listening_meg/`, `pipeline/zoo/libribrain_speech/` | Xinliang Zhou ([@xinliangzhou](https://github.com/xinliangzhou)) |
| Listening · fMRI → meaning | `families/semantic_fmri/` | Xinliang Zhou ([@xinliangzhou](https://github.com/xinliangzhou)) |
| Attempted speech | `families/attempted_speech/` | Xinliang Zhou ([@xinliangzhou](https://github.com/xinliangzhou)) |
| Intracranial · ECoG / sEEG | `families/intracranial/` | Xinliang Zhou ([@xinliangzhou](https://github.com/xinliangzhou)) |
| Foundation models | `families/foundation/` | Xinliang Zhou ([@xinliangzhou](https://github.com/xinliangzhou)) |
| Documentation | `docs/`, `README.md`, `CONTRIBUTING.md` | Xinliang Zhou ([@xinliangzhou](https://github.com/xinliangzhou)) |

For v0.1.0 Xinliang Zhou is the sole maintainer and reviews every pull request, protocols included; a protocol
gets its second approval once a second maintainer is named.

## Becoming a maintainer

A contributor whose pull requests have been reviewed and merged over a sustained period can be nominated by an
existing maintainer, in an issue. The existing maintainers agree on the nomination there, and the repository owner
adds the new maintainer to this file and to CODEOWNERS. A family can have maintainers from outside the core team.

## Contact

Questions go to [Discussions](https://github.com/OpenUploading/Synaptext/discussions), and problems to an issue.
Security reports follow [.github/SECURITY.md](../.github/SECURITY.md). Anything else, a conduct report included, goes to the maintainer
at [xinliang.stanford@gmail.com](mailto:xinliang.stanford@gmail.com).
