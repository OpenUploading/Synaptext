# References

<!-- description: Citations for the methods, models and datasets the bench runs or plans to run, with DOIs, arXiv links and data sources, and a BibTeX file. -->

The papers whose published values the bench compares with, the methods it runs without such a value, the models re-run
in the inner-speech leakage audit, the datasets, and the papers of planned or blocked comparisons. How to cite the bench itself is in the
[README](../README.md#citing).

BibTeX for the survey and for every entry below: [`references.bib`](references.bib).

## Methods and benchmarks with registered published values

- Tang, J., LeBel, A., Jain, S. & Huth, A. G. Semantic reconstruction of continuous language from non-invasive brain recordings. *Nature Neuroscience* **26**, 858–866 (2023). [doi:10.1038/s41593-023-01304-9](https://doi.org/10.1038/s41593-023-01304-9).
- Wang, Z. & Ji, H. Open Vocabulary Electroencephalography-to-Text Decoding and Zero-Shot Sentiment Classification. In *Proceedings of the AAAI Conference on Artificial Intelligence* **36**, 5350–5358 (2022). [doi:10.1609/aaai.v36i5.20472](https://doi.org/10.1609/aaai.v36i5.20472) · [arXiv:2112.02690](https://arxiv.org/abs/2112.02690).
- Jo, H. et al. Evaluating EEG-to-text models through noise-based performance analysis. *Scientific Reports* **16**, 350 (2026). [doi:10.1038/s41598-025-29587-x](https://doi.org/10.1038/s41598-025-29587-x) · [arXiv:2405.06459](https://arxiv.org/abs/2405.06459). The targets come from its arXiv version (v4), titled “Are EEG-to-Text Models Working?”.
- Liu, X., Shen, D. & Liu, X. Learning Interpretable Representations Leads to Semantically Faithful EEG-to-Text Generation. *arXiv preprint* (2025). [arXiv:2505.17099](https://arxiv.org/abs/2505.17099).
- Wang, Y., Wang, H., Guo, Y., Yang, H. & Li, X. Escaping the BLEU Trap: A Signal-Grounded Framework with Decoupled Semantic Guidance for EEG-to-Text Decoding. *arXiv preprint* (2026). [arXiv:2603.03312](https://arxiv.org/abs/2603.03312).
- Yin, C., Yu, Q., Fang, Z., Peng, C. & Li, P. Rethinking Cross-Subject Data Splitting for Brain-to-Text Decoding. In *Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing*, 5675–5689 (2025). [doi:10.18653/v1/2025.emnlp-main.289](https://doi.org/10.18653/v1/2025.emnlp-main.289) · [arXiv:2312.10987](https://arxiv.org/abs/2312.10987).
- Défossez, A., Caucheteux, C., Rapin, J., Kabeli, O. & King, J.-R. Decoding speech perception from non-invasive brain recordings. *Nature Machine Intelligence* **5**, 1097–1107 (2023). [doi:10.1038/s42256-023-00714-5](https://doi.org/10.1038/s42256-023-00714-5) · [arXiv:2208.12266](https://arxiv.org/abs/2208.12266).
- Jayalath, D. & Parker Jones, O. MEG-XL: Data-Efficient Brain-to-Text via Long-Context Pre-Training. In *Proceedings of the 43rd International Conference on Machine Learning* **306**, 50968–50985 (2026). [arXiv:2602.02494](https://arxiv.org/abs/2602.02494).
- Özdogan, M. et al. LibriBrain: Over 50 Hours of Within-Subject MEG to Improve Speech Decoding Methods at Scale. In *Advances in Neural Information Processing Systems 38 (NeurIPS 2025), Datasets and Benchmarks Track*, 17016–17053 (2025). [doi:10.52202/085713-0511](https://doi.org/10.52202/085713-0511) · [arXiv:2506.02098](https://arxiv.org/abs/2506.02098). The targets come from arXiv v1.
- Yang, Y. et al. NeuSpeech: Decode Neural signal as Speech. *arXiv preprint* (2024). [arXiv:2403.01748](https://arxiv.org/abs/2403.01748).
- Yang, Y. et al. MAD: Multi-Alignment MEG-to-Text Decoding. *arXiv preprint* (2024). [arXiv:2406.01512](https://arxiv.org/abs/2406.01512).
- Banville, H. et al. Universal Brain Model: a unified architecture to scale with human brain activity (2026). Paper and code: [facebookresearch/universal-brain](https://github.com/facebookresearch/universal-brain).
- Angrick, M. et al. Online speech synthesis using a chronically implanted brain–computer interface in an individual with ALS. *Scientific Reports* **14**, 9617 (2024). [doi:10.1038/s41598-024-60277-2](https://doi.org/10.1038/s41598-024-60277-2). Data: OSF 49rt7.

## Methods we run without a published value to compare with

- Jayalath, D. & Parker Jones, O. Removing Timing Shortcuts Improves Non-Invasive Brain-to-Text. *arXiv preprint* (2026). [arXiv:2609.40359](https://arxiv.org/abs/2609.40359). SimpleB2T, run in E4.12.

The linear reconstruction of Verwoert et al. (under Datasets), run in E10.1, has no published value either.

## Models re-run in the inner-speech leakage audit

- Lawhern, V. J. et al. EEGNet: a compact convolutional neural network for EEG-based brain–computer interfaces. *Journal of Neural Engineering* **15**, 056013 (2018). [doi:10.1088/1741-2552/aace8c](https://doi.org/10.1088/1741-2552/aace8c) · [arXiv:1611.08024](https://arxiv.org/abs/1611.08024).
- Barachant, A., Bonnet, S., Congedo, M. & Jutten, C. Multiclass Brain–Computer Interface Classification by Riemannian Geometry. *IEEE Transactions on Biomedical Engineering* **59**, 920–928 (2012). [doi:10.1109/TBME.2011.2172210](https://doi.org/10.1109/TBME.2011.2172210).

## Datasets

- Nieto, N., Peterson, V., Rufiner, H. L., Kamienkowski, J. E. & Spies, R. Thinking out loud, an open-access EEG-based BCI dataset for inner speech recognition. *Scientific Data* **9**, 52 (2022). [doi:10.1038/s41597-022-01147-2](https://doi.org/10.1038/s41597-022-01147-2). Data: OpenNeuro ds003626.
- Hollenstein, N. et al. ZuCo, a simultaneous EEG and eye-tracking resource for natural sentence reading. *Scientific Data* **5**, 180291 (2018). [doi:10.1038/sdata.2018.291](https://doi.org/10.1038/sdata.2018.291). Data: OSF q3zws.
- Hollenstein, N., Troendle, M., Zhang, C. & Langer, N. ZuCo 2.0: A Dataset of Physiological Recordings During Natural Reading and Annotation. In *Proceedings of the Twelfth Language Resources and Evaluation Conference*, 138–146 (2020). [arXiv:1912.00903](https://arxiv.org/abs/1912.00903). Data: OSF 2urht.
- LeBel, A. et al. A natural language fMRI dataset for voxelwise encoding models. *Scientific Data* **10**, 555 (2023). [doi:10.1038/s41597-023-02437-z](https://doi.org/10.1038/s41597-023-02437-z). Data: OpenNeuro ds003020; the test responses are OpenNeuro ds004510.
- Gwilliams, L. et al. Introducing MEG-MASC a high-quality magneto-encephalography dataset for evaluating natural speech processing. *Scientific Data* **10**, 862 (2023). [doi:10.1038/s41597-023-02752-5](https://doi.org/10.1038/s41597-023-02752-5) · [arXiv:2208.11488](https://arxiv.org/abs/2208.11488). Data: OSF ag3kj, h2tzn, u5327.
- Brennan, J. R. & Hale, J. T. Hierarchical structure guides rapid linguistic predictions during naturalistic listening. *PLOS ONE* **14**, e0207741 (2019). [doi:10.1371/journal.pone.0207741](https://doi.org/10.1371/journal.pone.0207741). Data: Deep Blue Data, [doi:10.7302/Z29C6VNH](https://doi.org/10.7302/Z29C6VNH) (used by the Brennan EEG segment-retrieval experiment, E4.6).
- Verwoert, M. et al. Dataset of Speech Production in intracranial Electroencephalography. *Scientific Data* **9**, 434 (2022). [doi:10.1038/s41597-022-01542-9](https://doi.org/10.1038/s41597-022-01542-9). Data: OSF nrgx6; the linear reconstruction we run is the paper's own.

## Planned or blocked comparisons

- Willett, F. R. et al. A high-performance speech neuroprosthesis. *Nature* **620**, 1031–1036 (2023). [doi:10.1038/s41586-023-06377-x](https://doi.org/10.1038/s41586-023-06377-x). Data: Dryad, [doi:10.5061/dryad.x69p8czpq](https://doi.org/10.5061/dryad.x69p8czpq).
- Card, N. S. et al. An Accurate and Rapidly Calibrating Speech Neuroprosthesis. *New England Journal of Medicine* **391**, 609–618 (2024). [doi:10.1056/NEJMoa2314132](https://doi.org/10.1056/NEJMoa2314132). Data: Dryad, [doi:10.5061/dryad.dncjsxm85](https://doi.org/10.5061/dryad.dncjsxm85).
- Willett, F. R. et al. Brain-to-Text Benchmark '24: Lessons Learned. *arXiv preprint* (2024). [arXiv:2412.17227](https://arxiv.org/abs/2412.17227).
- Feghhi, E., Hu, J., Hadidi, N. & Kao, J. C. Lightbeam: An Accurate and Memory-Efficient CTC Decoder for Speech Neuroprostheses. In *Proc. Interspeech 2026*, 861–865 (2026). [doi:10.21437/Interspeech.2026-2947](https://doi.org/10.21437/Interspeech.2026-2947) · [arXiv:2603.14002](https://arxiv.org/abs/2603.14002).
- d'Ascoli, S. et al. Towards decoding individual words from non-invasive brain recordings. *Nature Communications* **16**, 10521 (2025). [doi:10.1038/s41467-025-65499-0](https://doi.org/10.1038/s41467-025-65499-0) · [arXiv:2412.17829](https://arxiv.org/abs/2412.17829).
- Bel, C., Bonnaire, J., Pallier, C. & King, J.-R. LPP MEG Listen. OpenNeuro dataset ds007523 (2026). [doi:10.18112/openneuro.ds007523.v1.0.0](https://doi.org/10.18112/openneuro.ds007523.v1.0.0).
- Broderick, M. P., Anderson, A. J., Di Liberto, G. M., Crosse, M. J. & Lalor, E. C. Electrophysiological Correlates of Semantic Dissimilarity Reflect the Comprehension of Natural, Narrative Speech. *Current Biology* **28**, 803–809.e3 (2018). [doi:10.1016/j.cub.2018.01.080](https://doi.org/10.1016/j.cub.2018.01.080). Data: Dryad, [doi:10.5061/dryad.070jc](https://doi.org/10.5061/dryad.070jc).
- Schoffelen, J.-M. et al. A 204-subject multimodal neuroimaging dataset to study language processing. *Scientific Data* **6**, 17 (2019). [doi:10.1038/s41597-019-0020-y](https://doi.org/10.1038/s41597-019-0020-y).
- Lu, W. et al. Brain-Inspired fMRI-to-Text Decoding via Incremental and Wrap-Up Language Modeling. In *Advances in Neural Information Processing Systems* **38**, 149986–150009 (2025). [doi:10.52202/085713-5015](https://doi.org/10.52202/085713-5015).
- Nastase, S. A. et al. The “Narratives” fMRI dataset for evaluating models of naturalistic language comprehension. *Scientific Data* **8**, 250 (2021). [doi:10.1038/s41597-021-01033-3](https://doi.org/10.1038/s41597-021-01033-3).
- Van Essen, D. C. et al. The WU-Minn Human Connectome Project: An overview. *NeuroImage* **80**, 62–79 (2013). [doi:10.1016/j.neuroimage.2013.05.041](https://doi.org/10.1016/j.neuroimage.2013.05.041).
