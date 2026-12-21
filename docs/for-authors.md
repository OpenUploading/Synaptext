# For authors of the methods and datasets in Synaptext

<!-- description: For authors whose papers, code or data appear in Synaptext: what we run and patch, how to report an error, and our relationships to the work. -->
<!-- nav: For authors -->

If your paper, code or dataset appears here, this page explains what we did with it and how to tell
us when we got something wrong.

## What we run

For most methods we run your released code at a pinned commit on the public data your paper used.
Some rows work differently: a few compare with another group's run of your model, a few use our own
implementation of your metric, and our leakage audit uses our own code. Each experiment's "setup
differences" say which, together with hardware, data mirror, library versions, seeds and any choice
your paper leaves open.

The results pages ([results/README.md](../results/README.md) and the site) show our measured values with their
controls: nominal chance or a permutation null, noise or shuffled input, the held-out unit, n and the
spread across seeds. Where your paper reports a value, it is registered with its source and table in
[`pipeline/published/targets.csv`](../pipeline/published/targets.csv), and the record of each run compares the measured
value with it. We do not rank methods.

Some rows are controls: the same model with noise, zeros or another trial's signal as input, or
tested on a stricter split.

## What we change

We patch your code so that it runs on current packages and our hardware, so that an option matches
the value in your paper, or so that it saves extra outputs. Each patch is a file in
`families/<family>/patches/`, and [docs/third-party.md](third-party.md) lists the patch files for each
repository with your code's licence. We fetch your code from your repository and do not copy it here,
and we do not relicense it.

## If something is wrong

Open an issue with the "Note from a method's author" template, or write to the maintainer contact in [docs/maintainers.md](maintainers.md#contact). If we copied a value, a table or a citation wrongly, we fix it and
record the fix in the [changelog](../CHANGELOG.md). If we describe your work inaccurately, we change the
text. If our setup differs from yours in a way that matters, send us the settings, a commit or a config.
We run it and add the result as a new row next to ours, and both rows stay. If a run needs GPU time we
do not have, we say so and keep the issue open.

You can also send a note of up to 100 words to appear with your rows. We publish it as written, with
your name and the date, unless it names a third party. Results here are licensed CC BY 4.0, so the
template asks whether you agree to that licence for your note.

We aim to reply within ten working days and to settle each note within two months.

## Adding a method

Methods with public code and public data are welcome. Open an issue with the "New method or dataset"
template, or a pull request that follows [CONTRIBUTING.md](../CONTRIBUTING.md#contribution-paths) and
[docs/extending.md](extending.md). A maintainer approves any change to published values or tolerances.

## Our relationships to the work here

Synaptext is maintained by Xinliang Zhou, an author of the survey "Brain-to-Language Decoding:
Paradigms, Signals, Methods, Evaluation, Practical Use and Beyond" (arXiv:2609.27650). Some survey
authors also wrote work that Synaptext runs, compares with, or does not run.

- Yiqian Yang and Yiqun Duan are co-authors of Jo et al. (Scientific Reports 2026; arXiv:2405.06459).
  E2.2 and E2.4 compare with values from that paper. E2.4 and E2.5 run its code from the NeuSpeech
  GitHub account.
- Wang and Ji's README (note of 29 June 2024) thanks Yang and Jo et al. for finding the evaluation
  problem that E2.2 to E2.4 examine.
- Oiwi Parker Jones, an author of MEG-XL and LibriBrain (E4.1 to E4.3), of SimpleB2T and its synthetic
  timing test (used in E4.12) and of Beam + fill (E4.15, not yet run), collaborates with the survey authors on current work. He is also a co-author of
  NeuGPT with Yang, Duan and Chin-Teng Lin.
- Survey authors wrote DeWave, BELT and BELT-2 (Duan, Lin) and NeuSpeech, MAD and NeuGPT (Yang, Duan;
  Lin also for NeuGPT). E4.13 and E4.14 run NeuSpeech's and MAD's code from the NeuSpeech GitHub
  account on MEG-MASC and are measured; both compare with values from the MAD paper
  (arXiv:2406.01512), which also reports the MAD authors' run of NeuSpeech on that split. NeuGPT has
  no public code and is not run. The [selection rule](COVERAGE.md#selection-rule) in
  docs/COVERAGE.md applies to these methods as to every other method, and their status is listed
  there.
- The inner-speech leakage audit (E1.1 to E1.8) is our own analysis. Its comparisons are listed apart
  from those with published values.

If you know of a relationship we have not listed, please tell us.
