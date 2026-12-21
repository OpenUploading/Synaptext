# Provenance of the run records

<!-- description: Where the run records under results/ were made, which commit each one names, and how to check a record by what it carries. -->
<!-- nav: Provenance -->

The bench is developed in this repository and in a private development repository, and the two are kept in step:
each change merged in one is brought to the other. This repository began as a snapshot of the private one's commit
`c5bd87c73cb4115390e1852ad7ca3372d1a132c4`. The runs so far were made from the private repository, and run records
under [`results/`](../results/) are kept as they were written, so the `bench_commit` each one names is a commit of
that repository, not of this one.

A record is checked by what it carries, not by its commit: its run id, the upstream commit and the numbered patches
it ran with, the dataset version, and, where it records them, the sha256 of the data it read and of the scores it
wrote. A submission bundle lists each of its files with its sha256 in `SHA256SUMS` ([submit.md](submit.md)).
An experiment that `synaptext measure` is wired for (docs/research.md lists them) can be run again from this repository, and the new record names a commit of
this repository. The fields of a record are in [results-schema.md](results-schema.md), and the rules every record
follows in [protocol.md](protocol.md) §4.

The same goes for when a comparison's criterion was set. `results/index.json` gives each one's `tolerance_source`:
the commit that set its tolerance, and that commit's date, so a reader can see when it was set. A
change brought from one repository to the other is committed with a `Mirrored-from: <commit>` line that names the
original. When the commit that set a tolerance is such a copy (or this repository's first commit, the snapshot),
`synaptext dashboard` keeps the original commit and date that the committed index gives, not the copy's.
