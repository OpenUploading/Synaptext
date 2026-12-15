# Provenance of the run records

<!-- description: Where the run records under results/ were made, which commit each one names, and how to check a record by what it carries. -->
<!-- nav: Provenance -->

This repository is a snapshot of commit `c5bd87c73cb4115390e1852ad7ca3372d1a132c4` of the project's private development repository, where the
bench is developed and where its runs were made. Run records under [`results/`](../results/) are kept as they were
written, so the `bench_commit` each one names is a commit of that repository, not of this one.

A record is checked by what it carries, not by its commit: its run id, the upstream commit and the numbered patches
it ran with, the dataset version, and, where it records them, the sha256 of the data it read and of the scores it
wrote. A submission bundle lists each of its files with its sha256 in `SHA256SUMS` ([submit.md](submit.md)).
Any experiment can be run again from this repository with `synaptext measure`, and the new record names a commit of
this repository. The fields of a record are in [results-schema.md](results-schema.md), and the rules every record
follows in [protocol.md](protocol.md) §4.
