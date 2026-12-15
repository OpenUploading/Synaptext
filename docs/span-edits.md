# Span edits: changes to upstream code that hold only our text

<!-- description: The format that changes an upstream checkout without carrying its text: edits anchored by line number and sha256, the applier, and the checks. -->

A patch file carries lines of the code it changes: its context lines and its `-` lines. When the upstream repository
has no licence, publishing those lines needs the authors' permission. A span edit file carries none of them. Each
edit locates the text it replaces by line number and by the sha256 of that text, and holds only our replacement.
Applied to the pinned commit, a set of edit files gives the same bytes as the patches it was converted from.

The format and the applier are in the `synaptext` CLI as an internal command, `synaptext _span_edits`.
`families/semantic_fmri/edits/` holds the edit files for HuthLab/semantic-decoding, and
`families/semantic_fmri/setup.sh` applies them to the pinned commit
([third-party.md](third-party.md#huthlab-changes-semantic_fmri)).

## The format

An edit file is TOML, `format = "synaptext-span-edits@1"`. A `series` file next to the edit files lists them, one
per line, in the order they apply; `#` starts a comment.

```toml
# config: output dirs and device from env vars
format = "synaptext-span-edits@1"
upstream = "owner/repo@<sha>"            # informational

[[check]]                                 # optional: whole files, before and after this edit file
file = "decoding/config.py"
before = "<sha256>"
after = "<sha256>"

[[edit]]
file = "decoding/config.py"               # path in the tree
line = 10                                 # the anchor's first line, from 1
lines = 3                                 # the anchor: whole lines, each with its newline
sha256 = "<sha256 of the anchor's bytes>"
[[edit.span]]                             # bytes start..end of the anchor become text; start == end inserts
start = 0
end = 0
text = '''
# ours: a comment
'''

[[add]]                                   # a file that is ours alone
file = "decoding/utils_ridge/new_module.py"
from = "../new_module.py"                 # relative to the edit file's directory
sha256 = "<sha256>"                       # optional: leave it out for a file of ours that keeps changing
```

- **Line numbers** refer to the file as the edit files before this one leave it, as a patch's old side does. All
  anchors of one edit file refer to the same state of a file. Spans are given in file order and do not overlap.
- **Failing loudly.** Before anything is written, the applier checks every `[[check]]` `before`, every anchor's
  sha256 and every `[[check]]` `after`. A wrong upstream commit, a changed file or a second application fails with
  the file, the lines and both hashes, and leaves the tree as it was. An I/O error while writing can leave the files
  before it written; `setup.sh` resets the working copy before it applies, so a second run starts clean.
- **No upstream text.** The anchors are given by line numbers and hashes. A span's text is ours: where we changed
  part of a line, the span covers only the changed characters, and the rest of the line stays in the upstream file.
  `clean` checks the floor of that: no span holds a whole line of the upstream file it edits. It does not look for
  part of a line, or for lines of other upstream files.
- **Paths.** Every path is canonical (`dir/name`, no root, no empty, `.` or `..` part, no trailing slash), so one file
  has one spelling. An `[[add]]` source may start with one `..`, to reach the family directory above the edit files,
  and no further. The applier refuses to read an `[[add]]` source, or write a file, through a symbolic link.

## Commands

```bash
synaptext _span_edits apply --to <checkout> <series or edit files...> [--check]   # --check: verify, write nothing
synaptext _span_edits clean --upstream <pristine checkout> <series or edit files...>
synaptext _span_edits from-patch <patch> [--upstream owner/repo@sha] [--add-dir DIR] [--before <tree>]
```

- `apply` applies the edit files in order. With `--json`, it prints the files changed and their sha256.
- `clean` exits 1 when a span's text holds a whole line (stripped, not blank) of the upstream file it edits. Its
  findings name the edit file, the edit, the span and the line of the span's text, never the text.
- `from-patch` converts a `git diff` or `git format-patch` file. For each changed block, a character diff of the
  old and new lines gives the smallest spans. A new file's content is written under `--add-dir`, a directory beside
  the edit file. With `--before` (the tree as it stands before the patch), the edit file also holds the `[[check]]`
  of every file it touches.

## Checks

`tests/test_span_edits.py` runs for every `families/<family>/edits/series`. It fetches the pinned commit and checks
that the series applies, that `clean` passes, and that a second application fails and writes nothing. Where the tree
also holds the family's patches, it checks that the edits give the same bytes as the patches for every file they
touch. It needs the built CLI (`SYNAPTEXT_BIN`), and skips without it.

### Checking a conversion

`tests/span_edits_azure.sh` runs on one node for HuthLab/semantic-decoding at its pinned commit:

1. It converts each patch of `families/semantic_fmri/patches/series` (the development repository's; the public
   release holds neither the patches nor their series).
2. It applies the converted edit files, and the committed ones when there are any, to fresh checkouts. It compares
   the sha256 of every file with `git apply` of the patches.
3. It runs `clean`.
4. It checks that applying twice, or applying to a checkout with a line inserted at the top of each edited file,
   fails and changes nothing.

It prints the converted edit files into the job log.
