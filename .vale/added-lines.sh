#!/bin/sh
# Print the lines the current branch adds, as one line of "path:first-last,first-last path:..." entries, for
# tests/test_vale.py (its VALE_ADDED input). Usage: .vale/added-lines.sh [base [head]]; base defaults to origin/main,
# head to HEAD, and the comparison is with the merge base, as for a pull request (scripts/azure/submit_batch.sh passes
# each head it stages). Deleted files and binary files are left out. A base that
# git cannot resolve is an error, never an empty list.
set -eu
base=${1:-origin/main}
head=${2:-HEAD}
git rev-parse --verify --quiet "$base^{commit}" >/dev/null || { echo "added-lines.sh: unknown base '$base'" >&2; exit 2; }
git rev-parse --verify --quiet "$head^{commit}" >/dev/null || { echo "added-lines.sh: unknown head '$head'" >&2; exit 2; }
diff=$(git diff --no-color --no-ext-diff --src-prefix=a/ --dst-prefix=b/ -U0 --diff-filter=d "$base...$head")
printf '%s\n' "$diff" |
  awk '
    /^diff --git / { hdr = 1; f = ""; next }
    hdr && /^\+\+\+ / { f = ($2 == "/dev/null") ? "" : substr($2, 3); next }
    /^@@ / {
      hdr = 0
      if (f == "") next
      n = split($3, a, ","); s = substr(a[1], 2) + 0; c = (n > 1) ? a[2] + 0 : 1
      if (c > 0) r[f] = r[f] (r[f] == "" ? "" : ",") s "-" (s + c - 1)
    }
    END { out = ""; for (f in r) out = out (out == "" ? "" : " ") f ":" r[f]; print out }
  '
