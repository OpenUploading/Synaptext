#!/usr/bin/env bash
# Span edits (docs/span-edits.md) for HuthLab/semantic-decoding at its pinned commit, on the CPU of one node:
#  1. convert every patch of families/semantic_fmri/patches/series into an edit file (`synaptext _span_edits
#     from-patch`, at the tree as it stands before that patch, so each holds the sha256 of every file it touches
#     before and after), and print the edit files into the job log (gzip + base64 between markers);
#  2. apply the converted edit files, and the committed ones (families/semantic_fmri/edits/series, when present), each
#     to a fresh checkout, and compare the sha256 of every file with the tree setup.sh builds: `git apply` of the
#     patches, then our families/semantic_fmri/ridge_torch.py copied in when the family has it. The committed 0006 adds
#     that file from the family; until the family has it, the check gives it the file today's 0006 creates;
#  3. `clean`: no span holds a whole line of the upstream file it edits; and, for information, how many lines of each
#     edit file, stripped, equal a line of any upstream file it names;
#  4. loud failure: the edit files applied a second time, and applied to a checkout with one line inserted at the top
#     of every file they edit, both fail and leave the tree as it was; once as converted (the whole-file checks fail
#     first) and once without their [[check]] entries (the anchors' sha256 fail).
# Submit (a short CPU check on the low-priority cluster):
#   AZ_CLUSTER=a100x8-lp AZ_TIMEOUT=3600 scripts/azure/submit.sh span-edits-<commit> tests/span_edits_azure.sh
#  5. the public tree: scripts/release/export_public.sh --check-only of this tree (without gitleaks), then `reuse lint`
#     on the exported files, which must hold the edit files and none of the six patches;
#  6. the CLI's whole `cargo test` and tests/test_span_edits.py, with the CLI built here.
# Exit status: 0 when every step passes, else 1.
set -uo pipefail
source "$SYNAPTEXT_ROOT/env.sh"
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
source "$SYNAPTEXT_ROOT/repo/scripts/azure/lib.sh"
az_dev_only scripts/release/export_public.sh families/semantic_fmri/patches/series   # the public release holds neither
R="$SYNAPTEXT_ROOT/repo"
cd "$R"
az_build_bench || { az_log "span-edits: building synaptext failed"; exit 1; }
B="$SYNAPTEXT_ROOT/bin/synaptext"
FAM=families/semantic_fmri
LOCK="$(grep -v '^#' "$FAM/upstream.lock" | grep -m1 .)"
SLUG="${LOCK%@*}" SHA="${LOCK#*@}"
W="$SYNAPTEXT_ROOT/tmp/span-edits"
rm -rf "$W" && mkdir -p "$W"
rc=0
fail() { az_log "span-edits: FAIL: $*"; rc=1; }

git clone -q "https://github.com/$SLUG" "$W/up" &&
  git -C "$W/up" -c advice.detachedHead=false checkout -q --detach "$SHA" || { fail "cloning $LOCK"; exit 1; }
fresh() { rm -rf "$1" && git clone -q "$W/up" "$1" && git -C "$1" -c advice.detachedHead=false checkout -q --detach "$SHA"; }
sums() { (cd "$1" && find . -path ./.git -prune -o -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum); }
patches=()
while read -r p; do [[ -z "$p" || "$p" == \#* ]] && continue; patches+=("$p"); done < "$FAM/patches/series"
az_log "span-edits: $LOCK, ${#patches[@]} patches"

# The reference: the patches applied as setup.sh's step_work applies them.
fresh "$W/ref" || { fail "cloning the reference"; exit 1; }
for p in "${patches[@]}"; do git -C "$W/ref" apply --whitespace=nowarn "$R/$FAM/patches/$p" || { fail "git apply $p"; exit 1; }; done
RT_TO=decoding/utils_ridge/ridge_torch.py
if [[ -f "$FAM/ridge_torch.py" ]]; then
  install -m 0644 "$FAM/ridge_torch.py" "$W/ref/$RT_TO"
  az_log "span-edits: reference: our ridge_torch.py copied in, as setup.sh does"
fi
sums "$W/ref" > "$W/ref.sums"
az_log "span-edits: reference: $(wc -l < "$W/ref.sums") files"

# 1. Convert, each patch at the tree before it.
fresh "$W/conv" || exit 1
mkdir -p "$W/edits" && : > "$W/edits/series"
for p in "${patches[@]}"; do
  n="${p%.patch}.toml"
  if (cd "$W/edits" && "$B" _span_edits from-patch --upstream "$LOCK" --add-dir files --before "$W/conv" \
        "$R/$FAM/patches/$p" > "$n"); then
    echo "$n" >> "$W/edits/series"
    az_log "span-edits: converted $p: $(grep -c '^\[\[edit\]\]' "$W/edits/$n") anchors, $(grep -c '^\[\[edit.span\]\]' "$W/edits/$n") spans, $(grep -c '^\[\[add\]\]' "$W/edits/$n") added files, $(wc -c < "$W/edits/$n") bytes"
  else
    fail "converting $p"
  fi
  git -C "$W/conv" apply --whitespace=nowarn "$R/$FAM/patches/$p" || { fail "git apply $p"; exit 1; }
done
echo "[span-edits-files] begin"
for n in series $(cat "$W/edits/series"); do
  echo "[span-edits-file] $n $(sha256sum < "$W/edits/$n" | cut -c1-64)"
  gzip -9c "$W/edits/$n" | base64 -w 120 | sed "s/^/[span-edits-data] $n /"
done
echo "[span-edits-files] end"
# For information: how each committed edit file differs from today's conversion of its patch (an [[add]] may read the
# family's file where the conversion reads files/).
if [[ -f "$FAM/edits/series" ]]; then
  while read -r n; do
    [[ -z "$n" || "$n" == \#* ]] && continue
    if cmp -s "$W/edits/$n" "$R/$FAM/edits/$n"; then
      az_log "span-edits: committed $n is byte-identical to the conversion"
    else
      az_log "span-edits: committed $n differs from the conversion in $(diff "$W/edits/$n" "$R/$FAM/edits/$n" | grep -c '^[<>]') lines:"
      diff "$W/edits/$n" "$R/$FAM/edits/$n" | grep '^[<>]' | head -n 12 | cut -c1-160
    fi
  done < "$R/$FAM/edits/series"
fi

# 2. Apply each set to a fresh checkout and compare every file.
check_tree() {   # label dir edit-files...: apply, then compare with the reference
  local label="$1" dir="$2"; shift 2
  fresh "$dir" || { fail "$label: cloning"; return; }
  if ! "$B" _span_edits apply --to "$dir" "$@" 2> "$dir.log"; then
    fail "$label: apply failed: $(grep -m1 '^error' "$dir.log")"; return
  fi
  # Converted from a 0006 that no longer creates ridge_torch.py: setup.sh copies it, so the check does too.
  [[ "$label" == converted && -f "$FAM/ridge_torch.py" && ! -f "$dir/$RT_TO" ]] && install -m 0644 "$FAM/ridge_torch.py" "$dir/$RT_TO"
  sums "$dir" > "$dir.sums"
  if cmp -s "$W/ref.sums" "$dir.sums"; then
    az_log "span-edits: $label: all $(wc -l < "$dir.sums") files have the sha256 of git apply's"
  else
    fail "$label: files differ from git apply's:"
    diff "$W/ref.sums" "$dir.sums" | sed -n 's/^[<>] [0-9a-f]\{64\}  /  /p' | sort -u
  fi
}
check_tree converted "$W/out-converted" "$W/edits/series"
if [[ -f "$FAM/edits/series" ]]; then
  # The committed edit files read ../ridge_torch.py; without the family's file, a staged copy holds the one today's
  # 0006 creates.
  CS="$R/$FAM/edits/series"
  if [[ ! -f "$FAM/ridge_torch.py" ]]; then
    mkdir -p "$W/committed/edits" && cp "$R/$FAM/edits/"* "$W/committed/edits/"
    if [[ -f "$W/edits/files/$RT_TO" ]]; then
      cp "$W/edits/files/$RT_TO" "$W/committed/ridge_torch.py"
      az_log "span-edits: committed: $FAM/ridge_torch.py not here yet; using the file today's 0006 creates"
    fi
    CS="$W/committed/edits/series"
  fi
  check_tree committed "$W/out-committed" "$CS"
else
  az_log "span-edits: no committed edit files yet ($FAM/edits/series)"
fi

# 3. No upstream line in a span, per file; and the stricter count over every line of each edit file (information).
sets=("$W/edits/series")
[[ -f "$FAM/edits/series" ]] && sets+=("${CS:-$R/$FAM/edits/series}")
for set in "${sets[@]}"; do
  if "$B" --json _span_edits clean --upstream "$W/up" "$set" > "$W/clean.json"; then
    az_log "span-edits: clean ($set): no span holds a line of the upstream file it edits ($(grep -o '"lines_checked": [0-9]*' "$W/clean.json"))"
  else
    fail "clean ($set): $(tr -d '\n' < "$W/clean.json" | head -c 2000)"
  fi
done
for n in $(cat "$W/edits/series"); do
  files=$(sed -n 's/^file = "\(.*\)"$/\1/p' "$W/edits/$n" | sort -u)
  up_lines="$W/up-lines.txt"; : > "$up_lines"
  for f in $files; do [[ -f "$W/up/$f" ]] && sed 's/^[[:space:]]*//; s/[[:space:]]*$//' "$W/up/$f" | grep . >> "$up_lines"; done
  hits=$(sed 's/^[[:space:]]*//; s/[[:space:]]*$//' "$W/edits/$n" | grep . | grep -cxF -f "$up_lines" || true)
  az_log "span-edits: $n: $hits of its lines, stripped, equal a line of an upstream file it names (information; 'clean' is the check)"
done

# 4. Loud failure: applied twice; and applied to a shifted checkout. Either way the tree is left as it was. The same
# edit files without their [[check]] entries show the anchors failing on their own.
mkdir -p "$W/nocheck"
for n in series $(cat "$W/edits/series"); do
  awk '/^\[\[check\]\]/ { skip = 1; next } /^\[\[/ { skip = 0 } !skip' "$W/edits/$n" > "$W/nocheck/$n"
done
[[ -d "$W/edits/files" ]] && cp -r "$W/edits/files" "$W/nocheck/"
fresh "$W/shifted" || exit 1
for f in $(sed -n 's/^file = "\(.*\)"$/\1/p' "$W"/edits/*.toml | sort -u); do
  [[ -f "$W/shifted/$f" ]] && sed -i '1i # a line upstream did not have' "$W/shifted/$f"
done
must_fail() {   # label dir series reason: apply must fail for that reason and leave dir unchanged
  local label="$1" dir="$2" series="$3" reason="$4" before
  before="$(sums "$dir")"
  if "$B" _span_edits apply --to "$dir" "$series" 2> "$W/fail.log"; then
    fail "$label: the edits did not fail"
  elif ! grep -q "$reason" "$W/fail.log"; then
    fail "$label: failed, but not on '$reason': $(grep -m1 '^error' "$W/fail.log" | cut -c1-300)"
  else
    az_log "span-edits: $label: fails as it should: $(grep -m1 '^error' "$W/fail.log" | cut -c1-240)"
  fi
  [[ "$(sums "$dir")" == "$before" ]] || fail "$label: the failed apply changed the tree"
}
must_fail "applied twice" "$W/out-converted" "$W/edits/series" "before the edits is sha256"
must_fail "applied twice, no checks" "$W/out-converted" "$W/nocheck/series" "the text at the anchor has sha256"
must_fail "shifted checkout" "$W/shifted" "$W/edits/series" "before the edits is sha256"
must_fail "shifted checkout, no checks" "$W/shifted" "$W/nocheck/series" "the text at the anchor has sha256"

# 5. The public tree: this tree as a repository of its own, exported as the release is (the check's report is in the
# log; a finding fails this check, as it would fail the release's: an edit file's text ships as written), then
# `reuse lint` on it.
X="$W/export-src"
rm -rf "$X" "$W/public" && mkdir -p "$X" && cp -a "$R/." "$X/" && rm -f "$X/COMMIT"
from=(); c="$(tr -d '[:space:]' < "$R/COMMIT" 2>/dev/null)"; [[ $c =~ ^[0-9a-f]{40}$ ]] && from=(--source-commit "$c")
GIT_AUTHOR_NAME=x GIT_AUTHOR_EMAIL=x@example.invalid GIT_COMMITTER_NAME=x GIT_COMMITTER_EMAIL=x@example.invalid \
  bash -c 'git -C "$1" init -q && git -C "$1" add -A -f && git -C "$1" -c commit.gpgsign=false commit -q -m tree' _ "$X"
xrc=0
( cd "$X" && bash scripts/release/export_public.sh --out "$W/public" --check-only --skip-gitleaks "${from[@]}" ) \
  > "$W/export.log" 2>&1 || xrc=$?
az_log "span-edits: export_public --check-only exit $xrc: $(tail -n 1 "$W/export.log")"
(( xrc == 0 )) || { tail -n 40 "$W/export.log"; fail "export_public --check-only exit $xrc"; }
if [[ -f "$W/public/README.md" ]]; then
  ls "$W/public/families/semantic_fmri/patches/"*.patch >/dev/null 2>&1 && fail "the public tree holds HuthLab patches"
  [[ -f "$W/public/families/semantic_fmri/edits/series" ]] || fail "the public tree has no edits/series"
  [[ -e "$W/public/LICENSES/LicenseRef-upstream-unlicensed.txt" ]] && fail "the public tree holds the unused LicenseRef text"
  L="$SYNAPTEXT_ROOT/envs/licensing"
  [[ -x "$L/bin/python" ]] || uv venv -q --python 3.10 "$L"
  uv pip install -q --python "$L/bin/python" "reuse==6.3.0"
  if (cd "$W/public" && "$L/bin/reuse" lint) > "$W/reuse.log" 2>&1; then
    az_log "span-edits: reuse lint on the public tree: $(grep -m1 -i 'congratulations\|compliant' "$W/reuse.log")"
  else
    sed -n '1,60p' "$W/reuse.log"; fail "reuse lint on the public tree"
  fi
else
  fail "export_public.sh made no public tree"
fi

# 6. The CLI's whole test suite (as scripts/azure/pytest.sh runs it) and the pytest checks of the span edits.
az_core_env > /dev/null || fail "the core env could not be built"
T="$SYNAPTEXT_ROOT/toolchains"
if SYNAPTEXT_AUDIT_E2E=1 RUSTUP_HOME="$T/rustup" CARGO_HOME="$T/cargo" CARGO_TARGET_DIR="$SYNAPTEXT_ROOT/build/bench-cli-test" \
     timeout -k 10 1200 "$T/cargo/bin/cargo" test --locked --manifest-path crates/bench-cli/Cargo.toml > "$W/cargo.log" 2>&1; then
  az_log "span-edits: cargo test: $(grep '^test result:' "$W/cargo.log" | awk '{p+=$4; f+=$6} END {print p " passed, " f " failed"}')"
else
  grep -E '^test .* FAILED|^failures:|panicked' "$W/cargo.log" | head -40; tail -20 "$W/cargo.log"; fail "cargo test"
fi
grep -E '^test span_edits' "$W/cargo.log" | sed 's/^/[span-edits] /'
SYNAPTEXT_BIN="$B" SYNAPTEXT_SPAN_EDITS_UPSTREAM=required "$SYNAPTEXT_ROOT/envs/core/bin/python" -m pytest -q -rs \
  -p no:cacheprovider tests/test_span_edits.py > "$W/pytest.log" 2>&1 || { tail -40 "$W/pytest.log"; fail "pytest tests/test_span_edits.py"; }
az_log "span-edits: pytest: $(tail -1 "$W/pytest.log")"

az_log "span-edits: exit $rc"
exit "$rc"
