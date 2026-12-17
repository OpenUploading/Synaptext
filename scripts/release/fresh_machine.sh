#!/bin/sh
# The fresh-machine check of a release (docs/experiments.md T7.5), run by .github/workflows/release.yml inside a clean
# `ubuntu` container, one per architecture:
#
#   docker run --rm --platform linux/arm64 -e GH_TOKEN -e TAG -e REPO -v "$PWD/out:/out" \
#     -v "$PWD/scripts/release/fresh_machine.sh:/fresh_machine.sh:ro" ubuntu:24.04 sh /fresh_machine.sh
#
# On macOS (the workflow's fresh-machine-macos job) there is no container: the job runs this script with --as-user,
# a new empty HOME and only the system's PATH, and the system's own curl and git.
#
# As root it installs only what a user is assumed to have (ca-certificates, curl, git) and creates a user. As that
# user, with an empty home and no SYNAPTEXT_* or BENCH_* variables, it does what the README tells a person to
# do: fetch scripts/install.sh at the tag and pipe it to sh, clone the repository at the tag, and run
# `synaptext check` and `synaptext doctor --json` in the checkout. Results go to /out: uname.txt, install.log,
# version.txt and bench-version.txt (`bench --version`: the older name, a link to synaptext until a later release), check.txt, check.rc, doctor.json, doctor.stderr, doctor.rc. GH_TOKEN may be empty for a
# public repository. Exit status: 0 when every step up to `synaptext doctor` ran;
# the workflow judges the results.
set -eu

if [ "${1:-}" != --as-user ]; then
  : "${TAG:?TAG is not set}" "${REPO:?REPO is not set}"
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq
  apt-get install -y -qq --no-install-recommends ca-certificates curl git >/dev/null
  useradd --create-home --shell /bin/sh tester
  rc=0
  su tester -s /bin/sh -c "sh '$0' --as-user" || rc=$?
  mkdir -p /out
  cp -R /home/tester/out/. /out/ 2>/dev/null || true
  exit "$rc"
fi

# From here on: the user `tester`, home /home/tester.
cd "$HOME"
mkdir -p out
uname -srm | tee out/uname.txt
if env | grep -Eq '^(SYNAPTEXT|BENCH)_'; then
  echo "a SYNAPTEXT_* or BENCH_* variable is set: not a fresh machine" >&2; exit 1
fi
for b in synaptext bench; do [ ! -e "$HOME/.local/bin/$b" ] || { echo "$b is already installed" >&2; exit 1; }; done

auth=""
[ -z "${GH_TOKEN:-}" ] || auth="Authorization: Bearer $GH_TOKEN"

# The one-line install, at the tag: `curl -fsSL https://raw.githubusercontent.com/$REPO/$TAG/scripts/install.sh | sh`.
# With GH_TOKEN (a private copy, as in a rehearsal) the script comes through the API with the token instead.
# FRESH_FROM, when set, is a directory holding the release's files before the release exists (a tag without a
# suffix: release.yml publishes it only after this check): install.sh takes them from there (`--from`) and checks
# them against its SHA256SUMS as it would a download.
set -- --version "$TAG"
[ -z "${FRESH_FROM:-}" ] || set -- "$@" --from "$FRESH_FROM"
set +e
if [ -n "$auth" ]; then
  curl -fsSL -H "$auth" -H "Accept: application/vnd.github.raw" \
    "https://api.github.com/repos/$REPO/contents/scripts/install.sh?ref=$TAG" | sh -s -- "$@" >out/install.log 2>&1
else
  curl -fsSL "https://raw.githubusercontent.com/$REPO/$TAG/scripts/install.sh" | sh -s -- "$@" >out/install.log 2>&1
fi
st=$?
set -e
cat out/install.log
[ "$st" -eq 0 ] || { echo "install.sh exit $st" >&2; exit 1; }
export PATH="$HOME/.local/bin:$PATH"
command -v synaptext
synaptext --version | tee out/version.txt
command -v bench
bench --version | tee out/bench-version.txt

# The checkout `synaptext` works in. The token goes in a header for this one command, so it is not stored in .git/config.
if [ -n "$auth" ]; then
  basic=$(printf 'x-access-token:%s' "$GH_TOKEN" | base64 | tr -d '\n')
  git -c "http.https://github.com/.extraheader=AUTHORIZATION: basic $basic" \
    clone -q --depth 1 --branch "$TAG" "https://github.com/$REPO.git" repo
else
  git clone -q --depth 1 --branch "$TAG" "https://github.com/$REPO.git" repo
fi
cd repo
rc=0
synaptext check >"$HOME/out/check.txt" 2>&1 || rc=$?
echo "$rc" >"$HOME/out/check.rc"
cat "$HOME/out/check.txt"
echo "synaptext check exit $rc"
rc=0
synaptext doctor --json >"$HOME/out/doctor.json" 2>"$HOME/out/doctor.stderr" || rc=$?
echo "$rc" >"$HOME/out/doctor.rc"
cat "$HOME/out/doctor.stderr" >&2
echo "synaptext doctor --json exit $rc ($(wc -c <"$HOME/out/doctor.json") bytes on stdout)"
