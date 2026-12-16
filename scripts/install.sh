#!/bin/sh
# Install the `synaptext` CLI of Synaptext from a GitHub release.
#
#   curl -fsSL https://raw.githubusercontent.com/OpenUploading/Synaptext/main/scripts/install.sh | sh
#   curl -fsSL .../scripts/install.sh | sh -s -- --version v0.1.0
#
# It downloads the binary for this machine (Linux, static: x86_64 or aarch64; macOS 11 or newer: Apple silicon or
# Intel), checks its SHA-256
# against the release's SHA256SUMS, and installs it as ~/.local/bin/synaptext. It also links ~/.local/bin/bench, the
# CLI's older name, to it until a later release removes it, but only when no other `bench` is there: a file of that
# name that is not already a link to synaptext is left as it is, with a note. It never needs root and changes nothing
# outside the install directory. No token is needed, and curl or wget will do. When GH_TOKEN, GITHUB_TOKEN or a
# logged-in `gh` gives one, it is used (through the GitHub API, with curl), which avoids anonymous rate limits.
# --from takes the release's files from a directory or an https mirror instead (machines that cannot reach GitHub).
# Each option's variable (shown in --help) also works under its older name, BENCH_*, with a note, until a later release. Exit status: 0 when synaptext is installed and runs; 1 on any failure, and then nothing is installed.

set -eu

usage() {
  cat <<'EOF'
Usage: install.sh [--version TAG] [--dir DIR] [--repo OWNER/NAME] [--from DIR|URL]

  --version TAG     release to install, e.g. v0.1.0 or v0.1.0-rc.1
                    (default: the latest full release; prereleases only by name)   [SYNAPTEXT_VERSION]
  --dir DIR         where to put the `synaptext` binary and the `bench` link to it
                    (default: ~/.local/bin; an existing `bench` there is kept) [SYNAPTEXT_INSTALL_DIR]
  --repo OWNER/NAME GitHub repository with the releases
                    (default: OpenUploading/Synaptext)                        [SYNAPTEXT_REPO_SLUG]
  --from DIR|URL    take the release's files (synaptext-<target>.tar.gz, SHA256SUMS) from a
                    directory or an https mirror instead of GitHub; no token used [SYNAPTEXT_INSTALL_FROM]
EOF
}

say() { printf 'install.sh: %s\n' "$*" >&2; }
die() { say "error: $*"; exit 1; }

# env_value NEW BENCH NAME: NEW (the value of SYNAPTEXT_NAME), else BENCH (of BENCH_NAME) with a note, else empty.
env_value() {
  if [ -n "$1" ]; then
    printf '%s' "$1"
  elif [ -n "$2" ]; then
    say "note: read BENCH_$3 as SYNAPTEXT_$3; set SYNAPTEXT_$3, the BENCH_* names are deprecated, to be removed in a later minor release"
    printf '%s' "$2"
  fi
}
slug=$(env_value "${SYNAPTEXT_REPO_SLUG:-}" "${BENCH_REPO_SLUG:-}" REPO_SLUG)
slug=${slug:-OpenUploading/Synaptext}
version=$(env_value "${SYNAPTEXT_VERSION:-}" "${BENCH_VERSION:-}" VERSION)
version=${version:-latest}
dir=$(env_value "${SYNAPTEXT_INSTALL_DIR:-}" "${BENCH_INSTALL_DIR:-}" INSTALL_DIR)
from=$(env_value "${SYNAPTEXT_INSTALL_FROM:-}" "${BENCH_INSTALL_FROM:-}" INSTALL_FROM)
api=https://api.github.com
web=https://github.com

while [ $# -gt 0 ]; do
  case $1 in
    --version) [ $# -ge 2 ] || die "--version needs a tag"; version=$2; shift 2 ;;
    --version=*) version=${1#*=}; shift ;;
    --dir) [ $# -ge 2 ] || die "--dir needs a directory"; dir=$2; shift 2 ;;
    --dir=*) dir=${1#*=}; shift ;;
    --repo) [ $# -ge 2 ] || die "--repo needs OWNER/NAME"; slug=$2; shift 2 ;;
    --repo=*) slug=${1#*=}; shift ;;
    --from) [ $# -ge 2 ] || die "--from needs a directory or an https URL"; from=$2; shift 2 ;;
    --from=*) from=${1#*=}; shift ;;
    -h | --help) usage; exit 0 ;;
    *) usage >&2; die "unknown argument: $1" ;;
  esac
done

if [ -z "$dir" ]; then
  [ -n "${HOME:-}" ] || die "HOME is not set; pass --dir"
  dir=$HOME/.local/bin
fi
case $slug in */*) ;; *) die "--repo must be OWNER/NAME, got '$slug'" ;; esac
case $version in latest | v*) ;; *) version=v$version ;; esac

os=$(uname -s)
arch=$(uname -m)
from_source="build it from a checkout: cargo install --locked --path crates/bench-cli"
case $os in
  Linux) libc=unknown-linux-musl ;;
  Darwin)
    libc=apple-darwin
    # A shell under Rosetta 2 on Apple silicon says x86_64; the native binary is the one to install.
    [ "$(sysctl -n sysctl.proc_translated 2>/dev/null || true)" != 1 ] || arch=arm64 ;;
  *) die "no prebuilt synaptext for $os yet; $from_source" ;;
esac
case $arch in
  x86_64 | amd64) target=x86_64-$libc ;;
  aarch64 | arm64) target=aarch64-$libc ;;
  *) die "no prebuilt synaptext for $os on $arch; $from_source" ;;
esac
asset=synaptext-$target.tar.gz
# Releases before the macOS binaries have only the Linux ones.
[ "$os" != Darwin ] || from_source="releases before the macOS binaries have none for macOS: name a newer one with --version, or $from_source"

token=${GH_TOKEN:-${GITHUB_TOKEN:-}}
if [ -n "$from" ]; then
  token=""
elif [ -z "$token" ] && command -v gh >/dev/null 2>&1; then
  token=$(gh auth token --hostname github.com 2>/dev/null || true)
fi

if command -v curl >/dev/null 2>&1; then
  dl=curl
elif command -v wget >/dev/null 2>&1; then
  dl=wget
elif [ -n "$from" ] && [ -d "$from" ]; then
  dl=none
else
  die "needs curl or wget"
fi
[ -z "$token" ] || [ "$dl" = curl ] || die "downloading with a token needs curl"

tmp=$(mktemp -d 2>/dev/null || mktemp -d -t synaptext-install)
trap 'rm -rf "$tmp"' EXIT
trap 'exit 1' HUP INT TERM

# get URL OUT [ACCEPT]: download URL to OUT, failing on any HTTP error. The token goes to curl on stdin, never on
# the command line (where other users could read it), and curl does not pass it on to the host a redirect leads to.
get() {
  if [ "$dl" = wget ]; then
    wget -q -O "$2" "$1"
  elif [ -n "$token" ]; then
    printf 'header = "Authorization: Bearer %s"\nheader = "Accept: %s"\n' "$token" "${3:-*/*}" |
      curl -fsSL --retry 3 --proto '=https' -K - -o "$2" "$1"
  else
    curl -fsSL --retry 3 --proto '=https' -H "Accept: ${3:-*/*}" -o "$2" "$1"
  fi
}

# asset_id NAME < release.json: the API id of the release asset called NAME. Each asset object lists its
# ".../releases/assets/<id>" url before its name; the release's own url and name never match that pattern.
asset_id() {
  # shellcheck disable=SC2020 # each of the five characters becomes a newline, one by one, on purpose
  tr ',{}[]' '\n\n\n\n\n' | awk -v want="$1" '
    /"url": *"[^"]*\/releases\/assets\/[0-9]+"/ { s = $0; sub(/.*\/releases\/assets\//, "", s); sub(/".*/, "", s); id = s; next }
    /"name": *"/ { s = $0; sub(/^[^:]*: *"/, "", s); sub(/".*/, "", s); if (s == want && id != "") { print id; exit } }'
}

hint="if only prereleases exist so far, name one with --version; a private fork named with --repo needs GH_TOKEN"
if [ -n "$from" ]; then
  # A directory or a mirror with the same files as a release; the checksum below is checked all the same.
  tag="files from $from"
  if [ -d "$from" ]; then
    for f in "$asset" SHA256SUMS; do
      [ -f "$from/$f" ] || die "$from has no $f"
      cp "$from/$f" "$tmp/$f"
    done
  else
    case $from in https://*) ;; *) die "--from takes a directory or an https:// URL, got '$from'" ;; esac
    for f in SHA256SUMS "$asset"; do get "${from%/}/$f" "$tmp/$f" || die "download of ${from%/}/$f failed"; done
  fi
elif [ -n "$token" ]; then
  # Through the API, which serves private releases to a token that can read the repository.
  if [ "$version" = latest ]; then rel=$api/repos/$slug/releases/latest; else rel=$api/repos/$slug/releases/tags/$version; fi
  get "$rel" "$tmp/release.json" application/vnd.github+json ||
    die "no release '$version' in $slug that this token can read ($rel); if only prereleases exist so far, name one with --version"
  tag=$(tr ',' '\n' <"$tmp/release.json" | sed -n 's/^ *"tag_name": *"\([^"]*\)".*/\1/p' | head -n 1)
  for f in "$asset" SHA256SUMS; do
    id=$(asset_id "$f" <"$tmp/release.json")
    [ -n "$id" ] || die "release ${tag:-$version} of $slug has no asset $f; $from_source"
    get "$api/repos/$slug/releases/assets/$id" "$tmp/$f" application/octet-stream || die "download of $f failed"
  done
else
  if [ "$version" = latest ]; then base=$web/$slug/releases/latest/download; else base=$web/$slug/releases/download/$version; fi
  tag=$version
  get "$base/SHA256SUMS" "$tmp/SHA256SUMS" || die "no release '$version' of $slug at $base; $hint"
  get "$base/$asset" "$tmp/$asset" || die "download of $base/$asset failed; $from_source"
fi

sha256() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | cut -d ' ' -f 1
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | cut -d ' ' -f 1
  elif command -v openssl >/dev/null 2>&1; then
    openssl dgst -sha256 -r "$1" | cut -d ' ' -f 1
  else
    die "needs sha256sum, shasum or openssl to verify the download"
  fi
}
want=$(awk -v f="$asset" '$2 == f || $2 == "*" f { print $1; exit }' "$tmp/SHA256SUMS")
[ -n "$want" ] || die "SHA256SUMS of ${tag:-$version} has no line for $asset"
got=$(sha256 "$tmp/$asset")
[ "$got" = "$want" ] || die "checksum mismatch for $asset: SHA256SUMS says $want, the download is $got"
say "sha256 ok: $asset $got"

mkdir -p "$tmp/x"
tar -xzf "$tmp/$asset" -C "$tmp/x"
[ -f "$tmp/x/synaptext" ] || die "$asset has no synaptext binary"
mkdir -p "$dir"
cp "$tmp/x/synaptext" "$dir/.synaptext.new.$$"
chmod 755 "$dir/.synaptext.new.$$"
"$dir/.synaptext.new.$$" --version >/dev/null ||
  { rm -f "$dir/.synaptext.new.$$"; die "the downloaded synaptext does not run"; }
mv -f "$dir/.synaptext.new.$$" "$dir/synaptext"
# The older name, as a link: the binary shows the name it was started under (removed in a later release). Only
# where nothing else has that name: a `bench` that is not already a link to synaptext (another tool's, say) is kept.
linked=""
# shellcheck disable=SC2043 # a list of the older names; there is one today
for old in bench; do
  if [ -e "$dir/$old" ] || [ -L "$dir/$old" ]; then
    case $(readlink "$dir/$old" 2>/dev/null || true) in
      synaptext | "$dir/synaptext") ;;
      *) say "note: $dir/$old exists and is not a link to synaptext; left as it is (run synaptext under its own name)"; continue ;;
    esac
  fi
  ln -s synaptext "$dir/.$old.new.$$"
  mv -f "$dir/.$old.new.$$" "$dir/$old"
  "$dir/$old" --version >/dev/null || die "the link $dir/$old does not run"
  linked=", and $dir/$old (its older name) as a link to it"
done

say "installed $("$dir/synaptext" --version) (${tag:-$version}, $target) as $dir/synaptext$linked"
case :${PATH:-}: in
  *:"$dir":*) ;;
  *) say "$dir is not on PATH; add it, e.g.: export PATH=\"$dir:\$PATH\"" ;;
esac
