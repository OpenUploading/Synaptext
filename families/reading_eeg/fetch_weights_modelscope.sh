#!/usr/bin/env bash
# Put the Hugging Face weights this family loads by name into the HF hub cache ($HF_HOME/hub), downloaded
# from ModelScope copies and checked byte for byte against Hugging Face before they are linked in.
#
# Why: on a network where huggingface.co and hf-mirror.com give ~60-200 kB/s per connection (a 3 GB model takes
# ~5 h); ModelScope with 8 connections gives ~2 MB/s. Every file is verified against the HF tree listing of
# the pinned commit (https://huggingface.co/api/models/<repo>/tree/<commit>): sha256 = lfs.oid for LFS
# files, git blob sha1 = oid for the rest. A file that does not match is deleted and the script fails.
#
# Why t5-large comes as pytorch_model.bin, not model.safetensors: envs/reading_eeg_wang has torch 1.9.0,
# and safetensors' torch loader calls torch.frombuffer (torch >= 1.10), so transformers 4.34.1 fails on
# model.safetensors with "module 'torch' has no attribute 'frombuffer'". With only pytorch_model.bin in
# the cache and HF offline (re_env.sh wang defaults to RE_OFFLINE=1), from_pretrained("t5-large") falls
# back to the .bin, as it does for facebook/bart-large (no safetensors on its main branch).
#
# Usage:  bash families/reading_eeg/fetch_weights_modelscope.sh [cache repo id, e.g. t5-large]
# Two processes with different repo ids can run at once (separate staging dirs); throughput is per connection.
set -euo pipefail
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
# shellcheck disable=SC1091
source "$(dirname "${BASH_SOURCE[0]}")/../lib/workspace.sh"   # SYNAPTEXT_ROOT, else ~/.synaptext; HF_HOME
HUB=$HF_HOME/hub
ONLY=${1:-}
STAGE=$SYNAPTEXT_ROOT/tmp/modelscope_staging
NICE="nice -n 19"

# cache repo id    HF commit                                  ModelScope repo          file                    HF oid                                                            kind
WEIGHTS="
t5-large             150ebc2c4b72291e770f58e6057481c8d2ed331a   Acaller/google-t5-large  pytorch_model.bin       c4d6bbca0f16985807fbe5089ac5be9643e4493c2b8a1772a6e15de1219989ba  lfs
t5-large             150ebc2c4b72291e770f58e6057481c8d2ed331a   Acaller/google-t5-large  config.json             e4be09f2bfa7ed03596de9bdad4ddc0c7bdff4c1                          git
t5-large             150ebc2c4b72291e770f58e6057481c8d2ed331a   Acaller/google-t5-large  generation_config.json  d52815623b46b7db1c4b957b5a83a8ad30b0146a                          git
t5-large             150ebc2c4b72291e770f58e6057481c8d2ed331a   Acaller/google-t5-large  spiece.model            4e28ff6ebdf584f5372d9de68867399142435d9a                          git
t5-large             150ebc2c4b72291e770f58e6057481c8d2ed331a   Acaller/google-t5-large  tokenizer.json          41911369be79611d82d152725113e66206bd7b79                          git
google/flan-t5-large 0613663d0d48ea86ba8cb3d7a44f0f65dc596a2a   google/flan-t5-large     model.safetensors       a9dd06ce490f139af36e9eb77dd3758b4fd07a08a73d5a1abe5ff2591e2d388e  lfs
google/flan-t5-large 0613663d0d48ea86ba8cb3d7a44f0f65dc596a2a   google/flan-t5-large     config.json             52d6c53a0bc88c7d1fe251e9643ce8aaf1c13e2e                          git
google/flan-t5-large 0613663d0d48ea86ba8cb3d7a44f0f65dc596a2a   google/flan-t5-large     generation_config.json  d52815623b46b7db1c4b957b5a83a8ad30b0146a                          git
google/flan-t5-large 0613663d0d48ea86ba8cb3d7a44f0f65dc596a2a   google/flan-t5-large     special_tokens_map.json 2c19eb6e3b583f52d34b903b5978d3d30b6b7682                          git
google/flan-t5-large 0613663d0d48ea86ba8cb3d7a44f0f65dc596a2a   google/flan-t5-large     spiece.model            d60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86  lfs
google/flan-t5-large 0613663d0d48ea86ba8cb3d7a44f0f65dc596a2a   google/flan-t5-large     tokenizer.json          fc669fbad1a6a82119ca3e1fa75db33ee22ca47d                          git
google/flan-t5-large 0613663d0d48ea86ba8cb3d7a44f0f65dc596a2a   google/flan-t5-large     tokenizer_config.json   031ce30f2198693aabefeac9588257b81658d7f4                          git
"

digest () {   # file kind -> sha256 (lfs) or git blob sha1 (git)
  if [ "$2" = lfs ]; then $NICE sha256sum "$1" | cut -d' ' -f1; else git hash-object --no-filters "$1"; fi
}

echo "$WEIGHTS" | while read -r repo commit ms file oid kind; do
  [ -n "$repo" ] || continue
  [ -z "$ONLY" ] || [ "$repo" = "$ONLY" ] || continue
  d=$HUB/models--${repo//\//--}
  blob=$d/blobs/$oid
  link=$d/snapshots/$commit/$file
  mkdir -p "$d/blobs" "$d/snapshots/$commit" "$d/refs"
  [ -f "$d/refs/main" ] || echo -n "$commit" > "$d/refs/main"
  [ "$(cat "$d/refs/main")" = "$commit" ] || echo "WARN: $d/refs/main is $(cat "$d/refs/main"), linking into $commit"
  if [ -f "$blob" ] && [ "$(digest "$blob" "$kind")" = "$oid" ]; then
    echo "cached   $repo/$file"
  else
    s=$STAGE/${repo//\//--}
    mkdir -p "$s"
    $NICE aria2c -q -c -x 8 -s 8 -k 16M --file-allocation=none --auto-file-renaming=false --allow-overwrite=true \
      --max-tries=10 --retry-wait=30 -d "$s" -o "$file" "https://modelscope.cn/models/$ms/resolve/master/$file"
    got=$(digest "$s/$file" "$kind")
    if [ "$got" != "$oid" ]; then
      echo "ERROR: $ms/$file has $kind digest $got, Hugging Face $repo@$commit says $oid" >&2
      rm -f "$s/$file"; exit 1
    fi
    mv "$s/$file" "$blob"
    echo "verified $repo/$file  $kind $oid  (from modelscope.cn/$ms)"
  fi
  ln -sfn "../../blobs/$oid" "$link"
done
rmdir "$STAGE"/* "$STAGE" 2>/dev/null || true
du -sh "$HUB/models--t5-large" "$HUB/models--google--flan-t5-large" 2>/dev/null || true
