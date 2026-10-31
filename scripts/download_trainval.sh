#!/usr/bin/env bash
# Download nuScenes trainval blobs a few at a time, resumable, without flooding the network.
#
#     scripts/download_trainval.sh ~/data/trainval_urls.txt /mnt/c/Users/<you>/Downloads [parallel] [rate]
#
# urls file: the download links copied from nuscenes.org (right-click -> copy link), one per
# line. They're signed and expire: when one stops working, paste a fresh link and re-run;
# each file resumes from its .part instead of starting over. A file only gets its final
# name (v1.0-trainvalNN_blobs.tgz) once complete, which is what extract_trainval.sh waits for.
# parallel: simultaneous downloads (default 2). rate: per-download cap for curl, e.g. 20M
# (default: none).
set -euo pipefail

urls=${1:?urls file}; dest=${2:?download dir}; parallel=${3:-2}; rate=${4:-}
mkdir -p "$dest"

fetch() {
    local url=$1 dest=$2 rate=$3
    local name; name=$(basename "${url%%\?*}")
    if [ -e "$dest/$name" ]; then echo "have $name"; return 0; fi
    echo "$(date +%T) start $name"
    if curl -fL --retry 10 --retry-delay 10 --retry-all-errors -C - ${rate:+--limit-rate "$rate"} \
        -sS -o "$dest/$name.part" "$url"; then
        mv "$dest/$name.part" "$dest/$name"
        echo "$(date +%T) done $name"
    else
        echo "$(date +%T) FAILED $name (expired link? paste a fresh one and re-run; it resumes)"
    fi
}
export -f fetch

grep -v '^\s*$' "$urls" | xargs -P "$parallel" -I{} bash -c 'fetch "$1" "$2" "$3"' _ {} "$dest" "$rate"
