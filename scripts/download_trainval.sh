#!/usr/bin/env bash
# Download nuScenes trainval (meta + 10 blobs, 314 GB) a few at a time, resumable, without
# flooding the network.
#
#     scripts/download_trainval.sh [urls file] [download dir] [parallel] [rate]
#     scripts/download_trainval.sh scripts/trainval_urls.txt /mnt/c/Users/<you>/Downloads 2 20M
#
# urls file: one URL per line; default scripts/trainval_urls.txt, the public S3 links behind
# the buttons on nuscenes.org (register and accept the terms there first). Each file resumes
# from its .part if interrupted; it only gets its final name (v1.0-trainvalNN_blobs.tgz) once
# complete, which is what extract_trainval.sh waits for.
# parallel: simultaneous downloads (default 2; ten at once stalled a home connection).
# rate: per-download cap for curl, e.g. 20M (default: none).
# Measured 2026-10-30 with 2 x 20M: the 10 blobs in 3 h 21 min (~26 MB/s), 3 connection
# resets, all retried by curl.
set -euo pipefail

urls=${1:-$(dirname "$0")/trainval_urls.txt}; dest=${2:?download dir}; parallel=${3:-2}; rate=${4:-}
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
