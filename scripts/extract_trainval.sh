#!/usr/bin/env bash
# Extract nuScenes trainval from the downloaded .tgz files, keeping only what the project uses:
# the metadata, samples/ (keyframes, every sensor) and sweeps/LIDAR_TOP (multi-sweep lidar).
# Camera and radar sweeps are most of the bytes and nothing reads them.
#
#     scripts/extract_trainval.sh /mnt/c/Users/<you>/Downloads ~/data/nuscenes-trainval [--wait]
#
# A browser only gives a download its final name once it's complete, so a present
# v1.0-trainvalNN_blobs.tgz is a finished one. Each archive gets a marker in
# <dest>/.extracted/ when done, so re-running skips finished work. --wait keeps polling until
# all 10 blobs are extracted, so it can start while downloads are still running.
# Finishes with a count check against sample_data.json (scripts/check_trainval.py).
set -euo pipefail

src=${1:?downloads dir}; dest=${2:?destination}; wait=${3:-}
mkdir -p "$dest/.extracted"
gunzip_cmd=$(command -v pigz || command -v gzip)

extract() {  # archive, then tar member patterns
    local tgz=$1; shift
    local name; name=$(basename "$tgz")
    [ -e "$dest/.extracted/$name" ] && return 0
    echo "$(date +%T) extracting $name"
    local t0=$SECONDS
    "$gunzip_cmd" -dc "$tgz" | tar -x -C "$dest" --wildcards "$@"
    touch "$dest/.extracted/$name"
    echo "$(date +%T) done $name in $((SECONDS - t0)) s"
}

[ -e "$src/v1.0-trainval_meta.tgz" ] && extract "$src/v1.0-trainval_meta.tgz" '*'

while true; do
    for i in $(seq -w 1 10); do
        f="$src/v1.0-trainval${i}_blobs.tgz"
        [ -e "$f" ] && extract "$f" 'samples/*' 'sweeps/LIDAR_TOP/*'
    done
    n=$(find "$dest/.extracted" -name 'v1.0-trainval*_blobs.tgz' | wc -l)
    [ "$n" -ge 10 ] && break
    [ "$wait" = "--wait" ] || { echo "$n/10 blobs extracted; re-run (or pass --wait) for the rest"; exit 0; }
    sleep 60
done
echo "$(date +%T) all 10 blobs extracted"
uv run python scripts/check_trainval.py "$dest"
