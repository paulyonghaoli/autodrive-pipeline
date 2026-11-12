#!/usr/bin/env bash
# M5's labeling-budget experiment (docs/results/m5_budget_experiment.md), end to end:
# round 0 (75 random train scenes), then 75 more chosen three ways (random, CLIP-mined,
# round-0 uncertainty), each 150-scene set trained from scratch with seeds 0 and 1 for the
# same 12,000 steps, then the paired comparisons. About 1.5 h (8 training runs of ~11 min) on an RTX 5090 Laptop.
#
#   scripts/budget_experiment.sh [OUT_DIR]     # run from a directory whose .env is trainval
#
# Needs the trainval ingest, the detection index (make detect-index) and the CLIP
# embeddings (make mine). Scene lists go to OUT_DIR (default ./budget); runs to
# $DATA_OUT/detect_runs/tv-r{0,1}-*. A finished run is skipped, so it's safe to re-run.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
OUT=${1:-budget}
STEPS=${STEPS:-12000}
mkdir -p "$OUT"
set -a; . ./.env; set +a
py() { uv run --project "$REPO" python -m "$@"; }
train() {  # train <scene file> <run name> <seed>
  if [ -f "$DATA_OUT/detect_runs/$2/metrics.json" ]; then echo "skip $2 (done)"; return; fi
  py detect.train --train "@$1" --val val --steps "$STEPS" --workers 12 --log-every 500 \
    --seed "$3" --name "$2"
}

# Round 0: the seed set, and the model whose weak slices and uncertainty pick round 1.
py detect.select seed --n 75 --seed 0 > "$OUT/seed.txt"
for s in 0 1; do train "$OUT/seed.txt" "tv-r0-seed75-s$s" "$s"; done
py detect.report tv-r0-seed75-s0 tv-r0-seed75-s1 > "$OUT/round0_slices.md"

# Round 1: 75 more scenes, three ways. The mined queries were written from round 0's weakest
# slices (bicycle, construction vehicle, motorcycle) before any selection was run.
py detect.select random --exclude "$OUT/seed.txt" --n 75 --seed 0 > "$OUT/random_add.txt"
py detect.select mined --exclude "$OUT/seed.txt" --n 75 \
  --query "a cyclist riding a bicycle on the road" \
  --query "a construction site with an excavator or a construction vehicle" \
  --query "a person riding a motorcycle or scooter in traffic" > "$OUT/mined_add.txt"
py detect.select uncertain --exclude "$OUT/seed.txt" --n 75 --model tv-r0-seed75-s0 \
  > "$OUT/uncertain_add.txt"

for strat in random mined uncertain; do
  cat "$OUT/seed.txt" "$OUT/${strat}_add.txt" > "$OUT/${strat}150.txt"
  for s in 0 1; do train "$OUT/${strat}150.txt" "tv-r1-${strat}150-s$s" "$s"; done
done

runs() { echo "tv-r1-$1150-s0,tv-r1-$1150-s1"; }
py detect.report tv-r1-{random,mined,uncertain}150-s{0,1} > "$OUT/round1_slices.md"
{
  py detect.paired --a "$(runs mined)" --b "$(runs random)"
  py detect.paired --a "$(runs uncertain)" --b "$(runs random)"
  py detect.paired --a "$(runs mined)" --b "$(runs uncertain)"
} > "$OUT/paired.md"
echo "done: $OUT/paired.md"
