#!/usr/bin/env bash
# The QA set, from a built synthetic dataset (build_synthetic.sh) in SOURCE, its true records: per split its
# Parquet shards in OUT/data; then the counts and the card.
set -euo pipefail
SOURCE="${1:-synthetic}"
OUT="${2:-qa}"
for split in train val test; do
    uv run create_qa.py --dataset-dir "$SOURCE" --split "$split" --output-dir "$OUT"
done
uv run describe_qa.py --dataset-dir "$OUT" --card dataset_cards/synthetic-floorplans-qa.md
