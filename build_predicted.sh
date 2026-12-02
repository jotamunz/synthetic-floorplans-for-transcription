#!/usr/bin/env bash
# The predicted dataset, from a transcribing model's output in SOURCE, a folder per part (val, test,
# train-00 …) with its predicted_records.jsonl: each part's records laid out as a built synthetic dataset's,
# OUT/{part}_labels.jsonl, then drawn from them, OUT/{part}_images.npy.
#
# The predicted furniture is drawn in the look and scale of the true plan of the same seed, from TRUTH,
# the built dataset the model read (furnish_predicted.py).
#
# A model writes its points in the drawing of the labels it was trained on, 256 px a side; the images
# are drawn at that size, so the records are kept as they are.
set -euo pipefail
SOURCE="${1:?usage: build_predicted.sh SOURCE TRUTH [OUT]}"
TRUTH="${2:?usage: build_predicted.sh SOURCE TRUTH [OUT]}"
OUT="${3:-predicted}"
mkdir -p "$OUT"
for records in "$SOURCE"/*/predicted_records.jsonl; do
    part="$(basename "$(dirname "$records")")"
    uv run furnish_predicted.py --records "$records" --truth "$TRUTH/${part}_labels.jsonl" --output "$OUT/${part}_labels.jsonl"
    uv run draw_records.py --dataset-dir "$OUT" --split "$part" --frame 256 --size 256
done
