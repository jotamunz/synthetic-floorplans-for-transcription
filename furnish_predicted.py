"""Predicted records with a furnishing, so that `draw_records.py` draws the furniture they predict.

A predicted furniture node is its class and the corners of its ink box, back-left then front-right,
which give the way it faces. Each becomes an item drawn into that box; what the prediction does not
hold is left out, and a dining table is drawn without chairs. The plan's look and scale -- the style
it is drawn in and its pixels per metre -- are taken from the true record of the same seed, which
lies on the same line of `--truth`.

The record is otherwise kept as the model wrote it, its furniture among its nodes and every relationship,
wrong ones too, so that its nodes and relationships stay in the order of their embeddings.

    uv run furnish_predicted.py --records predicted_records.jsonl --truth ./synthetic-rooms/val_labels.jsonl --output ./predicted/val_labels.jsonl
"""

import argparse
import json
from pathlib import Path

import icons


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predicted records with a furnishing to draw them from.")
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--truth", type=Path, required=True, help="The true labels of the same seeds, in the same order.")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def facing(points: list) -> int:
    """The way an item faces, from the order of its corners (`icons.furniture_record`); down if they
    are level."""
    (x0, y0), (x1, y1) = points
    if x0 == x1 or y0 == y1:
        return 0
    return {(True, True): 0, (False, True): 1, (False, False): 2, (True, False): 3}[(x0 < x1, y0 < y1)]


def furnishing(record: dict, truth: dict) -> dict:
    items = []
    for node in record["nodes"]:
        if node["class"] in icons.SYMBOLS:
            (x0, y0), (x1, y1) = node["points"]
            items.append({"kind": node["class"], "box": [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)],
                          "facing": facing(node["points"]),
                          # A dining table's symbol needs its chairs per side, which are not predicted.
                          **({"chairs": [0, 0, 0, 0]} if node["class"] == "dining" else {})})
    return {"look": truth["furnishing"]["look"], "scale": truth["furnishing"]["scale"], "items": items}


def main() -> None:
    args = parse_args()
    with open(args.records, encoding="utf-8") as records, open(args.truth, encoding="utf-8") as truths, \
            open(args.output, "w", encoding="utf-8") as out:
        for line, true_line in zip(records, truths, strict=True):
            record, truth = json.loads(line), json.loads(true_line)
            if record["seed"] != truth["seed"]:
                raise ValueError(f"predicted seed {record['seed']} is on the line of true seed {truth['seed']}")
            out.write(json.dumps({**record, "furnishing": furnishing(record, truth)}) + "\n")


if __name__ == "__main__":
    main()
