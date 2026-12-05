"""What the captioning sets share: their configs, their arguments, and writing a split of rows.

The images and records are the ones `draw_records.py` wrote. Each part of the split (`train-00` …, or
the split itself if it is whole) becomes one Parquet shard, `data/{split}-0000k-of-0000n.parquet`, in
seed order, with the dataset's features in its schema, so that `load_dataset` and the dataset viewer
read the images as images. A row holds its plan's record, and its id is the plan's seed.

Every set reads a record as a transcribing model writes it (`as_predicted`): a true record's furniture
is put among its nodes, after the plan's, so that a set built from true records and one built from a
model's predictions number their nodes alike, and publish the same record.
"""

import argparse
import io
import json
import multiprocessing
import random
import re
from pathlib import Path
from typing import Callable

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from datasets import List, Value
from PIL import Image

#: The feature of a row's record: its nodes, the furniture among them, and relationships (`as_predicted`).
RECORD_FEATURE = {"nodes": List({"class": Value("string"), "points": List(List(Value("float64")))}),
                  "relationships": List({"type": Value("string"), "nodes": List(Value("int64"))})}

#: What stands for the image a set's model is shown, in its first question only, for the training code to
#: replace by the image's features.
IMAGE_TOKEN = "<image>"
#: What stands for the record in the node and relationship captioning sets and the QA set, in their first
#: question only, for the training code to replace by the record's embeddings.
RECORD_TOKEN = "<record>"

#: Rows per row group, as `datasets` writes image datasets.
ROW_GROUP = 100
#: How many plans are read and encoded at a time.
BLOCK = 4096


def config(name: str) -> dict:
    """A config of `captioning_config/`, by its file name."""
    return json.loads((Path(__file__).parent / "captioning_config" / name).read_text(encoding="utf-8"))


def parse_args(description: str, output_dir: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--dataset-dir", type=Path, default=Path("synthetic"))
    parser.add_argument("--split", required=True, help="A split, or the name its parts share: train for train-00 ….")
    parser.add_argument("--output-dir", type=Path, default=Path(output_dir))
    parser.add_argument("--workers", type=int, default=max(1, multiprocessing.cpu_count() - 1))
    return parser.parse_args()


def as_predicted(record: dict) -> dict:
    """Converts a record to its predicted format, with a single list of nodes and relationships."""
    if "furniture" not in record:
        return record
    plan = len(record["nodes"])
    furniture = record["furniture"]
    return {**{key: value for key, value in record.items() if key != "furniture"},
            "nodes": record["nodes"] + [{"class": node["class"], "points": node["points"]} for node in furniture["nodes"]],
            "relationships": record["relationships"] + [{**relationship, "nodes": [plan + at for at in relationship["nodes"]]}
                                                        for relationship in furniture["relationships"]]}


def stored_record(record: dict) -> dict:
    """A row's record: what the plan holds, its seed being the row's id already."""
    return {"nodes": record["nodes"], "relationships": record["relationships"]}


def articles(text: str) -> str:
    """'a' before a vowel made 'an', wherever the words put together set one there; not before 'one'."""
    return re.sub(r"\b([aA]) (?=[aeiou])(?!one\b|one-)", r"\1n ", text)


def entity_conversation(rng: random.Random, prompts: list, labels: list, questions: int,
                        answer: Callable[[int], str]) -> list:
    """Questions about `questions` of the `labels`, picked at random in the order they are picked, each
    answered by `answer` of its position. Only the first question holds `RECORD_TOKEN`, as LLaVA names its
    image once."""
    turns = []
    for at in rng.sample(range(len(labels)), min(questions, len(labels))):
        asked = rng.choice(prompts).format(label=labels[at])
        if turns:
            asked = asked.replace(RECORD_TOKEN, "").strip()
        turns += [{"from": "human", "value": asked}, {"from": "gpt", "value": answer(at)}]
    return turns


def png(image: np.ndarray) -> bytes:
    out = io.BytesIO()
    Image.fromarray(image).save(out, format="PNG", optimize=True)
    return out.getvalue()


def image_size(shard: Path) -> int:
    first = pq.ParquetFile(shard).read_row_group(0, columns=["image"]).column("image")[0].as_py()
    return Image.open(io.BytesIO(first["bytes"])).width


def parts(dataset_dir: Path, split: str) -> list:
    whole = dataset_dir / f"{split}_labels.jsonl"
    found = [whole] if whole.exists() else sorted(dataset_dir.glob(f"{split}-*_labels.jsonl"))
    if not found:
        raise FileNotFoundError(f"No {split}_labels.jsonl or {split}-*_labels.jsonl in {dataset_dir}")
    return [path.name[: -len("_labels.jsonl")] for path in found]


def conversation_only(conversation: Callable[[dict], list]) -> Callable[[dict], dict]:
    """The columns of a set whose rows hold nothing of their own but a conversation."""
    return lambda record: {"conversations": conversation(record)}


def row(record: dict, image: bytes, columns: Callable[[dict], dict]) -> dict:
    """A plan's row: what every set holds, its id, its image and its record, and then the set's own
    columns, its conversation and whatever goes with it."""
    name = f"{record['seed']:07d}"
    return {"id": name, "image": {"bytes": image, "path": f"{name}.png"}, "record": stored_record(record),
            **columns(record)}


def write_split(args: argparse.Namespace, schema: pa.Schema, columns: Callable[[dict], dict]) -> None:
    """The split's rows, each a record with its image as a PNG and the set's own columns, into a shard per part."""
    names = parts(args.dataset_dir, args.split)
    data_dir = args.output_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    # The split's shards from an earlier run go, as their number may differ.
    for stale in data_dir.glob(f"{args.split}-*-of-*.parquet"):
        stale.unlink()
    with multiprocessing.Pool(args.workers) as pool:
        for index, part in enumerate(names):
            images = np.load(args.dataset_dir / f"{part}_images.npy", mmap_mode="r")
            with open(args.dataset_dir / f"{part}_labels.jsonl", encoding="utf-8") as lines:
                records = [as_predicted(json.loads(line)) for line in lines]
            if len(records) != len(images):
                raise ValueError(f"{part}: {len(records)} records but {len(images)} images")
            shard = data_dir / f"{args.split}-{index:05d}-of-{len(names):05d}.parquet"
            # Written under a partial name first, so that a shard under its own name is always whole.
            partial = shard.with_suffix(".parquet.part")
            with pq.ParquetWriter(partial, schema) as writer:
                # Read from the memmap a block at a time, so that a part of any size fits in memory.
                for start in range(0, len(records), BLOCK):
                    block = records[start:start + BLOCK]
                    encoded = pool.map(png, [np.asarray(images[at]) for at in range(start, start + len(block))], chunksize=32)
                    rows = [row(record, image, columns) for record, image in zip(block, encoded)]
                    writer.write_table(pa.Table.from_pylist(rows, schema=schema), row_group_size=ROW_GROUP)
            partial.replace(shard)
            print(f"{part}: {len(records)} plans into {shard.name}", flush=True)
