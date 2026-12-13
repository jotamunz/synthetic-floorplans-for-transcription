"""A QA dataset folder's `metadata.json`, counting per split its plans and the questions they are asked: by
family, by operation, by frame and by how many relations they follow, and per family how often each
answer is given; and its card copied in as `README.md`. It reads the shards as they were written, so it
describes what a build actually holds.

    uv run describe_qa.py --dataset-dir ./qa --card dataset_cards/synthetic-floorplans-qa.md
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

from captioning_utils import image_size

#: How many rows are read at a time, without their images.
BATCH = 1024


def by_count(counter: Counter) -> dict:
    """A count of each value, the most common first."""
    return dict(counter.most_common())


def answer_given(question: dict) -> str:
    """A question's answer as counted: its JSON, or for a choice the option it gives, not the options
    offered beside it."""
    if question["answer_type"] == "choice":
        return json.dumps(json.loads(question["answer"])["correct"])
    return question["answer"]


def describe(shards: list) -> dict:
    """The counts of a split, from its Parquet shards."""
    seeds, per_plan = [], Counter()
    families, operations, frames, relations = Counter(), Counter(), Counter(), Counter()
    answers = {}
    for shard in shards:
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=BATCH, columns=["id", "questions"]):
            for row in batch.to_pylist():
                seeds.append(int(row["id"]))
                per_plan[len(row["questions"])] += 1
                for question in row["questions"]:
                    families[question["family"]] += 1
                    operations.update(question["operations"])
                    frames.update(question["frame"])
                    relations[question["relations"]] += 1
                    answers.setdefault(question["family"], Counter())[answer_given(question)] += 1
    return {"plans": len(seeds), "seeds": [min(seeds), max(seeds)], "shards": len(shards),
            "questions": sum(families.values()),
            "questions per plan": dict(sorted(per_plan.items())),
            "families": by_count(families),
            "operations": by_count(operations),
            "frames": by_count(frames),
            "relations": dict(sorted(relations.items())),
            "answers": {family: by_count(answers[family]) for family in sorted(answers)}}


def main() -> None:
    parser = argparse.ArgumentParser(description="Describe a QA dataset folder.")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--card", type=Path, required=True)
    args = parser.parse_args()
    splits = {}
    for shard in sorted((args.dataset_dir / "data").glob("*.parquet")):
        splits.setdefault(shard.name.split("-")[0], []).append(shard)
    described = {}
    for name, shards in splits.items():
        described[name] = describe(shards)
        print(name, described[name]["plans"], "plans,", described[name]["questions"], "questions", flush=True)
    size = image_size(next(iter(splits.values()))[0])
    (args.dataset_dir / "metadata.json").write_text(json.dumps({
        "format": "llava-conversations-v1",
        "source": "true records of synthetic.py of synthetic-floorplans-for-transcription, one per row",
        "images": f"{size} x {size} grayscale PNG, an Image feature in the row, drawn from the record by draw.py",
        "questions": "families of qa_families.py, answers worked out from the record by plan_facts.py",
        "splits": described,
    }, indent=2), encoding="utf-8")
    (args.dataset_dir / "README.md").write_text(args.card.read_text(encoding="utf-8"), encoding="utf-8")


if __name__ == "__main__":
    main()
