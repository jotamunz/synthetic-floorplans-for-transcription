"""The node captioning set of a split, in the conversation format of LLaVA and stored as a Hugging Face
dataset: per plan its id, its image (an `Image` feature, the PNG inside the row), its record and one
conversation of questions about some of its nodes, each answered by the node's class, which way it runs
(walls and openings only) and the sides of the plan it is clearly on; a room, which has no points, by the
middle of what it borders.

The nodes are labelled `N0`, `N1`, … in the record's order. A conversation asks about `QUESTIONS` of them,
picked at random from the plan's seed, in the order they are picked; the record is named once, by
`<record>` in the first question. The questions and the words of the answers are in
`captioning_config/entity_vocabulary.json`, which the relationship captioning set shares. Which way a
node runs and where it lies is worked out in `plan_facts.py`.

The splits are read and written as `captioning_utils.py` does for every captioning set.

    uv run create_node_captioning.py --dataset-dir ./predicted --split val --output-dir ./node-captioning
    uv run create_node_captioning.py --dataset-dir ./predicted --split train --output-dir ./node-captioning
"""

import random

from datasets import Features, Image as ImageFeature, List, Value

from captioning_utils import RECORD_FEATURE, articles, config, conversation_only, entity_conversation, parse_args, write_split
from plan_facts import Entity, Facts

#: The questions, each with a place for the label it asks about and with the record before or after it,
#: the templates of an answer with and without a position, and its words: a list per direction, row and
#: column (see `plan_facts.py`), what it calls the plan, and the names of the classes it names differently.
VOCABULARY = config("entity_vocabulary.json")

#: What each class is called: the names every set shares, except where the entity config names a class
#: differently. A wall here is one piece of the record, so walls are named as segments; the
#: image captioning set counts walls as the drawing shows them, each straight wall once.
CLASSES = {**config("shared_vocabulary.json")["classes"], **VOCABULARY.get("classes", {})}

#: How many of a plan's nodes its conversation asks about; a plan with fewer is asked about all.
QUESTIONS = 10

FEATURES = Features({"id": Value("string"), "image": ImageFeature(), "record": RECORD_FEATURE,
                     "conversations": List({"from": Value("string"), "value": Value("string")})})
SCHEMA = FEATURES.arrow_schema


def labels(record: dict) -> list:
    """'N0', 'N1', …: a label for every node of the record, in its order."""
    return [f"N{at}" for at in range(len(record["nodes"]))]


def answer(rng: random.Random, entity: Entity) -> str:
    """'a horizontal window at the top left of the floor plan', 'a vertical doorway at the bottom of the
    layout', 'a horizontal partition wall segment in the floorplan', 'a bed at the top right of the layout',
    'a bedroom at the top left of the floor plan' …: only the sides it is clearly on are named, and the way
    it runs only for a wall or an opening."""
    position = " ".join(f"{rng.choice(VOCABULARY['rows'][entity.row])} {rng.choice(VOCABULARY['columns'][entity.column])}".split())
    undirected = "undirected_" if entity.direction is None else ""
    template = VOCABULARY[f"{undirected}answer" if position else f"{undirected}unplaced_answer"]
    direction = "" if entity.direction is None else rng.choice(VOCABULARY["directions"][entity.direction])
    return articles(template.format(direction=direction, kind=rng.choice(CLASSES[entity.kind]["singular"]),
                                    position=position, plan=rng.choice(VOCABULARY["plans"])))


def conversation(record: dict) -> list:
    """Questions about some of the plan's nodes, each answered by what it is and where."""
    rng = random.Random(record["seed"])
    entities = Facts(record).entities
    return entity_conversation(rng, VOCABULARY["prompts"], labels(record), QUESTIONS,
                               lambda at: answer(rng, entities[at]))


def main() -> None:
    write_split(parse_args("The LLaVA node captioning set of a split.", "node-captioning"), SCHEMA,
                conversation_only(conversation))


if __name__ == "__main__":
    main()
