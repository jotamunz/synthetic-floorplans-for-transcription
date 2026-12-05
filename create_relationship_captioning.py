"""The relationship captioning set of a split, in the conversation format of LLaVA and stored as a Hugging
Face dataset: per plan its id, its image (an `Image` feature, the PNG inside the row), its whole record
and one conversation of questions about some of its relationships, each answered by the two nodes it
links. The wording follows the relationship: joined wall segments in one line continue one another and
others meet; a door or the entrance opens into the room it borders, and a wall or a window borders it.

The relationships are labelled `R0`, `R1`, … and the nodes they link `N0`, `N1`, …, each in the record's
order. A conversation asks about `QUESTIONS` relationships, picked at random from the plan's seed, in the
order they are picked; the record is named once, by `<record>` in the first question. The questions and
the words of the answers are in `captioning_config/entity_vocabulary.json`, which the node captioning set
shares.

The splits are read and written as `captioning_utils.py` does for every captioning set.

    uv run create_relationship_captioning.py --dataset-dir ./predicted --split val --output-dir ./relationship-captioning
    uv run create_relationship_captioning.py --dataset-dir ./predicted --split train --output-dir ./relationship-captioning
"""

import math
import random

from datasets import Features, Image as ImageFeature, List, Value

from captioning_utils import RECORD_FEATURE, config, conversation_only, entity_conversation, parse_args, write_split

#: The questions, each with a place for the label it asks about and with the record before or after it,
#: and per type of relationship the forms of its answer, each its templates and the verbs that fit them.
VOCABULARY = config("entity_vocabulary.json")

#: How many of a plan's relationships its conversation asks about; a plan with fewer is asked about all.
QUESTIONS = 10

#: Two joined segments carry on in one line when the sine of the angle between them is below this, about 6°.
STRAIGHT = 0.1
#: The classes of the openings that open into the rooms they border; walls and windows border them.
DOORS = ("door", "outside door")

FEATURES = Features({"id": Value("string"), "image": ImageFeature(), "record": RECORD_FEATURE,
                     "conversations": List({"from": Value("string"), "value": Value("string")})})
SCHEMA = FEATURES.arrow_schema


def labels(record: dict) -> list:
    """'R0', 'R1', …: a label for every relationship of the record, in its order."""
    return [f"R{at}" for at in range(len(record["relationships"]))]


def straight(record: dict, first: int, second: int) -> bool:
    """Whether two joined wall segments carry on in one line: both run the same way, to within `STRAIGHT`,
    as a predicted segment can be tilted. A segment without length, or a node without points, runs no way."""
    directions = []
    for at in (first, second):
        points = record["nodes"][at].get("points")
        if not points:
            return False
        (x0, y0), (x1, y1) = points
        length = math.hypot(x1 - x0, y1 - y0)
        if length == 0:
            return False
        directions.append(((x1 - x0) / length, (y1 - y0) / length))
    (ax, ay), (bx, by) = directions
    return abs(ax * by - ay * bx) < STRAIGHT


def wording(record: dict, relationship: dict) -> str:
    """The wording a relationship is answered in: its type, except that joined wall segments in one line
    continue one another, and that a door or the entrance opens into the room it borders."""
    first, second = relationship["nodes"]
    if relationship["type"] == "joined" and straight(record, first, second):
        return "continues"
    if relationship["type"] == "borders" and record["nodes"][first]["class"] in DOORS:
        return "opens"
    return relationship["type"]


def answer(rng: random.Random, record: dict, relationship: dict) -> str:
    """'N3 meets N7', 'N7 and N3 are connected', 'N8 continues N3', 'N41 sits in N3', 'N3 contains N41',
    'N3 borders N44', 'N12 opens into N44', 'N44 is entered through N12' …: the two nodes it links. A form
    of its wording is picked, then one of its templates and verbs; in a template `a` and `b` are the nodes
    in the record's order. A verb can place a node itself, as in 'has {a} on its boundary'."""
    first, second = relationship["nodes"]
    nodes = {"a": f"N{first}", "b": f"N{second}"}
    form = rng.choice(VOCABULARY["relationships"][wording(record, relationship)])
    verb = rng.choice(form["verbs"]).format(**nodes)
    return rng.choice(form["templates"]).format(verb=verb, **nodes)


def conversation(record: dict) -> list:
    """Questions about some of the plan's relationships, each answered by the nodes it links."""
    rng = random.Random(record["seed"])
    return entity_conversation(rng, VOCABULARY["prompts"], labels(record), QUESTIONS,
                               lambda at: answer(rng, record, record["relationships"][at]))


def main() -> None:
    write_split(parse_args("The LLaVA relationship captioning set of a split.", "relationship-captioning"), SCHEMA,
                conversation_only(conversation))


if __name__ == "__main__":
    main()
