"""The image captioning set of a split, in the conversation format of LLaVA and stored as a Hugging Face
dataset: per plan its id, its image (an `Image` feature, the PNG inside the row) and one conversation
asking for a detailed description of the image, answered by a listing of the flat its record holds.

A caption opens with how many rooms the flat has, balconies left out, and what they are, balconies
among them, in a shuffled order ('a five-room apartment with two bedrooms, a balcony, a kitchen, a living
room and a bathroom'). Then a sentence for every room but the balconies, naming the room first and then,
in a shuffled order, what furniture it has, which way its windows face, the balcony it opens onto and,
for a bedroom, its own bathroom; and one saying the entrance is in the living room and which way it
faces. These sentences come in a shuffled order. Nothing in a room is counted: a class it has more than
one of is named in the plural.
Several rooms of a kind are told apart only by their order in the caption ('a bedroom', 'another
bedroom'); the facts are worked out in `plan_facts.py`.

The question is one of LLaVA's detailed description prompts, taken in turn by seed; the caption's
choices are drawn from the seed too. The words are in `captioning_config/captioning_vocabulary.json`, and
the names of the classes, which every set shares, in `captioning_config/shared_vocabulary.json`.

The splits are read and written as `captioning_utils.py` does for every captioning set; the records are
the true ones, with their rooms and furniture.

    uv run create_captioning.py --dataset-dir ./synthetic-rooms --split val --output-dir ./captioning
    uv run create_captioning.py --dataset-dir ./synthetic-rooms --split train --output-dir ./captioning
"""

import random
import re

from datasets import Features, Image as ImageFeature, List, Value

from captioning_utils import RECORD_FEATURE, config, conversation_only, parse_args, write_split
from plan_facts import ENTRANCE, ROOMS, Facts

#: The questions and the words a caption is made of (see the module's description).
VOCABULARY = config("captioning_vocabulary.json")
#: Every class's singular and plural names, in the same order, so that a name can be taken in both.
CLASSES = config("shared_vocabulary.json")["classes"]

#: The questions, each phrase with the image before and after it.
PROMPTS = VOCABULARY["prompts"]

#: The furniture of a kitchen: in the living room, it is named together, as an open kitchen.
KITCHEN = ("counter", "sink", "hob", "fridge")

FEATURES = Features({"id": Value("string"), "image": ImageFeature(), "record": RECORD_FEATURE,
                     "conversations": List({"from": Value("string"), "value": Value("string")})})
SCHEMA = FEATURES.arrow_schema


def prompt(seed: int) -> str:
    """The question for a plan: the prompts in turn, by seed, so that consecutive plans get the next one."""
    return PROMPTS[seed % len(PROMPTS)]


class Names:
    """The names of the classes in one caption: each class is called the same throughout it, in the
    singular and the plural alike."""

    def __init__(self, rng: random.Random):
        self.rng = rng
        self.picked = {}

    def __call__(self, kind: str, plural: bool = False) -> str:
        names = CLASSES[kind]
        at = self.picked.setdefault(kind, self.rng.randrange(len(names["singular"])))
        return names["plural" if plural else "singular"][at]


def listed(items: list) -> str:
    """'a', 'a and b', 'a, b and c'."""
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


def furniture(rng: random.Random, names: Names, counts: dict) -> list:
    """'a bed', 'nightstands' …: every class a room has, uncounted, in a shuffled order."""
    items = [names(kind, plural=True) if count > 1 else f"a {names(kind)}" for kind, count in counts.items()]
    rng.shuffle(items)
    return items


def room_furniture(rng: random.Random, names: Names, kind: str, counts: dict) -> list:
    """What a room has: its furniture, and a living room's kitchen as a statement of its own, 'has an open
    kitchen with a sink and a hob', so that its pieces are not read as the living room's."""
    statements = []
    if kind == "living" and any(item in counts for item in KITCHEN):
        statements.append(rng.choice(VOCABULARY["open_kitchen"]).format(
            items=listed(furniture(rng, names, {item: counts[item] for item in KITCHEN if item in counts}))))
        counts = {item: count for item, count in counts.items() if item not in KITCHEN}
    if counts:
        statements.append(rng.choice(VOCABULARY["furnished"]).format(items=listed(furniture(rng, names, counts))))
    elif not statements:
        statements.append(rng.choice(VOCABULARY["unfurnished"]))
    return statements


def windows(rng: random.Random, names: Names, sides: list) -> str:
    """'has a window facing the top', 'has windows towards the left and top', 'has no windows'."""
    if not sides:
        return rng.choice(VOCABULARY["windows"]["none"])
    noun = names("window", plural=True) if len(sides) > 1 else f"a {names('window')}"
    # Each side once, in the order the windows come in the record.
    faced = [rng.choice(VOCABULARY["sides"][side]) for side in dict.fromkeys(sides)]
    return rng.choice(VOCABULARY["windows"]["some"]).format(windows=noun, sides=listed(faced))


def balcony(rng: random.Random, names: Names, counts: dict) -> str:
    """'a balcony with a bistro table and plants', 'a balcony'."""
    items = furniture(rng, names, counts)
    if not items:
        return f"a {names('balcony')}"
    return rng.choice(VOCABULARY["furnished_balcony"]).format(balcony=names("balcony"), items=listed(items))


def subject(rng: random.Random, names: Names, kind: str, nth: int, of: int) -> str:
    """'the kitchen', or for one of several rooms of a kind, by its order in the caption, 'a bedroom',
    'another bedroom', 'a third bedroom' …"""
    words = VOCABULARY["subjects"]
    form = "only" if of == 1 else "first" if nth == 0 else "second" if nth == 1 else "later"
    return rng.choice(words[form]).format(room=names(kind), ordinal=VOCABULARY["ordinals"][nth])


def clauses(statements: list) -> str:
    """'a', 'a, and b', 'a, b, and c': statements, which hold lists of their own, are set apart by commas."""
    return statements[0] if len(statements) == 1 else f"{', '.join(statements[:-1])}, and {statements[-1]}"


def room_sentence(rng: random.Random, names: Names, facts: Facts, room: int, nth: int, of: int) -> str:
    """'A bedroom has a window facing the left, opens onto a balcony with plants, and has a bed, nightstands
    and a wardrobe.' The room comes first; what is said of it, its furniture, its windows, its balconies
    and its own bathroom, in a shuffled order, all in one run or the first and then the rest ('; it also …')."""
    kind = facts.record["nodes"][room]["class"]
    statements = room_furniture(rng, names, kind, facts.room_furniture.get(room, {}))
    statements.append(windows(rng, names, facts.room_windows.get(room, [])))
    for other in facts.room_balconies.get(room, []):
        statements.append(rng.choice(VOCABULARY["balcony"]).format(
            balcony=balcony(rng, names, facts.room_furniture.get(other, {}))))
    for _ in facts.room_ensuites.get(room, []):
        statements.append(rng.choice(VOCABULARY["ensuite"]).format(bathroom=names("bathroom")))
    rng.shuffle(statements)
    template = rng.choice(VOCABULARY["sentences"])
    return template.format(subject=subject(rng, names, kind, nth, of), statements=clauses(statements),
                           first=statements[0], rest=clauses(statements[1:]))


def entrance_sentence(rng: random.Random, names: Names, facts: Facts) -> str | None:
    """'The entrance is in the living room and faces the left.'; None for a plan without one entrance."""
    room = facts.entrance_room
    if room is None:
        return None
    words = VOCABULARY["entrance"]
    template = rng.choice(words["unplaced"] if facts.entrance is None else words["placed"])
    side = "" if facts.entrance is None else rng.choice(VOCABULARY["sides"][facts.entrance])
    return template.format(entrance=names(ENTRANCE), living=names(facts.record["nodes"][room]["class"]), side=side)


def number(count: int) -> str:
    return VOCABULARY["numbers"][count] if count < len(VOCABULARY["numbers"]) else str(count)


def amount(names: Names, kind: str, count: int) -> str:
    """'a kitchen', 'two bedrooms': rooms are counted, furniture never."""
    return f"a {names(kind)}" if count == 1 else f"{number(count)} {names(kind, plural=True)}"


def opening(rng: random.Random, names: Names, facts: Facts) -> str:
    """'a five-room apartment layout with two bedrooms, a balcony, a kitchen, a living room and a bathroom':
    every room counts but the balconies, which are listed with the rest, in a shuffled order. The plan is
    called as the drawing shows it, a floor plan or a layout, or as the flat it is."""
    kinds = [facts.record["nodes"][room]["class"] for room in facts.room_nodes]
    rooms = [amount(names, kind, kinds.count(kind)) for kind in ROOMS if kind in kinds]
    rng.shuffle(rooms)
    plan = rng.choice(VOCABULARY["plans"]).format(count=number(sum(kind != "balcony" for kind in kinds)))
    return rng.choice(VOCABULARY["listing"]).format(plan=plan, rooms=listed(rooms))


def caption(record: dict) -> str:
    """'A three-room flat with a bedroom, a balcony, a living room and a bathroom. The bathroom has no
    windows, and has a toilet, a washbasin and a shower. The entrance is in the living room and faces the
    bottom. The bedroom …'

    The room sentences and the entrance's are shuffled; several rooms of a kind are numbered in the order
    they then come in. Every word choice and the order are drawn at random, from the plan's seed, so that
    a plan always gets the same caption.
    """
    rng = random.Random(record["seed"])
    facts = Facts(record)
    names = Names(rng)
    rooms = [room for room in facts.room_nodes if record["nodes"][room]["class"] != "balcony"]
    entrance = entrance_sentence(rng, names, facts)
    order = rooms + ([None] if entrance is not None else [])
    rng.shuffle(order)
    kinds = [record["nodes"][room]["class"] for room in rooms]
    seen = {}
    sentences = [opening(rng, names, facts)]
    for room in order:
        if room is None:
            sentences.append(entrance)
            continue
        kind = record["nodes"][room]["class"]
        nth = seen[kind] = seen.get(kind, -1) + 1
        sentences.append(room_sentence(rng, names, facts, room, nth, kinds.count(kind)))
    return " ".join(articles(sentence[0].upper() + sentence[1:] + ".") for sentence in sentences)


def articles(text: str) -> str:
    """'a' before a vowel made 'an', wherever the words put together set one there; not before 'one'."""
    return re.sub(r"\b([aA]) (?=[aeiou])(?!one\b|one-)", r"\1n ", text)


def conversation(record: dict) -> list:
    """One question about the plan and its caption."""
    return [{"from": "human", "value": prompt(record["seed"])}, {"from": "gpt", "value": caption(record)}]


def main() -> None:
    write_split(parse_args("The LLaVA image captioning set of a split.", "captioning"), SCHEMA,
                conversation_only(conversation))


if __name__ == "__main__":
    main()
