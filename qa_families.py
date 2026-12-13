"""The question families of the QA set: each a kind of question, what it can be asked about in a plan, how
its answer is worked out from the plan's facts (`plan_facts.py`), and how question and answer are put in
words (`captioning_config/qa_vocabulary.json`, a section per family).

A question's target is what it is about, the values filling the gaps of its kind, such as
{'class': 'window'} for 'How many windows …?'. Its answer is a value first, a number, a yes or no, a side,
and only then a sentence, so that the value can be kept beside the conversation and an answer checked
against it.

    for target in family.find_targets(facts):
        value = family.compute_answer(facts, target)
        question, answer = family.phrase(rng, target, value)
"""

import json
import random
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from itertools import combinations
from typing import Any

from captioning_utils import config
from plan_facts import ENTRANCE, ROOM_CLEAR, Entity, Facts

#: The groups of classes asked about; per family, or per wording several families share, its questions and
#: the sentences of its answers; and what the plan is called.
VOCABULARY = config("qa_vocabulary.json")

#: What each kind is called, under its name in `Facts.counts`: a class, a room among them, by the names
#: every set shares, a wall as the drawing shows it, and a wall segment as the entity captioning sets call
#: the record's pieces. Its singular and plural names are in the same
#: order, so that a name can be taken in both.
CLASSES = {**config("shared_vocabulary.json")["classes"],
           **{f"{kind} segment": names for kind, names in config("entity_vocabulary.json")["classes"].items()}}

#: The groups of classes the families ask about, each listed once in the vocabulary's `classes`: the walls,
#: outside and inside, as the drawing shows them and as segments; the openings, doors and windows; the
#: structures, walls and openings together; the rooms, every kind, balconies among them; and the furniture.
#: The entrance, the plan's one outside door, is in no group: a family asking about it names `ENTRANCE`
#: itself. A family asking about fewer of a group leaves some out with `without`.
WALLS = tuple(VOCABULARY["classes"]["walls"])
OPENINGS = tuple(VOCABULARY["classes"]["openings"])
STRUCTURES = WALLS + OPENINGS
ROOMS = tuple(VOCABULARY["classes"]["rooms"])
FURNITURE = tuple(VOCABULARY["classes"]["furniture"])


def without(group: tuple, *kinds: str) -> tuple:
    """A group of classes less some of them, in its order."""
    return tuple(kind for kind in group if kind not in kinds)


@dataclass(frozen=True)
class Family:
    """A kind of question: what answering it takes, and three functions.

    `operations` are what the answer computes, in the order it computes them, taken from: `exist`, `count`,
    `shape` (measuring the plan or a room: its area, or its height against its width), `locate`,
    `compare`, `extreme` and `list`.
    `frame` is where the question looks, the places it names and keeps to: `plan` for the whole plan,
    `region` where something lies, `facade` where it faces, `direction` which way it runs. `locate` is the
    other way round: the answer says where something the question names lies, a region, a facade or a side
    of another room; a question going through places it names, counting in each and picking one, frames
    them and compares or takes the extreme instead. `relations` is how many relationships of the record the answer follows, `in`, `joined` or
    `borders`, counted as the record's tokens link its nodes, not as a person reads the drawing: what a
    node's class or points tell follows none, such as its count, its direction, where it lies or the facade
    it faces. A whole wall is one relationship: the record holds a wall as segments, linked by `joined`
    where one carries on from another, so asking about walls as the drawing shows them follows `joined`
    once, and about their segments does not. A family whose targets follow different numbers, such as
    walls and segments, gives `relations` as a function of the target; `relations_of` reads either.

    `find_targets` lists every target a plan can be asked about, `compute_answer` works out the answer for
    one as a value, and `phrase` puts question and answer in words, the answer as a whole sentence; where
    the question turns its target round, `phrase` gives back third the value as the question asks it. The
    value's type is the family's own, a number for one that counts, so that its two other functions agree
    on it between themselves.

    `answer_type` is how the answer is stored beside the conversation, as JSON (`answer`), one of
    `ANSWER_TYPES`; `options`, for a `choice`, lists what the question offers.

    A sampler picks one of a family's targets at random, every target alike, unless the family balances its
    answers. Then `balance` names the fields of a target picked alike, such as its class, and the rest, such
    as its facade, are picked by answer: the answers the plan gives are grouped by `bucket`, by their value
    unless the family groups them otherwise, and every group is as likely as any other. Only a family whose
    answers lean one way within a plan balances them, such as whether a facade has a window."""
    name: str
    operations: tuple
    frame: tuple
    relations: int | Callable[[dict], int]
    find_targets: Callable[[Facts], list]
    compute_answer: Callable[[Facts, dict], Any]
    phrase: Callable[[random.Random, dict, Any], tuple]
    answer_type: str
    options: Callable[[dict], list] | None = None
    balance: tuple | None = None
    bucket: Callable[[Any], str] = str

    def __post_init__(self):
        if self.answer_type not in ANSWER_TYPES:
            raise ValueError(f"{self.name} has answer type {self.answer_type!r}, not one of {ANSWER_TYPES}")
        if (self.answer_type == "choice") != (self.options is not None):
            raise ValueError(f"{self.name}: a choice, and only a choice, has options")

    def relations_of(self, target: dict) -> int:
        """How many relationships a question of this family about a target follows."""
        return self.relations(target) if callable(self.relations) else self.relations

    def answer(self, target: dict, value) -> str:
        """The answer to a target as stored, JSON of the form its `answer_type` says: `bool` true or false;
        `number` an integer, negative for a difference that is; `choice` the answer as `correct` among
        the `options` the question offers, 'same' among them where the two can tie; `list` the items,
        repeated as often as there are, in no order that matters, empty for none; `location` the `facade`
        and the `region` the question asks for, of those it frames. Every word is a value's own, a class
        or a side as the record names it, never one of the sentence's."""
        if self.answer_type == "bool":
            stored = bool(value)
        elif self.answer_type == "number":
            stored = int(value)
        elif self.answer_type == "choice":
            stored = {"correct": value, "options": self.options(target)}
        elif self.answer_type == "list":
            stored = value.split(", ") if value not in ("", "none") else []
        else:
            stored = dict(zip([part for part in ("facade", "region") if part in self.frame], value.split(", ")))
        return json.dumps(stored)


#: The forms an answer is stored in, as `Family.answer` writes them.
ANSWER_TYPES = ("bool", "number", "choice", "list", "location")


#: The classes of walls as the drawing shows them, each a chain of the record's segments.
WHOLE_WALLS = ("outside wall", "inside wall")


def wall_hop(kind: str) -> int:
    """The relationship asking about a class takes before anything else: one `joined` for a whole wall,
    none for a wall segment or anything else."""
    return int(kind in WHOLE_WALLS)


def count_bucket(count: int) -> str:
    """A count's group: '0' to '4', then '5+', so that large counts do not each make a group of their own."""
    return str(count) if count < 5 else "5+"


def class_name(rng: random.Random, kind: str) -> tuple:
    """One of a class's names, singular and plural, so that a question and its answer call it the same."""
    names = CLASSES[kind]
    at = rng.randrange(len(names["singular"]))
    return names["singular"][at], names["plural"][at]


def with_article(noun: str) -> str:
    """'a window', 'an entrance'."""
    return f"{'an' if noun[0] in 'aeiou' else 'a'} {noun}"


#: The parts of a plan a question can ask about, each a row and a column as `plan_facts.py` numbers them,
#: 0 for either: the four halves, then the four quarters.
REGIONS = [(1, 0), (2, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 1), (2, 2)]


def in_region(entity: Entity, row: int, column: int) -> bool:
    """Whether a node lies clearly in a part of the plan: in its row and its column, where either is asked."""
    return (not row or entity.row == row) and (not column or entity.column == column)


def near_region(entity: Entity, row: int, column: int) -> bool:
    """Whether a node lies in a part of the plan or in the central band beside it, where the drawing may
    show it in that part though it is not clearly in it."""
    return (not row or entity.row in (row, 0)) and (not column or entity.column in (column, 0))


def told_apart(facts: Facts, kinds: tuple, places: list) -> bool:
    """Whether a question counting classes in parts of the plan has an answer the drawing shows: some of
    them lie clearly in one of the parts, or none lie near any. When all that lie near are in the central
    band, every part counts none of them though the drawing shows them there, so it is not asked."""
    found = [entity for entity in facts.entities if entity.kind in kinds]
    return (any(in_region(entity, *place) for entity in found for place in places)
            or not any(near_region(entity, *place) for entity in found for place in places))


def region_name(rng: random.Random, row: int, column: int, plan: str) -> str:
    """'the top half of the floor plan', 'the bottom left quarter of the layout' …"""
    rows, columns, regions = VOCABULARY["rows"], VOCABULARY["columns"], VOCABULARY["regions"]
    if row and column:
        return rng.choice(regions["quarters"]).format(row=rows[row], column=columns[column], plan=plan)
    return rng.choice(regions["halves"]).format(side=rows[row] or columns[column], plan=plan)


def facade_name(rng: random.Random, facade: int, plan: str) -> str:
    """'the left facade of the plan', 'the facade of the layout facing the top' …"""
    words = VOCABULARY["facades"]
    return rng.choice(words["names"]).format(side=words["sides"][facade], plan=plan)


#: The four quarters of the plan, and its four facades.
QUARTERS = [(1, 1), (1, 2), (2, 1), (2, 2)]
FACADES = list(range(len(VOCABULARY["facades"]["sides"])))

#: The pairs of parts a comparison can ask about: the opposite halves, and any two quarters; and any two facades.
REGION_PAIRS = [((1, 0), (2, 0)), ((0, 1), (0, 2))] + list(combinations(QUARTERS, 2))
FACADE_PAIRS = list(combinations(FACADES, 2))


def region_label(row: int, column: int) -> str:
    """A part of the plan as an answer's value: 'top', 'bottom left' …"""
    return " ".join(word for word in (VOCABULARY["rows"][row], VOCABULARY["columns"][column]) if word)


def short_region_names(rng: random.Random, regions: list) -> list:
    """Parts of the plan, all halves or all quarters, named alike: 'the top half', 'the bottom half' …"""
    rows, columns, words = VOCABULARY["rows"], VOCABULARY["columns"], VOCABULARY["regions"]
    quarters = all(row and column for row, column in regions)
    template = rng.choice(words["short_quarters"] if quarters else words["short_halves"])
    return [template.format(row=rows[row], column=columns[column], side=rows[row] or columns[column])
            for row, column in regions]


def short_facade_names(rng: random.Random, facades: list) -> list:
    """Facades named alike: 'the left facade', 'the facade facing the top' …"""
    words = VOCABULARY["facades"]
    template = rng.choice(words["short_names"])
    return [template.format(side=words["sides"][facade]) for facade in facades]


def placement(facts: Facts, at: int, row: int, column: int) -> str:
    """Where a node lies against a part of the plan: 'in' it clearly, 'out' of it clearly, or 'partly' there,
    as the drawing shows it there in part. A room by the share of its area there (`ROOM_CLEAR`), partly
    there when its walls close no area; any other node by its points, partly there when it is not clearly
    in but some of it lies in the part or in the central band beside it."""
    if facts.record["nodes"][at]["class"] in ROOMS:
        shares = facts.room_shares.get(at)
        if shares is None:
            return "partly"
        share = shares[row, column]
        return "in" if share >= ROOM_CLEAR else "out" if share <= 1 - ROOM_CLEAR else "partly"
    entity = facts.entities[at]
    return "in" if in_region(entity, row, column) else "partly" if near_region(entity, row, column) else "out"


def placements(facts: Facts, kind: str, row: int, column: int) -> Counter:
    """How many nodes of a class lie in a part of the plan, out of it and partly there, as `placement` says."""
    return Counter(placement(facts, at, row, column)
                   for at, node in enumerate(facts.record["nodes"]) if node["class"] == kind)


def count_in_region(facts: Facts, kind: str, row: int, column: int) -> int:
    """How many nodes of a class lie clearly in a part of the plan."""
    return placements(facts, kind, row, column)["in"]


def clear_count(facts: Facts, kind: str, row: int, column: int) -> bool:
    """Whether how many of a class lie in a part of the plan is clear from the drawing: none of them lie
    partly there."""
    return not placements(facts, kind, row, column)["partly"]


def clear_exists(facts: Facts, kind: str, row: int, column: int) -> bool:
    """Whether there being one of a class in a part of the plan is clear from the drawing: one lies clearly
    in it, or none lie partly there."""
    found = placements(facts, kind, row, column)
    return found["in"] > 0 or not found["partly"]


def count_on_facade(facts: Facts, kind: str, facade: int) -> int:
    """How many nodes of a class are on a facade, by where they face."""
    return sum(node["class"] == kind and on == facade for node, on in zip(facts.record["nodes"], facts.facades))


def more_in(counts: list, labels: list) -> str:
    """The label of the place with more of two counts; 'same' when as many."""
    if counts[0] == counts[1]:
        return "same"
    return labels[0] if counts[0] > counts[1] else labels[1]


def extreme_in(counts: list, labels: list) -> str:
    """The labels of the places with the most of a count, joined by ', ' when several share it: 'left',
    'top, left'; 'none' when every place has none."""
    if max(counts) == 0:
        return "none"
    return ", ".join(label for count, label in zip(counts, labels) if count == max(counts))


def listed(names: list) -> str:
    """'the left facade', 'the left facade and the top facade', 'a, b and c'."""
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def phrase_extreme(rng: random.Random, family: str, kind: str, labels: list, names: list, extreme: str) -> tuple:
    """'Which facade of the plan has the most windows?' 'The left facade of the plan has the most windows.'
    `labels` and
    `names` are every place the question is about, in the same order; several places sharing the most are
    all named, and all of them are said to have as many."""
    words = VOCABULARY[family]
    plural = class_name(rng, kind)[1]
    plan = plan_name(rng)
    question = rng.choice(words["questions"]).format(plural=plural, plan=plan)
    if extreme == "none":
        return question, words["answers"]["none"].format(plural=plural, plan=plan)
    winners = [names[labels.index(label)] for label in extreme.split(", ")]
    form = "one" if len(winners) == 1 else "all" if len(winners) == len(labels) else "shared"
    answer = words["answers"][form].format(places=listed(winners), plural=plural, plan=plan)
    return question, answer[0].upper() + answer[1:]


def phrase_exists(rng: random.Random, family: str, kind: str, where: dict, exists: bool) -> tuple:
    """A yes or no question of whether there is one of a class somewhere, and its answer, both naming the
    class and the place the same; `where` fills the place in the family's sentences."""
    words = VOCABULARY[family]
    singular, plural = class_name(rng, kind)
    names = {"singular": singular, "plural": plural, "a_singular": with_article(singular), **where}
    question = rng.choice(words["questions"]).format(**names)
    return question, words["answers"]["yes" if exists else "no"].format(**names)


def plan_name(rng: random.Random) -> str:
    """What a question calls the plan: 'floor plan', 'layout' …"""
    return rng.choice(VOCABULARY["plans"])


def phrase_count(rng: random.Random, family: str, kind: str, where: dict, count: int) -> tuple:
    """A question of how many of a class there are somewhere, and its answer, by whether there are none,
    one or more: 'How many windows does the layout have?' 'There are 6 windows in the layout.' `where`
    fills the place in the family's sentences."""
    words = VOCABULARY[family]
    singular, plural = class_name(rng, kind)
    names = {"singular": singular, "plural": plural, "count": count, **where}
    question = rng.choice(words["questions"]).format(**names)
    form = "none" if count == 0 else "one" if count == 1 else "many"
    return question, words["answers"][form].format(**names)


def more_of(facts: Facts, first: str, second: str) -> str:
    """Which of two kinds the plan has more of, by their names in `Facts.counts`; 'same' when as many."""
    if facts.counts[first] == facts.counts[second]:
        return "same"
    return first if facts.counts[first] > facts.counts[second] else second


def phrase_compare(rng: random.Random, target: dict, more: str, family: str = "compare_openings_in_plan",
                   place: Callable[[], dict] | None = None) -> tuple:
    """'Are there more windows or doors in the plan?' 'There are more windows than doors in the plan.' The
    two kinds are asked about in either order. `place` names where they are compared, drawn after the
    kinds' names: the plan, unless a family names a part of it."""
    words = VOCABULARY[family]
    kinds = [target["first"], target["second"]]
    rng.shuffle(kinds)
    plurals = {kind: class_name(rng, kind)[1] for kind in kinds}
    where = place() if place else {"plan": plan_name(rng)}
    names = {"first": plurals[kinds[0]], "second": plurals[kinds[1]], **where}
    question = rng.choice(words["questions"]).format(**names)
    if more == "same":
        return question, words["answers"]["same"].format(**names)
    fewer = kinds[1] if more == kinds[0] else kinds[0]
    return question, words["answers"]["more"].format(more=plurals[more], fewer=plurals[fewer], **where)


def phrase_compare_places(rng: random.Random, family: str, kind: str, labels: list, names: list, more: str) -> tuple:
    """'Are there more windows on the left facade or on the right facade of the plan?' 'There are more
    windows on the left facade than on the right facade of the plan.' The two places, by their labels and
    their names, are asked about in either order."""
    words = VOCABULARY[family]
    order = [0, 1]
    rng.shuffle(order)
    plural = class_name(rng, kind)[1]
    plan = plan_name(rng)
    asked = {"plural": plural, "first": names[order[0]], "second": names[order[1]], "plan": plan}
    question = rng.choice(words["questions"]).format(**asked)
    if more == "same":
        return question, words["answers"]["same"].format(**asked)
    at = labels.index(more)
    return question, words["answers"]["more"].format(plural=plural, more=names[at], fewer=names[1 - at], plan=plan)


def phrase_difference(rng: random.Random, target: dict, difference: int) -> tuple:
    """'How many more windows than doors does the plan have?' 'The plan has 2 more windows than doors.', or
    fewer, or as many. The difference is the first kind's count less the second's, so its sign says which."""
    words = VOCABULARY["difference_openings_in_plan"]
    first_singular, first = class_name(rng, target["first"])
    second = class_name(rng, target["second"])[1]
    plan = plan_name(rng)
    question = rng.choice(words["questions"]).format(first=first, second=second, plan=plan)
    form = "same" if difference == 0 else "more" if difference > 0 else "fewer"
    # '1 more window than doors', '2 more windows than doors'.
    named = first_singular if abs(difference) == 1 else first
    return question, words["answers"][form].format(count=abs(difference), first=named, second=second, plan=plan)


def locate_entrance(facts: Facts) -> str:
    """Where the entrance is, both ways: the facade it faces, then the part of the plan it lies in, as
    'bottom, top left'; a part of 'middle' when it lies clearly in neither half on either axis."""
    entity = next(entity for entity in facts.entities if entity.kind == ENTRANCE)
    side = VOCABULARY["facades"]["sides"][facts.entrance]
    return f"{side}, {region_label(entity.row, entity.column) or 'middle'}"


def phrase_locate_entrance(rng: random.Random, target: dict, location: str) -> tuple:
    """'Where is the front door of the layout?' 'The front door is on the bottom facade and lies in the top
    left quarter of the layout.' The facade and the region are read back from the answer's value, before
    and after its comma."""
    words = VOCABULARY["locate_entrance"]
    side, region = location.split(", ", 1)
    singular = class_name(rng, ENTRANCE)[0]
    plan = plan_name(rng)
    facade = short_facade_names(rng, [VOCABULARY["facades"]["sides"].index(side)])[0]
    question = rng.choice(words["questions"]).format(singular=singular, plan=plan)
    if region == "middle":
        return question, words["answers"]["middle"].format(singular=singular, facade=facade, plan=plan)
    row, column = next((row, column) for row, column in REGIONS if region_label(row, column) == region)
    return question, words["answers"]["region"].format(singular=singular, facade=facade, plan=plan,
                                                       region=region_name(rng, row, column, plan))


def entrance_wall_has(facts: Facts, kind: str) -> bool:
    """Whether the wall the entrance stands in, the whole wall as the drawing shows it, has an opening of a
    class too."""
    entrance = next(at for at, node in enumerate(facts.record["nodes"]) if node["class"] == ENTRANCE)
    wall = facts.segment_walls[facts.holders[entrance]]
    return facts.openings_by_wall.get(wall, {}).get(kind, 0) > 0


def phrase_entrance_wall_has(rng: random.Random, target: dict, has: bool) -> tuple:
    """'Is there a window in the same wall as the front door?' 'Yes, the wall with the front door has a
    window too.'"""
    words = VOCABULARY["exists_window_in_entrance_wall"]
    singular, plural = class_name(rng, target["class"])
    names = {"singular": singular, "plural": plural, "a_singular": with_article(singular),
             "entrance": class_name(rng, ENTRANCE)[0], "plan": plan_name(rng)}
    question = rng.choice(words["questions"]).format(**names)
    return question, words["answers"]["yes" if has else "no"].format(**names)


def openings_of(facts: Facts, holder: str) -> list:
    """The openings of every holder of a kind, by its name in `Facts.counts`, each as a count per class:
    the walls as the drawing shows them, the wall segments as the record holds them, or the rooms,
    balconies left out."""
    if holder == "room":
        return [facts.room_openings[room] for room in facts.rooms]
    if holder.endswith(" segment"):
        wall = holder.removesuffix(" segment")
        return [facts.openings_by_segment.get(at, {}) for at, node in enumerate(facts.record["nodes"])
                if node["class"] == wall]
    return [facts.openings_by_wall.get(at, {}) for at, entity in enumerate(facts.walls) if entity.kind == holder]


def count_holders_with(facts: Facts, holder: str, kind: str, has: bool) -> int:
    """How many walls, wall segments or rooms have an opening of a class, or have none."""
    return sum((openings.get(kind, 0) > 0) == has for openings in openings_of(facts, holder))


def phrase_count_holders_with(rng: random.Random, holder: str, target: dict, count: int) -> tuple:
    """'How many rooms have at least one window?' '3 rooms of the plan have at least one window.', or those
    without. Whether they have one is said one of several ways, the same in question and answer, in its
    plural form or, for a single one, its singular."""
    words = VOCABULARY["count_holders_with_class"]
    which = "with" if target["has"] else "without"
    holder_singular, holder_plural = class_name(rng, holder)
    singular, plural = class_name(rng, target["class"])
    having_plural, having_singular = rng.choice(words["having"][which])
    names = {"singular": singular, "plural": plural}
    names |= {"holder": holder_singular, "holders": holder_plural, "count": count, "plan": plan_name(rng),
              "having": having_plural.format(**names), "has": having_singular.format(**names)}
    question = rng.choice(words["questions"]).format(**names)
    form = "none" if count == 0 else "one" if count == 1 else "many"
    return question, words["answers"][which][form].format(**names)


def count_windows_in_room(facts: Facts, kind: str) -> int:
    """How many windows the rooms of a kind have together, by the windows each borders; a balcony, asked
    about by name, has none."""
    return sum(facts.room_openings[room]["window"] for room in facts.room_nodes
               if facts.record["nodes"][room]["class"] == kind)


def phrase_windows_in_room(rng: random.Random, target: dict, count: int) -> tuple:
    """'How many windows does the kitchen have?' 'The kitchen has 2 windows.' Of a kind the plan has
    several of, the rooms are asked about together: 'How many windows do the bedrooms have in total?'
    'The bedrooms have 4 windows in total.'"""
    words = VOCABULARY["count_windows_in_room"]
    singular, plural = class_name(rng, target["class"])
    room, rooms = class_name(rng, target["room"])
    number = "several" if target["rooms"] > 1 else "one"
    names = {"singular": singular, "plural": plural, "room": room, "rooms": rooms, "count": count}
    question = rng.choice(words["questions"][number]).format(**names)
    form = "none" if count == 0 else "one" if count == 1 else "many"
    return question, words["answers"][number][form].format(**names)


#: The furniture a room of each kind may have or not, as `furnish.py` places it: what every room of the kind
#: has, such as a bedroom's bed, and what none has, such as a bedroom's toilet, would answer the same in
#: every plan. A living room's kitchenette is asked about by its sink and fridge only, as its counter and
#: hob come with the sink. A storage room has nothing but shelves.
OPTIONAL_FURNITURE = {
    "living": ("armchair", "coffee table", "tv", "dining", "shelves", "plant", "sink", "fridge"),
    "kitchen": ("dining", "fridge"),
    "bedroom": ("nightstand", "wardrobe", "desk"),
    "bathroom": ("bathtub", "shower", "washer"),
    "storage": (),
    "balcony": ("bistro", "plant"),
}


def every_room_has(facts: Facts, kind: str, item: str) -> bool:
    """Whether every room of a kind, balconies among them, has a window or a piece of furniture of a
    class: a window it borders, furniture whose box has its middle in it."""
    return all(facts.room_openings[room][item] + facts.room_furniture[room][item] > 0
               for room in facts.room_nodes if facts.record["nodes"][room]["class"] == kind)


def phrase_every_room_has(rng: random.Random, target: dict, has: bool) -> tuple:
    """'Does the kitchen have a window?' 'Yes, the kitchen has a window.' Of a kind the plan has several of,
    every room is asked about: 'Do both bedrooms have a desk?', 'Does every bedroom have a window?' 'No, at
    least one of the bedrooms has no windows.'"""
    words = VOCABULARY["exists_in_room"]
    singular, plural = class_name(rng, target["class"])
    room, rooms = class_name(rng, target["room"])
    number = "one" if target["rooms"] == 1 else "both" if target["rooms"] == 2 else "all"
    names = {"singular": singular, "plural": plural, "a_singular": with_article(singular), "room": room,
             "rooms": rooms}
    question = rng.choice(words["questions"][number]).format(**names)
    return question, words["answers"][number]["yes" if has else "no"].format(**names)


def furniture_room(facts: Facts, item: str) -> int | None:
    """The position in the record of the room the plan's only item of a furniture class stands in, as
    `Facts.room_furniture` places it; None unless the plan has exactly one, standing in a room, balconies
    left out."""
    holders = [room for room, found in facts.room_furniture.items() if found[item]]
    if facts.counts[item] != 1 or len(holders) != 1 or holders[0] not in facts.rooms:
        return None
    return holders[0]


def rooms_with_item(facts: Facts, kind: str, item: str) -> list:
    """The positions in the record of the rooms of a kind with a piece of furniture of a class."""
    return [room for room in facts.room_nodes
            if facts.record["nodes"][room]["class"] == kind and facts.room_furniture[room][item]]


#: What a question about one of several rooms of a kind asks of it, by the class it asks about: whether it
#: has a window it `borders`, a door onto a balcony or a door into a bathroom of its own.
ROOM_HAS = {
    "window": lambda facts, room: facts.room_openings[room]["window"] > 0,
    "balcony": lambda facts, room: bool(facts.room_balconies.get(room)),
    "bathroom": lambda facts, room: bool(facts.room_ensuites.get(room)),
}


def told_apart_by_item(facts: Facts, kind: str, item: str, asked: str) -> bool:
    """Whether a piece of furniture tells one of the plan's several rooms of a kind apart for a question about
    it: exactly one of them has the item, and they differ on what the question asks (`ROOM_HAS`), so that
    the answer hangs on finding the right one."""
    rooms = [room for room in facts.room_nodes if facts.record["nodes"][room]["class"] == kind]
    return (len(rooms) > 1 and len(rooms_with_item(facts, kind, item)) == 1
            and len({ROOM_HAS[asked](facts, room) for room in rooms}) > 1)


def phrase_in_room_with(rng: random.Random, target: dict, has: bool, section: str = "exists_in_room_with") -> tuple:
    """'Is there a window in the room with the bathtub?' 'Yes, the room with the bathtub has a window.' The
    room is called by its kind where the target names one: 'the bedroom with the desk'. `section` is the
    vocabulary's wording, as a balcony is opened onto and a bathroom one's own."""
    words = VOCABULARY[section]
    singular = class_name(rng, target["class"])[0]
    names = {"singular": singular, "a_singular": with_article(singular),
             "room": class_name(rng, target.get("room", "room"))[0], "item": class_name(rng, target["item"])[0]}
    question = rng.choice(words["questions"]).format(**names)
    return question, words["answers"]["yes" if has else "no"].format(**names)


def phrase_outline_corners(rng: random.Random, target: dict, count: int) -> tuple:
    """'How many corners does the outline of the plan have?' 'The outline of the plan has 8 corners.'"""
    words = VOCABULARY["count_outline_corners"]
    plan = plan_name(rng)
    return rng.choice(words["questions"]).format(plan=plan), words["answer"].format(count=count, plan=plan)


def phrase_walls_meeting_facade(rng: random.Random, target: dict, count: int) -> tuple:
    """'How many interior walls meet the left facade of the plan?' '3 interior walls meet the left facade
    of the plan.'"""
    words = VOCABULARY["count_inside_walls_meeting_facade"]
    wall, walls = class_name(rng, "inside wall")
    names = {"wall": wall, "walls": walls, "count": count,
             "facade": facade_name(rng, target["facade"], plan_name(rng))}
    question = rng.choice(words["questions"]).format(**names)
    form = "none" if count == 0 else "one" if count == 1 else "many"
    return question, words["answers"][form].format(**names)


#: How many times the smaller of two sizes the larger must be for a question comparing them, as sizes
#: nearly the same look alike in the drawing: two rooms' areas, and a plan's or a room's height and width.
AREA_MARGIN = 1.1
ASPECT_MARGIN = 1.2


def clearly_apart(first: float, second: float, margin: float) -> bool:
    """Whether two sizes differ clearly enough to ask which is larger: neither is 0, and the larger is at
    least `margin` times the smaller."""
    smaller, larger = sorted((first, second))
    return smaller > 0 and larger >= margin * smaller


def only_room(facts: Facts, kind: str) -> int:
    """The position in the record of the plan's only room of a kind."""
    return next(room for room in facts.room_nodes if facts.record["nodes"][room]["class"] == kind)


def only_room_area(facts: Facts, kind: str) -> float:
    """The area of the plan's only room of a kind: that of the polygon the walls it `borders` close
    (`Facts.room_shapes`), 0 when they close none."""
    return facts.room_shapes[only_room(facts, kind)].area


def areas_told_apart(facts: Facts, first: str, second: str) -> bool:
    """Whether the plan's only rooms of two kinds differ in area clearly enough to ask which is larger."""
    return clearly_apart(only_room_area(facts, first), only_room_area(facts, second), AREA_MARGIN)


def plan_extent(facts: Facts) -> tuple[float, float]:
    """How wide and how tall the plan is: across and up and down its outside walls."""
    (x0, y0), (x1, y1) = facts.bounds
    return x1 - x0, y1 - y0


def room_extent(facts: Facts, kind: str) -> tuple[float, float]:
    """How wide and how tall the plan's only room of a kind is: the box around the polygon the walls it
    `borders` close, so that an L-shaped room is as wide and tall as its arms reach; 0 and 0 when they
    close none."""
    shape = facts.room_shapes[only_room(facts, kind)]
    if shape.is_empty:
        return 0, 0
    x0, y0, x1, y1 = shape.bounds
    return x1 - x0, y1 - y0


def phrase_taller_than_wide(rng: random.Random, family: str, room: str | None, taller: bool) -> tuple:
    """'Is the layout taller than it is wide?' 'No, the layout is wider than it is tall.' Of a room, `room`
    names its kind: 'Is the kitchen taller than it is wide?'. As a near square is not asked about, a plan
    or room not taller is wider."""
    words = VOCABULARY[family]
    names = {"plan": plan_name(rng)}
    if room:
        names["room"] = class_name(rng, room)[0]
    question = rng.choice(words["questions"]).format(**names)
    return question, words["answers"]["yes" if taller else "no"].format(**names)


def larger_room(facts: Facts, first: str, second: str) -> str:
    """Which of the plan's only rooms of two kinds is larger, by its kind."""
    return first if only_room_area(facts, first) > only_room_area(facts, second) else second


def phrase_compare_room_areas(rng: random.Random, target: dict, larger: str) -> tuple:
    """'Which is larger, the kitchen or the bathroom?' 'The kitchen is larger than the bathroom.' The two
    rooms are asked about in either order."""
    words = VOCABULARY["compare_unique_room_areas"]
    kinds = [target["first"], target["second"]]
    rng.shuffle(kinds)
    rooms = {kind: class_name(rng, kind)[0] for kind in kinds}
    smaller = kinds[0] if larger == kinds[1] else kinds[1]
    names = {"first": rooms[kinds[0]], "second": rooms[kinds[1]], "plan": plan_name(rng)}
    question = rng.choice(words["questions"]).format(**names)
    return question, words["answer"].format(larger=rooms[larger], smaller=rooms[smaller])


def living_room(facts: Facts) -> int | None:
    """The position in the record of the plan's living room; None for a plan without one."""
    return next((room for room in facts.room_nodes if facts.record["nodes"][room]["class"] == "living"), None)


def count_rooms_off(facts: Facts, room: int) -> int:
    """How many rooms have a door into a room, balconies left out: the rooms the doors it `borders` lead to."""
    return sum(other in facts.rooms for other in facts.room_doors.get(room, []))


def phrase_rooms_off_living_room(rng: random.Random, target: dict, count: int) -> tuple:
    """'How many rooms open off the living room?' '4 rooms open off the living room.'"""
    words = VOCABULARY["count_total_rooms_from_living_room"]
    room, rooms = class_name(rng, "room")
    names = {"room": room, "rooms": rooms, "living": class_name(rng, "living")[0], "count": count}
    question = rng.choice(words["questions"]).format(**names)
    form = "none" if count == 0 else "one" if count == 1 else "many"
    return question, words["answers"][form].format(**names)


def phrase_bedroom_with_bathroom(rng: random.Random, target: dict, has: bool) -> tuple:
    """'Does any bedroom have its own bathroom?' 'Yes, a bedroom has its own bathroom.'"""
    words = VOCABULARY["exists_bedroom_with_bathroom"]
    bedroom, bedrooms = class_name(rng, "bedroom")
    names = {"bedroom": bedroom, "bedrooms": bedrooms, "bathroom": class_name(rng, "bathroom")[0]}
    question = rng.choice(words["questions"]).format(**names)
    return question, words["answers"]["yes" if has else "no"].format(**names)


def room_kinds(facts: Facts, rooms) -> str:
    """The kinds of some rooms, by their positions in the record, one for each room, in the order of
    `ROOMS`: 'living, bedroom, bedroom'; 'none' when there are none."""
    kinds = [facts.record["nodes"][room]["class"] for room in rooms]
    return ", ".join(sorted(kinds, key=ROOMS.index)) or "none"


def room_counts(facts: Facts) -> dict:
    """How many rooms of every kind the plan has, for a sentence naming rooms by kind."""
    return {kind: facts.counts[kind] for kind in ROOMS}


def named_room_kinds(rng: random.Random, listed_kinds: str, counts: dict) -> tuple:
    """Rooms listed by kind, as `room_kinds` gives them, in words, and whether they are one room or many:
    'the living room and one of the bedrooms', 'many'. A kind is named by how many of the plan's rooms of
    it, `counts`, are listed: 'the kitchen' when it is its only one, 'one of the bedrooms', '2 of the
    bedrooms', 'both bedrooms' or 'all the bedrooms', so that rooms of a kind never need telling apart."""
    kinds = listed_kinds.split(", ")
    named = []
    for kind in dict.fromkeys(kinds):
        listed_count, plan_count = kinds.count(kind), counts[kind]
        singular, plural = class_name(rng, kind)
        form = ("the_only" if plan_count == 1 else "one_of" if listed_count == 1 else
                "both" if plan_count == 2 == listed_count else "all" if listed_count == plan_count else "some_of")
        named.append(VOCABULARY["room_kinds"][form].format(singular=singular, plural=plural, count=listed_count))
    return listed(named), "one" if len(kinds) == 1 else "many"


def capitalized(sentence: str) -> str:
    """A sentence with its first letter upper case, for one starting with a name: 'The living room …'."""
    return sentence[0].upper() + sentence[1:]


def rooms_with_balcony(facts: Facts) -> str:
    """The kinds of the rooms that open onto a balcony, as `room_kinds` lists them."""
    return room_kinds(facts, [room for room, balconies in facts.room_balconies.items()
                              if balconies and room in facts.rooms])


def phrase_rooms_with_balcony(rng: random.Random, target: dict, listed_kinds: str) -> tuple:
    """'Which rooms have a balcony?' 'The living room and one of the bedrooms have a balcony.'"""
    words = VOCABULARY["list_rooms_with_balcony"]
    names = {"rooms": class_name(rng, "room")[1], "balcony": class_name(rng, "balcony")[0], "plan": plan_name(rng)}
    question = rng.choice(words["questions"]).format(**names)
    if listed_kinds == "none":
        return question, words["answers"]["none"].format(room=class_name(rng, "room")[0], **names)
    named, form = named_room_kinds(rng, listed_kinds, target["counts"])
    return question, capitalized(words["answers"][form].format(listed=named, **names))


def room_neighbours(facts: Facts, room: int) -> set:
    """The positions in the record of the rooms a room shares a wall with, balconies left out: the other
    room every inside wall segment it `borders` borders, each room once however many segments it shares."""
    nodes = facts.record["nodes"]
    return {other for piece, rooms in facts.rooms_of.items() if nodes[piece]["class"] == "inside wall" and room in rooms
            for other in rooms if other != room and other in facts.rooms}


def adjacent_rooms(facts: Facts, kind: str) -> str:
    """The rooms the plan's only room of a kind shares a wall with, as `room_kinds` lists them."""
    return room_kinds(facts, room_neighbours(facts, only_room(facts, kind)))


def unique_neighbours(facts: Facts) -> list:
    """The pairs of kinds the plan has a single room of each, balconies left out, whose rooms share a wall,
    in the order of `ROOMS`."""
    kinds = [kind for kind in without(ROOMS, "balcony") if facts.counts[kind] == 1]
    return [(first, second) for first, second in combinations(kinds, 2)
            if only_room(facts, second) in room_neighbours(facts, only_room(facts, first))]


def door_between(facts: Facts, first: str, second: str) -> bool:
    """Whether a door leads between the plan's only rooms of two kinds: one that `borders` both."""
    return only_room(facts, second) in facts.room_doors[only_room(facts, first)]


def phrase_door_between(rng: random.Random, target: dict, has: bool) -> tuple:
    """'Is there a door between the kitchen and the bathroom?' 'No, the kitchen and the bathroom share a
    wall but no door.' The two rooms are asked about in either order."""
    words = VOCABULARY["exists_door_between_unique_rooms"]
    kinds = [target["first"], target["second"]]
    rng.shuffle(kinds)
    door = class_name(rng, "door")[0]
    names = {"first": class_name(rng, kinds[0])[0], "second": class_name(rng, kinds[1])[0], "a_door": with_article(door),
             "door": door, "plan": plan_name(rng)}
    question = rng.choice(words["questions"]).format(**names)
    return question, words["answers"]["yes" if has else "no"].format(**names)


def phrase_adjacent_rooms(rng: random.Random, target: dict, listed_kinds: str) -> tuple:
    """'Which rooms does the kitchen share a wall with?' 'The kitchen shares a wall with the living room and
    both bedrooms.'"""
    words = VOCABULARY["list_adjacent_rooms"]
    names = {"room": class_name(rng, target["room"])[0], "rooms": class_name(rng, "room")[1], "plan": plan_name(rng)}
    question = rng.choice(words["questions"]).format(**names)
    if listed_kinds == "none":
        return question, words["answers"]["none"].format(**names)
    return question, words["answers"]["some"].format(listed=named_room_kinds(rng, listed_kinds, target["counts"])[0],
                                                     **names)


def rooms_on_facade(facts: Facts, facade: int) -> str:
    """The rooms that lie along a facade, balconies left out, as `room_kinds` lists them: those an outside
    wall segment facing that way `borders`."""
    nodes = facts.record["nodes"]
    found = {room for piece, rooms in facts.rooms_of.items()
             if nodes[piece]["class"] == "outside wall" and facts.facades[piece] == facade
             for room in rooms if room in facts.rooms}
    return room_kinds(facts, found)


def phrase_rooms_on_facade(rng: random.Random, target: dict, listed_kinds: str) -> tuple:
    """'Which rooms lie along the left facade of the plan?' 'The kitchen and both bedrooms lie along the left
    facade of the plan.'"""
    words = VOCABULARY["list_rooms_on_facade"]
    names = {"rooms": class_name(rng, "room")[1], "facade": facade_name(rng, target["facade"], plan_name(rng))}
    question = rng.choice(words["questions"]).format(**names)
    if listed_kinds == "none":
        return question, capitalized(words["answers"]["none"].format(room=class_name(rng, "room")[0], **names))
    named, form = named_room_kinds(rng, listed_kinds, target["counts"])
    return question, capitalized(words["answers"][form].format(listed=named, **names))


def phrase_room_location(rng: random.Random, family: str, target: dict, region: str) -> tuple:
    """'Where is the kitchen?' 'The kitchen is in the top left quarter of the layout.' Of a room told apart
    by a piece of furniture, the target names the item too: 'Where is the bedroom with the desk?'. The region
    is read back from the answer's value."""
    words = VOCABULARY[family]
    row, column = next(place for place in REGIONS if region_label(*place) == region)
    plan = plan_name(rng)
    names = {"room": class_name(rng, target["room"])[0], "plan": plan, "region": region_name(rng, row, column, plan)}
    if "item" in target:
        names["item"] = class_name(rng, target["item"])[0]
    return rng.choice(words["questions"]).format(**names), words["answer"].format(**names)


#: How one room lies against another, a word for each way, and its opposite, for the same two rooms asked
#: about the other way round.
POSITIONS = {"vertical": ("above", "below"), "horizontal": ("left", "right")}
OPPOSITE = {"above": "below", "below": "above", "left": "right", "right": "left"}


def room_position(facts: Facts, first: str, second: str, axis: str) -> str | None:
    """How the plan's only room of one kind lies against its only room of another on an axis: 'above' or
    'below' it, 'left' or 'right' of it, wholly so, by the boxes around the polygons the walls they
    `borders` close, as two rooms sharing a wall touch but do not overlap. None when they overlap on that
    axis, or either closes no area."""
    shapes = [facts.room_shapes[only_room(facts, kind)] for kind in (first, second)]
    if any(shape.is_empty for shape in shapes):
        return None
    (left_a, top_a, right_a, bottom_a), (left_b, top_b, right_b, bottom_b) = (shape.bounds for shape in shapes)
    before, after = POSITIONS[axis]
    if axis == "vertical":
        return before if bottom_a <= top_b else after if top_a >= bottom_b else None
    return before if right_a <= left_b else after if left_a >= right_b else None


def phrase_room_positions(rng: random.Random, target: dict, position: str) -> tuple:
    """'Is the kitchen above or below the bathroom?' 'The kitchen is above the bathroom.' The two rooms are
    asked about in either order, the position turned round with them, and given back as asked, the first
    room's against the second's."""
    words = VOCABULARY["compare_unique_room_positions"]
    kinds = [target["first"], target["second"]]
    if rng.random() < 0.5:
        kinds.reverse()
        position = OPPOSITE[position]
    names = {"first": class_name(rng, kinds[0])[0], "second": class_name(rng, kinds[1])[0], "plan": plan_name(rng)}
    question = rng.choice(words["questions"][target["axis"]]).format(**names)
    return question, words["answer"].format(position=words["positions"][position], **names), position


def room_facades(facts: Facts, kind: str) -> str:
    """The facades the plan's only room of a kind lies along, joined by ', ' in the order top, bottom, left,
    right: those of the outside wall segments it `borders`; '' when it borders none."""
    room = next(room for room in facts.room_nodes if facts.record["nodes"][room]["class"] == kind)
    facades = {facts.facades[piece] for piece, rooms in facts.rooms_of.items()
               if room in rooms and facts.record["nodes"][piece]["class"] == "outside wall"}
    return ", ".join(VOCABULARY["facades"]["sides"][facade] for facade in sorted(facades))


def phrase_room_facades(rng: random.Random, target: dict, sides: str) -> tuple:
    """'Which facades does the kitchen lie along?' 'The kitchen lies along the top facade and the left
    facade.'"""
    words = VOCABULARY["list_facades_for_unique_room"]
    room = class_name(rng, target["room"])[0]
    facades = [VOCABULARY["facades"]["sides"].index(side) for side in sides.split(", ")]
    names = {"room": room, "plan": plan_name(rng)}
    question = rng.choice(words["questions"]).format(**names)
    answer = words["answers"]["one" if len(facades) == 1 else "many"].format(
        facades=listed(short_facade_names(rng, facades)), **names)
    return question, answer[0].upper() + answer[1:]


def room_furniture_listed(facts: Facts, kind: str) -> str:
    """The furniture of the plan's only room of a kind, one class name for each item, in the order of
    `FURNITURE`: 'sofa, coffee table, plant, plant'; 'none' when it has none."""
    room = next(room for room in facts.room_nodes if facts.record["nodes"][room]["class"] == kind)
    found = facts.room_furniture[room]
    return ", ".join(item for item in FURNITURE for _ in range(found[item])) or "none"


def phrase_room_furniture(rng: random.Random, target: dict, items: str) -> tuple:
    """'What furniture is in the living room?' 'The living room has a sofa, a coffee table and 2 plants.'
    Each class is named once, with how many of it there are, read back from the answer's value."""
    words = VOCABULARY["list_furniture_in_unique_room"]
    names = {"room": class_name(rng, target["room"])[0], "plan": plan_name(rng)}
    question = rng.choice(words["questions"]).format(**names)
    if items == "none":
        return question, words["answers"]["none"].format(**names)
    counts = Counter(items.split(", "))
    named = []
    for item, count in counts.items():
        singular, plural = class_name(rng, item)
        named.append(words["items"]["one" if count == 1 else "many"].format(
            a_singular=with_article(singular), plural=plural, count=count))
    return question, words["answers"]["some"].format(listed=listed(named), **names)


def count_in_plan_family(name: str, kinds: tuple) -> Family:
    """How many of a class the whole plan has, for each of `kinds`: walls as the drawing shows them, or wall
    segments as the record holds them. Worded as `count_in_plan` in the vocabulary. A whole wall follows
    `joined` once, anything else nothing."""
    return Family(name=name, answer_type="number", operations=("count",), frame=("plan",), relations=lambda target: wall_hop(target["class"]),
                  find_targets=lambda facts: [{"class": kind} for kind in kinds],
                  compute_answer=lambda facts, target: facts.counts[target["class"]],
                  phrase=lambda rng, target, count: phrase_count(rng, "count_in_plan", target["class"],
                                                                 {"plan": plan_name(rng)}, count))


def count_in_region_family(name: str, kinds: tuple, relations: int = 0) -> Family:
    """How many of a class lie clearly in a half or a quarter of the plan, for each of `kinds`, as `placement`
    places them; not asked where any lies partly there, as the count would hang on where the drawing is
    cut. Only asked of classes the plan has, so that a count of none means they lie elsewhere and not that
    the plan has none, which `count_in_plan_family` asks. Worded as `count_in_region` in the vocabulary.
    `relations` is 1 for rooms, which have no points and lie where the walls they `borders` close their
    area."""
    return Family(name=name, answer_type="number", operations=("count",), frame=("region",), relations=relations,
                  balance=("class",), bucket=count_bucket,
                  find_targets=lambda facts: [{"class": kind, "row": row, "column": column}
                                              for kind in kinds if facts.counts[kind] for row, column in REGIONS
                                              if clear_count(facts, kind, row, column)],
                  compute_answer=lambda facts, target: count_in_region(facts, target["class"], target["row"],
                                                                       target["column"]),
                  phrase=lambda rng, target, count: phrase_count(
                      rng, "count_in_region", target["class"],
                      {"region": region_name(rng, target["row"], target["column"], plan_name(rng))}, count))


def exists_in_region_family(name: str, kinds: tuple, relations: int = 0) -> Family:
    """Whether there is one of a class in a half or a quarter of the plan, for each of `kinds`. Worded as
    `exists_in_region` in the vocabulary. Not asked where none lies clearly in it but one lies partly there,
    as the drawing would show it there while the answer says there is none. Only asked of classes the plan
    has, as `count_in_region_family`. `relations` as `count_in_region_family` has it."""
    return Family(name=name, answer_type="bool", operations=("exist",), frame=("region",), relations=relations,
                  balance=("class",),
                  find_targets=lambda facts: [{"class": kind, "row": row, "column": column}
                                              for kind in kinds if facts.counts[kind] for row, column in REGIONS
                                              if clear_exists(facts, kind, row, column)],
                  compute_answer=lambda facts, target: count_in_region(
                      facts, target["class"], target["row"], target["column"]) > 0,
                  phrase=lambda rng, target, exists: phrase_exists(
                      rng, "exists_in_region", target["class"],
                      {"region": region_name(rng, target["row"], target["column"], plan_name(rng))}, exists))


def repeated_room_family(name: str, asked: str, kinds: tuple, relations: int) -> Family:
    """Whether one of the plan's several rooms of a kind, for each of `kinds`, has what `ROOM_HAS` asks of
    `asked`, the room told apart by a piece of furniture only it has: 'Does the bedroom with the desk have
    its own bathroom?'. Asked only as `told_apart_by_item` allows, about the furniture a room of the kind
    may have or not. A window takes one relationship from the room, `borders`; a balcony or a bathroom
    two, `borders` to the door between them and to the other room; finding the room by the furniture one
    more. Worded as `exists_in_room_with` in the vocabulary for a window, as the family itself otherwise."""
    section = "exists_in_room_with" if asked == "window" else name
    return Family(name=name, answer_type="bool", operations=("exist",), frame=("plan",), relations=relations, balance=(),
                  find_targets=lambda facts: [{"class": asked, "room": kind, "item": item}
                                              for kind in kinds for item in OPTIONAL_FURNITURE[kind]
                                              if told_apart_by_item(facts, kind, item, asked)],
                  compute_answer=lambda facts, target: ROOM_HAS[asked](
                      facts, rooms_with_item(facts, target["room"], target["item"])[0]),
                  phrase=lambda rng, target, has: phrase_in_room_with(rng, target, has, section))


#: Every family, in no order that matters. Each asks about the classes of the groups above; where it asks
#: about fewer, its comment says which it leaves out and why. A family asking about a single class names
#: it outright.
FAMILIES = [
    # GEOMETRY
    # How many corners the plan's outline has, where outside walls meet at an angle, outwards or inwards.
    Family(name="count_outline_corners", answer_type="number", operations=("count",), frame=("plan",), relations=1,
           find_targets=lambda facts: [{}],
           compute_answer=lambda facts, target: facts.outline_corners,
           phrase=phrase_outline_corners),
    # How many inside walls meet a facade: run into an outside wall facing that way.
    Family(name="count_inside_walls_meeting_facade", answer_type="number", operations=("count",), frame=("facade",), relations=2,
           balance=(), bucket=count_bucket,
           find_targets=lambda facts: [{"facade": facade} for facade in FACADES],
           compute_answer=lambda facts, target: sum(target["facade"] in facades
                                                    for facades in facts.walls_meeting_facades),
           phrase=phrase_walls_meeting_facade),

    # SHAPE
    # Whether the plan is taller than it is wide, by its outside walls.
    Family(name="plan_shape", answer_type="bool", operations=("shape",), frame=("plan",), relations=0,
           find_targets=lambda facts: [{}] if clearly_apart(*plan_extent(facts), ASPECT_MARGIN) else [],
           compute_answer=lambda facts, target: plan_extent(facts)[1] > plan_extent(facts)[0],
           phrase=lambda rng, target, taller: phrase_taller_than_wide(rng, "plan_shape", None, taller)),
    # Whether a room that only appears once in the plan is taller than it is wide. Balconies left out.
    Family(name="unique_room_shape", answer_type="bool", operations=("shape",), frame=("plan",), relations=1,
           balance=(),
           find_targets=lambda facts: [{"room": kind} for kind in without(ROOMS, "balcony")
                                       if facts.counts[kind] == 1
                                       and clearly_apart(*room_extent(facts, kind), ASPECT_MARGIN)],
           compute_answer=lambda facts, target: room_extent(facts, target["room"])[1] > room_extent(facts, target["room"])[0],
           phrase=lambda rng, target, taller: phrase_taller_than_wide(rng, "unique_room_shape", target["room"], taller)),
    # Which of two rooms that only appear once in the plan, is larger by area. Balconies and living room left out.
    Family(name="compare_unique_room_areas", answer_type="choice", options=lambda target: [target["first"], target["second"]],
           operations=("shape", "compare"), frame=("plan",), relations=1,
           find_targets=lambda facts: [{"first": first, "second": second}
                                       for first, second in combinations(
                                           [kind for kind in without(ROOMS, "balcony", "living")
                                            if facts.counts[kind] == 1], 2)
                                       if areas_told_apart(facts, first, second)],
           compute_answer=lambda facts, target: larger_room(facts, target["first"], target["second"]),
           phrase=phrase_compare_room_areas),

    # COUNT IN PLAN
    # How many of a structure, a kind of room or a piece of furniture the whole plan has. The living room left out.
    count_in_plan_family("count_structures_in_plan", STRUCTURES),
    count_in_plan_family("count_rooms_in_plan", without(ROOMS, "living")),
    count_in_plan_family("count_furniture_in_plan", FURNITURE),
    # How many of a structure run one way: walls as the drawing shows them, or wall segments as the record holds them.
    Family(name="count_structures_by_direction", answer_type="number", operations=("count",), frame=("plan", "direction"),
           relations=lambda target: wall_hop(target["class"]),
           find_targets=lambda facts: [{"class": kind, "direction": direction}
                                       for kind in STRUCTURES
                                       for direction in range(len(VOCABULARY["directions"]))],
           compute_answer=lambda facts, target: facts.count_by_direction(target["class"], target["direction"]),
           phrase=lambda rng, target, count: phrase_count(
               rng, "count_structures_by_direction", target["class"],
               {"plan": plan_name(rng), "direction": VOCABULARY["directions"][target["direction"]]}, count)),
    # How many rooms the plan has in all, as its record holds them, balconies left out.
    Family(name="count_total_rooms", answer_type="number", operations=("count",), frame=("plan",), relations=0,
           find_targets=lambda facts: [{"class": "room"}],
           compute_answer=lambda facts, target: len(facts.rooms),
           phrase=lambda rng, target, count: phrase_count(rng, "count_total_rooms", "room", {"plan": plan_name(rng)}, count)),
    # How many rooms have a window, or have none. Balconies don't count
    Family(name="count_total_rooms_with_windows", answer_type="number", operations=("count",), frame=("plan",), relations=1,
           find_targets=lambda facts: [{"class": "window", "has": has} for has in (True, False)],
           compute_answer=lambda facts, target: count_holders_with(facts, "room", target["class"], target["has"]),
           phrase=lambda rng, target, count: phrase_count_holders_with(rng, "room", target, count)),
    # How many walls of a class have an opening, or have none: walls as the drawing shows them, or wall
    # segments as the record holds them. Each wall only with the opening it can hold:
    # an outside wall with windows, an inside wall with doors.
    Family(name="count_walls_with_openings", answer_type="number", operations=("count",), frame=("plan",),
           relations=lambda target: 1 + wall_hop(target["holder"]),
           find_targets=lambda facts: [{"holder": holder, "class": "window" if holder.startswith("outside") else "door",
                                        "has": has} for holder in WALLS for has in (True, False)],
           compute_answer=lambda facts, target: count_holders_with(facts, target["holder"], target["class"], target["has"]),
           phrase=lambda rng, target, count: phrase_count_holders_with(rng, target["holder"], target, count)),
    # Which of two openings the plan has more of.
    Family(name="compare_openings_in_plan", answer_type="choice", options=lambda target: [target["first"], target["second"], "same"],
           operations=("count", "compare"), frame=("plan",), relations=0,
           find_targets=lambda facts: [{"first": first, "second": second}
                                       for first, second in combinations(OPENINGS, 2)],
           compute_answer=lambda facts, target: more_of(facts, target["first"], target["second"]),
           phrase=phrase_compare),
    # How many more of one opening the plan has than of another: negative when it has fewer.
    Family(name="difference_openings_in_plan", answer_type="number", operations=("count", "compare"), frame=("plan",), relations=0,
           find_targets=lambda facts: [{"first": first, "second": second}
                                       for pair in combinations(OPENINGS, 2)
                                       for first, second in (pair, pair[::-1])],
           compute_answer=lambda facts, target: facts.counts[target["first"]] - facts.counts[target["second"]],
           phrase=phrase_difference),
    # Which way more of a structure run, horizontal or vertical. Outside walls don't count as they are always the same
    Family(name="compare_structures_by_direction", answer_type="choice", options=lambda target: [*VOCABULARY["directions"], "same"],
           operations=("count", "compare"), frame=("plan", "direction"),
           relations=lambda target: wall_hop(target["class"]),
           find_targets=lambda facts: [{"class": kind} for kind in without(STRUCTURES, "outside wall")],
           compute_answer=lambda facts, target: more_in(
               [facts.count_by_direction(target["class"], direction) for direction in (0, 1)],
               VOCABULARY["directions"]),
           phrase=lambda rng, target, more: phrase_compare_places(
               rng, "compare_structures_by_direction", target["class"], VOCABULARY["directions"],
               VOCABULARY["directions"], more)),
    # How many rooms open off the living room, balconies left out.
    Family(name="count_total_rooms_from_living_room", answer_type="number", operations=("count",), frame=("plan",), relations=2,
           find_targets=lambda facts: [{"room": "living", "node": node} for node in [living_room(facts)]
                                       if node is not None],
           compute_answer=lambda facts, target: count_rooms_off(facts, target["node"]),
           phrase=phrase_rooms_off_living_room),

    # COUNT IN ROOM
    # How many windows all the rooms of a kind have.
    Family(name="count_windows_in_room", answer_type="number", operations=("count",), frame=("plan",), relations=1,
           find_targets=lambda facts: [{"class": "window", "room": kind, "rooms": facts.counts[kind]}
                                       for kind in ROOMS if facts.counts[kind]],
           compute_answer=lambda facts, target: count_windows_in_room(facts, target["room"]),
           phrase=phrase_windows_in_room),

    # COUNT IN REGION
    # How many of an opening, a kind of room or a piece of furniture lie clearly in a half or a quarter.
    count_in_region_family("count_openings_in_region", OPENINGS),
    count_in_region_family("count_rooms_in_region", ROOMS, relations=1),
    count_in_region_family("count_furniture_in_region", FURNITURE),
    # Which of two openings a half or a quarter of the plan has more of.
    Family(name="compare_openings_in_region", answer_type="choice", options=lambda target: [target["first"], target["second"], "same"],
           operations=("count", "compare"), frame=("region",), relations=0,
           balance=("first", "second"),
           find_targets=lambda facts: [{"first": first, "second": second, "row": row, "column": column}
                                       for first, second in combinations(OPENINGS, 2)
                                       for row, column in REGIONS
                                       if told_apart(facts, (first, second), [(row, column)])],
           compute_answer=lambda facts, target: more_in(
               [count_in_region(facts, target[at], target["row"], target["column"]) for at in ("first", "second")],
               [target["first"], target["second"]]),
           phrase=lambda rng, target, more: phrase_compare(
               rng, target, more, "compare_openings_in_region",
               lambda: {"region": region_name(rng, target["row"], target["column"], plan_name(rng))})),
    # Which quarter of the plan has the most of an opening; halves overlap, so they are left to comparisons.
    Family(name="most_opening_in_region", answer_type="list", operations=("count", "extreme"), frame=("region",), relations=0,
           find_targets=lambda facts: [{"class": kind} for kind in OPENINGS
                                       if told_apart(facts, (kind,), QUARTERS)],
           compute_answer=lambda facts, target: extreme_in(
               [count_in_region(facts, target["class"], *quarter) for quarter in QUARTERS],
               [region_label(*quarter) for quarter in QUARTERS]),
           phrase=lambda rng, target, most: phrase_extreme(
               rng, "most_opening_in_region", target["class"], [region_label(*quarter) for quarter in QUARTERS],
               short_region_names(rng, QUARTERS), most)),
    # In which of two parts of the plan there are more of an opening: opposite halves, or two quarters.
    Family(name="compare_openings_between_regions", answer_type="choice", options=lambda target: [region_label(*target["first"]), region_label(*target["second"]), "same"],
           operations=("count", "compare"), frame=("region",), relations=0,
           balance=("class",),
           find_targets=lambda facts: [{"class": kind, "first": first, "second": second}
                                       for kind in OPENINGS
                                       for first, second in REGION_PAIRS
                                       if told_apart(facts, (kind,), [first, second])],
           compute_answer=lambda facts, target: more_in(
               [count_in_region(facts, target["class"], *target[at]) for at in ("first", "second")],
               [region_label(*target[at]) for at in ("first", "second")]),
           phrase=lambda rng, target, more: phrase_compare_places(
               rng, "compare_openings_between_regions", target["class"],
               [region_label(*target[at]) for at in ("first", "second")],
               short_region_names(rng, [target["first"], target["second"]]), more)),

    # COUNT IN FACADE
    # How many windows are on a facade of the plan, by where they face.
    Family(name="count_windows_on_facade", answer_type="number", operations=("count",), frame=("facade",), relations=0,
           balance=("class",), bucket=count_bucket,
           find_targets=lambda facts: [{"class": "window", "facade": facade} for facade in FACADES],
           compute_answer=lambda facts, target: count_on_facade(facts, target["class"], target["facade"]),
           phrase=lambda rng, target, count: phrase_count(
               rng, "count_windows_on_facade", target["class"],
               {"facade": facade_name(rng, target["facade"], plan_name(rng))}, count)),
    # On which of two facades there are more windows, by where they face.
    Family(name="compare_windows_between_facades", answer_type="choice", options=lambda target: [VOCABULARY["facades"]["sides"][target[at]] for at in ("first", "second")] + ["same"],
           operations=("count", "compare"), frame=("facade",), relations=0,
           balance=("class",),
           find_targets=lambda facts: [{"class": "window", "first": first, "second": second}
                                       for first, second in FACADE_PAIRS],
           compute_answer=lambda facts, target: more_in(
               [count_on_facade(facts, target["class"], target[at]) for at in ("first", "second")],
               [VOCABULARY["facades"]["sides"][target[at]] for at in ("first", "second")]),
           phrase=lambda rng, target, more: phrase_compare_places(
               rng, "compare_windows_between_facades", target["class"],
               [VOCABULARY["facades"]["sides"][target[at]] for at in ("first", "second")],
               short_facade_names(rng, [target["first"], target["second"]]), more)),
    # Which facade has the most windows, by where they face.
    Family(name="most_windows_on_facade", answer_type="list", operations=("count", "extreme"), frame=("facade",), relations=0,
           find_targets=lambda facts: [{"class": "window"}],
           compute_answer=lambda facts, target: extreme_in(
               [count_on_facade(facts, target["class"], facade) for facade in FACADES],
               [VOCABULARY["facades"]["sides"][facade] for facade in FACADES]),
           phrase=lambda rng, target, most: phrase_extreme(
               rng, "most_windows_on_facade", target["class"],
               [VOCABULARY["facades"]["sides"][facade] for facade in FACADES], short_facade_names(rng, FACADES), most)),

    # EXISTS IN PLAN
    # Whether any bedroom has a door into a bathroom of its own.
    Family(name="exists_bedroom_with_bathroom", answer_type="bool", operations=("exist",), frame=("plan",), relations=2,
           find_targets=lambda facts: [{"room": "bedroom"}] if facts.counts["bedroom"] else [],
           compute_answer=lambda facts, target: any(facts.room_ensuites.values()),
           phrase=phrase_bedroom_with_bathroom),
    # Whether a door exists between two rooms that only appear once in the plan and share a wall. Balconies left out.
    Family(name="exists_door_between_unique_rooms", answer_type="bool", operations=("exist",), frame=("plan",), relations=2,
           balance=(),
           find_targets=lambda facts: [{"first": first, "second": second} for first, second in unique_neighbours(facts)],
           compute_answer=lambda facts, target: door_between(facts, target["first"], target["second"]),
           phrase=phrase_door_between),
    # Whether the wall the entrance stands in has a window too.
    Family(name="exists_window_in_entrance_wall", answer_type="bool", operations=("exist",), frame=("plan",), relations=3,
           find_targets=lambda facts: [{"class": "window"}] if facts.entrance is not None else [],
           compute_answer=lambda facts, target: entrance_wall_has(facts, target["class"]),
           phrase=phrase_entrance_wall_has),

    # EXISTS IN ROOM
    # Wether a room or all of its kind have a window. Balconies left out.
    Family(name="exists_window_in_room", answer_type="bool", operations=("exist",), frame=("plan",), relations=1,
           balance=(),
           find_targets=lambda facts: [{"class": "window", "room": kind, "rooms": facts.counts[kind]}
                                       for kind in without(ROOMS, "balcony") if facts.counts[kind]],
           compute_answer=lambda facts, target: every_room_has(facts, target["room"], target["class"]),
           phrase=phrase_every_room_has),
    # Whether a room or all of its kind have a piece of furniture.
    Family(name="exists_furniture_in_room", answer_type="bool", operations=("exist",), frame=("plan",), relations=1,
           balance=(),
           find_targets=lambda facts: [{"class": item, "room": kind, "rooms": facts.counts[kind]}
                                       for kind, items in OPTIONAL_FURNITURE.items() if facts.counts[kind]
                                       for item in items],
           compute_answer=lambda facts, target: every_room_has(facts, target["room"], target["class"]),
           phrase=phrase_every_room_has),
    # Whether a room that only appears once in the plan with a unique piece of furniture has a window. Balconies left out.
    Family(name="exists_window_in_unique_room_with_furniture", answer_type="bool", operations=("exist",), frame=("plan",), relations=2,
           balance=(),
           find_targets=lambda facts: [{"class": "window", "item": item} for item in FURNITURE
                                       if furniture_room(facts, item) is not None
                                       and facts.counts[facts.record["nodes"][furniture_room(facts, item)]["class"]] == 1],
           compute_answer=lambda facts, target: facts.room_openings[furniture_room(facts, target["item"])]["window"] > 0,
           phrase=phrase_in_room_with),
    # Whether a repeated room with a unique piece of furniture has a window, balcony or bathroom of its own when the other differs. Balconies left out.
    repeated_room_family("exists_window_in_repeated_room_with_furniture", "window", without(ROOMS, "balcony"), 2),
    repeated_room_family("exists_balcony_in_bedroom_with_furniture", "balcony", ("bedroom",), 3),
    repeated_room_family("exists_bathroom_in_bedroom_with_furniture", "bathroom", ("bedroom",), 3),

    # EXISTS IN REGION
    # Whether there is a kind of room or a piece of furniture in a half or a quarter of the plan.
    exists_in_region_family("exists_room_in_region", ROOMS, relations=1),
    exists_in_region_family("exists_furniture_in_region", FURNITURE),

    # LIST IN PLAN
    # Which rooms open onto a balcony, 'none' for a plan where none does.
    Family(name="list_rooms_with_balcony", answer_type="list", operations=("list",), frame=("plan",), relations=2,
           find_targets=lambda facts: [{"counts": room_counts(facts)}],
           compute_answer=lambda facts, target: rooms_with_balcony(facts),
           phrase=phrase_rooms_with_balcony),
    # Which rooms a room that only appears once in the plan shares a wall with, balconies left out.
    Family(name="list_adjacent_rooms", answer_type="list", operations=("list",), frame=("plan",), relations=2,
           find_targets=lambda facts: [{"room": kind, "counts": room_counts(facts)} for kind in without(ROOMS, "balcony")
                                       if facts.counts[kind] == 1],
           compute_answer=lambda facts, target: adjacent_rooms(facts, target["room"]),
           phrase=phrase_adjacent_rooms),

    # LIST IN FACADE
    # Which rooms lie along a facade, balconies left out.
    Family(name="list_rooms_on_facade", answer_type="list", operations=("list",), frame=("facade",), relations=1,
           find_targets=lambda facts: [{"facade": facade, "counts": room_counts(facts)} for facade in FACADES],
           compute_answer=lambda facts, target: rooms_on_facade(facts, target["facade"]),
           phrase=phrase_rooms_on_facade),
    # Which facades a room that only appears once in the plan lies along.
    Family(name="list_facades_for_unique_room", answer_type="list", operations=("locate", "list"), frame=("facade",), relations=1,
           find_targets=lambda facts: [{"room": kind} for kind in ROOMS
                                       if facts.counts[kind] == 1 and room_facades(facts, kind)],
           compute_answer=lambda facts, target: room_facades(facts, target["room"]),
           phrase=phrase_room_facades),

    # LIST IN ROOM
    # What furniture a room that only appears once in the plan has, or 'none' when it has none.
    Family(name="list_furniture_in_unique_room", answer_type="list", operations=("list",), frame=("plan",), relations=1,
           find_targets=lambda facts: [{"room": kind} for kind in without(ROOMS, "storage")
                                       if facts.counts[kind] == 1],
           compute_answer=lambda facts, target: room_furniture_listed(facts, target["room"]),
           phrase=phrase_room_furniture),

    # LOCATION
    # Where the plan's entrance is: the facade it faces and the part of the plan it lies in.
    Family(name="locate_entrance", answer_type="location", operations=("locate",), frame=("region", "facade"), relations=0,
           find_targets=lambda facts: [{"class": ENTRANCE}] if facts.entrance is not None else [],
           compute_answer=lambda facts, target: locate_entrance(facts),
           phrase=phrase_locate_entrance),
    # Where a room that only appears once in the plan lies.
    Family(name="locate_unique_room", answer_type="location", operations=("locate",), frame=("region",), relations=1,
           find_targets=lambda facts: [{"room": kind} for kind in ROOMS
                                       if facts.counts[kind] == 1 and any(facts.room_place(only_room(facts, kind)))],
           compute_answer=lambda facts, target: region_label(*facts.room_place(only_room(facts, target["room"]))),
           phrase=lambda rng, target, region: phrase_room_location(rng, "locate_unique_room", target, region)),
    # Where one repeated room in a plan with a unique piece of furniture lies. Balconies left out.
    Family(name="locate_repeated_room_with_furniture", answer_type="location", operations=("locate",), frame=("region",), relations=2,
           find_targets=lambda facts: [{"room": kind, "item": item}
                                       for kind in without(ROOMS, "balcony") if facts.counts[kind] > 1
                                       for item in OPTIONAL_FURNITURE[kind]
                                       if len(found := rooms_with_item(facts, kind, item)) == 1
                                       and any(facts.room_place(found[0]))],
           compute_answer=lambda facts, target: region_label(*facts.room_place(
               rooms_with_item(facts, target["room"], target["item"])[0])),
           phrase=lambda rng, target, region: phrase_room_location(
               rng, "locate_repeated_room_with_furniture", target, region)),
    # Whether a room that only appears once in the plan lies above or below another, or left or right of it.
    Family(name="compare_unique_room_positions", answer_type="choice", options=lambda target: list(POSITIONS[target["axis"]]),
           operations=("locate", "compare"), frame=("plan",), relations=1,
           find_targets=lambda facts: [{"first": first, "second": second, "axis": axis}
                                       for first, second in combinations(
                                           [kind for kind in ROOMS if facts.counts[kind] == 1], 2)
                                       for axis in POSITIONS
                                       if room_position(facts, first, second, axis)],
           compute_answer=lambda facts, target: room_position(facts, target["first"], target["second"], target["axis"]),
           phrase=phrase_room_positions),
]
