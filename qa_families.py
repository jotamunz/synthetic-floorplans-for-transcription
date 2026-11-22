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

import random
from dataclasses import dataclass
from itertools import combinations
from typing import Any, Callable

from captioning_utils import config
from plan_facts import ENTRANCE, Entity, Facts

#: Per family, its questions, the sentences of its answers and what it asks about; and what the plan is called.
VOCABULARY = config("qa_vocabulary.json")

#: What each kind is called, under its name in `Facts.counts`: a class as the image captioning set calls it,
#: a wall as the drawing shows it, and a wall segment as the entity captioning sets call the record's
#: pieces; and a room as the image captioning set calls it. Its singular and plural names are in the same
#: order, so that a name can be taken in both.
CLASSES = {**config("vocabulary.json")["classes"],
           **{f"{kind} segment": names for kind, names in config("entity_vocabulary.json")["classes"].items()},
           "room": config("vocabulary.json")["rooms"]}


@dataclass(frozen=True)
class Family:
    """A kind of question: what answering it takes, and three functions.

    `operations` are what the answer computes, in order: `exist`, `count`, `compare`, `extreme`, `locate`
    or `shape`, comparisons and extremes counting first. `frame` is the spatial filters it applies: `plan`
    for the whole plan, `region` where something lies, `facade` where it faces, `direction` which way it
    runs. `relations` is how many relations between entities the answer follows, `in`, `joined` or a room's
    walls; filtering and counting follow none.

    `find_targets` lists every target a plan can be asked about, `compute_answer` works out the answer for
    one as a value, and `phrase` puts question and answer in words, the answer as a whole sentence. The
    value's type is the family's own, a number for one that counts, so that its two other functions agree
    on it between themselves.

    A sampler picks one of a family's targets at random, every target alike, unless the family balances its
    answers. Then `balance` names the fields of a target picked alike, such as its class, and the rest, such
    as its facade, are picked by answer: the answers the plan gives are grouped by `bucket`, by their value
    unless the family groups them otherwise, and every group is as likely as any other. Only a family whose
    answers lean one way within a plan balances them, such as whether a facade has a window."""
    name: str
    operations: tuple
    frame: tuple
    relations: int
    find_targets: Callable[[Facts], list]
    compute_answer: Callable[[Facts, dict], Any]
    phrase: Callable[[random.Random, dict, Any], tuple]
    balance: tuple | None = None
    bucket: Callable[[Any], str] = str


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


def told_apart(facts: Facts, kinds: tuple, places: list, direction: int | None = None) -> bool:
    """Whether a question counting classes in parts of the plan has an answer the drawing shows: some of
    them lie clearly in one of the parts, or none lie near any. When all that lie near are in the central
    band, every part counts none of them though the drawing shows them there, so it is not asked."""
    found = [entity for entity in facts.entities
             if entity.kind in kinds and (direction is None or entity.direction == direction)]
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


def count_in_region(facts: Facts, kind: str, row: int, column: int, direction: int | None = None) -> int:
    """How many nodes of a class lie clearly in a part of the plan; only those running one way, 0
    horizontal or 1 vertical, when a direction is given."""
    return sum(entity.kind == kind and in_region(entity, row, column)
               and (direction is None or entity.direction == direction) for entity in facts.entities)


def count_on_facade(facts: Facts, kind: str, facade: int) -> int:
    """How many nodes of a class are on a facade, by where they face."""
    return sum(node["class"] == kind and on == facade for node, on in zip(facts.record["nodes"], facts.facades))


def more_in(counts: list, labels: list) -> str:
    """The label of the place with more of two counts; 'same' when as many."""
    if counts[0] == counts[1]:
        return "same"
    return labels[0] if counts[0] > counts[1] else labels[1]


def extreme_in(counts: list, labels: list, fewest: bool = False) -> str:
    """The labels of the places with the most of a count, or the fewest, joined by ', ' when several share
    it: 'left', 'top, left'; 'none' when every place has none."""
    if max(counts) == 0:
        return "none"
    extreme = min(counts) if fewest else max(counts)
    return ", ".join(label for count, label in zip(counts, labels) if count == extreme)


def listed(names: list) -> str:
    """'the left facade', 'the left facade and the top facade', 'a, b and c'."""
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def phrase_extreme(rng: random.Random, family: str, kind: str, labels: list, names: list, extreme: str,
                   direction: int | None = None) -> tuple:
    """'Which facade of the plan has the most windows?' 'The left facade of the plan has the most windows.'
    The same for the fewest, and for those running one way: 'the most vertical windows'. `labels` and
    `names` are every place the question is about, in the same order; several places sharing the most are
    all named, and all of them are said to have as many."""
    words = VOCABULARY[family]
    plural = class_name(rng, kind)[1]
    if direction is not None:
        plural = f"{VOCABULARY['directions'][direction]} {plural}"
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


def phrase_compare(rng: random.Random, target: dict, more: str, family: str = "compare_class_counts",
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
    words = VOCABULARY["compare_class_counts_difference"]
    first_singular, first = class_name(rng, target["first"])
    second = class_name(rng, target["second"])[1]
    plan = plan_name(rng)
    question = rng.choice(words["questions"]).format(first=first, second=second, plan=plan)
    form = "same" if difference == 0 else "more" if difference > 0 else "fewer"
    # '1 more window than doors', '2 more windows than doors'.
    named = first_singular if abs(difference) == 1 else first
    return question, words["answers"][form].format(count=abs(difference), first=named, second=second, plan=plan)


def entrance_location(facts: Facts) -> str:
    """Where the entrance is, both ways: the facade it faces, then the part of the plan it lies in, as
    'bottom top left'; a part of 'middle' when it lies clearly in neither half on either axis."""
    entity = next(entity for entity in facts.entities if entity.kind == ENTRANCE)
    side = VOCABULARY["facades"]["sides"][facts.entrance]
    return f"{side} {region_label(entity.row, entity.column) or 'middle'}"


def phrase_entrance_location(rng: random.Random, target: dict, location: str) -> tuple:
    """'Where is the front door of the layout?' 'The front door is on the bottom facade and lies in the top
    left quarter of the layout.' The facade and the region are read back from the answer's value, its first
    word and the rest."""
    words = VOCABULARY["entrance_location"]
    side, region = location.split(" ", 1)
    singular = class_name(rng, ENTRANCE)[0]
    plan = plan_name(rng)
    facade = short_facade_names(rng, [VOCABULARY["facades"]["sides"].index(side)])[0]
    question = rng.choice(words["questions"]).format(singular=singular, plan=plan)
    if region == "middle":
        return question, words["answers"]["middle"].format(singular=singular, facade=facade, plan=plan)
    row, column = next((row, column) for row, column in REGIONS if region_label(row, column) == region)
    return question, words["answers"]["region"].format(singular=singular, facade=facade, plan=plan,
                                                       region=region_name(rng, row, column, plan))


def phrase_plan_shape(rng: random.Random, target: dict, shape: str) -> tuple:
    """'What shape is the layout?' 'The layout is wider than it is tall.'"""
    words = VOCABULARY["plan_shape"]
    plan = plan_name(rng)
    return rng.choice(words["questions"]).format(plan=plan), words["answers"][shape].format(plan=plan)


def entrance_wall_has(facts: Facts, kind: str) -> bool:
    """Whether the wall the entrance stands in, the whole wall as the drawing shows it, has an opening of a
    class too."""
    entrance = next(at for at, node in enumerate(facts.record["nodes"]) if node["class"] == ENTRANCE)
    wall = facts.segment_walls[facts.holders[entrance]]
    return facts.openings_by_wall.get(wall, {}).get(kind, 0) > 0


def phrase_entrance_wall_has(rng: random.Random, target: dict, has: bool) -> tuple:
    """'Is there a window in the same wall as the front door?' 'Yes, the wall with the front door has a
    window too.'"""
    words = VOCABULARY["entrance_wall_has_class"]
    singular, plural = class_name(rng, target["class"])
    names = {"singular": singular, "plural": plural, "a_singular": with_article(singular),
             "entrance": class_name(rng, ENTRANCE)[0], "plan": plan_name(rng)}
    question = rng.choice(words["questions"]).format(**names)
    return question, words["answers"]["yes" if has else "no"].format(**names)


def openings_of(facts: Facts, holder: str) -> list:
    """The openings of every holder of a kind, by its name in `Facts.counts`, each as a count per class:
    the walls as the drawing shows them, the wall segments as the record holds them, or the rooms."""
    if holder == "room":
        return facts.openings_by_room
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


def entrance_room(facts: Facts) -> int:
    """The room the entrance opens into, by its position in `Facts.room_outlines`."""
    return next(room for room, openings in enumerate(facts.openings_by_room) if openings.get(ENTRANCE, 0))


def phrase_room_class_count(rng: random.Random, target: dict, count: int) -> tuple:
    """'How many doors does the room with the front door have?' 'The room with the front door has 3 doors.'
    The room is named by the entrance it opens into, the same in question and answer."""
    words = VOCABULARY["room_class_count"]
    singular, plural = class_name(rng, target["class"])
    room = rng.choice(words["rooms"][target["room"]]).format(entrance=class_name(rng, ENTRANCE)[0])
    names = {"singular": singular, "plural": plural, "room": room, "count": count, "plan": plan_name(rng)}
    question = rng.choice(words["questions"]).format(**names)
    form = "none" if count == 0 else "one" if count == 1 else "many"
    answer = words["answers"][form].format(**names)
    return question, answer[0].upper() + answer[1:]


def count_rooms_on_facade(facts: Facts, kind: str, facade: int) -> int:
    """How many rooms have an opening of a class on a facade, by where the opening faces."""
    return len({room for at, rooms in facts.opening_rooms.items()
                if facts.record["nodes"][at]["class"] == kind and facts.facades[at] == facade for room in rooms})


def phrase_count_rooms_on_facade(rng: random.Random, target: dict, count: int) -> tuple:
    """'How many rooms have at least one window on the left facade of the plan?' '2 rooms have at least one
    window on the left facade of the plan.' Having one is said as `count_holders_with_class` says it."""
    words = VOCABULARY["count_rooms_with_class_on_facade"]
    room, rooms = class_name(rng, "room")
    singular, plural = class_name(rng, target["class"])
    having_plural, having_singular = rng.choice(VOCABULARY["count_holders_with_class"]["having"]["with"])
    names = {"singular": singular, "plural": plural}
    names |= {"room": room, "rooms": rooms, "count": count, "having": having_plural.format(**names),
              "has": having_singular.format(**names), "facade": facade_name(rng, target["facade"], plan_name(rng))}
    question = rng.choice(words["questions"]).format(**names)
    form = "none" if count == 0 else "one" if count == 1 else "many"
    return question, words["answers"][form].format(**names)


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


#: Every family, in no order that matters.
FAMILIES = [
    # How many corners the plan's outline has, where outside walls meet at an angle, outwards or inwards.
    Family(name="count_outline_corners", operations=("count",), frame=("plan",), relations=1,
           find_targets=lambda facts: [{}],
           compute_answer=lambda facts, target: facts.outline_corners,
           phrase=phrase_outline_corners),
    # How many inside walls, as the drawing shows them, meet a facade: run into an outside wall facing that way.
    Family(name="count_inside_walls_meeting_facade", operations=("count",), frame=("facade",), relations=1,
           balance=(), bucket=count_bucket,
           find_targets=lambda facts: [{"facade": facade} for facade in FACADES],
           compute_answer=lambda facts, target: sum(target["facade"] in facades
                                                    for facades in facts.walls_meeting_facades),
           phrase=phrase_walls_meeting_facade),
    # How many rooms have an opening of a class on a facade, by where the opening faces.
    Family(name="count_rooms_with_class_on_facade", operations=("count",), frame=("facade",), relations=1,
           balance=("class",), bucket=count_bucket,
           find_targets=lambda facts: [{"class": kind, "facade": facade}
                                       for kind in VOCABULARY["count_rooms_with_class_on_facade"]["classes"]
                                       for facade in FACADES],
           compute_answer=lambda facts, target: count_rooms_on_facade(facts, target["class"], target["facade"]),
           phrase=phrase_count_rooms_on_facade),
    # How many openings of a class a room has, the room named by what it holds: for now the room the
    # entrance opens into. Asked only of a plan with a single entrance.
    Family(name="room_class_count", operations=("count",), frame=("plan",), relations=2,
           find_targets=lambda facts: [{"room": "entrance", "class": kind}
                                       for kind in VOCABULARY["room_class_count"]["classes"]]
           if facts.entrance is not None else [],
           compute_answer=lambda facts, target: facts.openings_by_room[entrance_room(facts)].get(target["class"], 0),
           phrase=phrase_room_class_count),
    # Whether the wall the entrance stands in has an opening of a class too: the whole wall, as the drawing
    # shows it. Asked only of a plan with a single entrance.
    Family(name="entrance_wall_has_class", operations=("exist",), frame=("plan",), relations=2,
           find_targets=lambda facts: [{"class": kind} for kind in VOCABULARY["entrance_wall_has_class"]["classes"]]
           if facts.entrance is not None else [],
           compute_answer=lambda facts, target: entrance_wall_has(facts, target["class"]),
           phrase=phrase_entrance_wall_has),
    # How many walls of a class have an opening of a class, or have none: walls as the drawing shows them,
    # or wall segments as the record holds them, each with the classes of openings it is asked about.
    Family(name="count_wall_with_class", operations=("count",), frame=("plan",), relations=1,
           find_targets=lambda facts: [{"holder": holder, "class": kind, "has": has}
                                       for holder, kinds in VOCABULARY["count_wall_with_class"]["holders"].items()
                                       for kind in kinds for has in (True, False)],
           compute_answer=lambda facts, target: count_holders_with(facts, target["holder"], target["class"], target["has"]),
           phrase=lambda rng, target, count: phrase_count_holders_with(rng, target["holder"], target, count)),
    # How many rooms have an opening of a class, or have none.
    Family(name="count_room_with_class", operations=("count",), frame=("plan",), relations=1,
           find_targets=lambda facts: [{"class": kind, "has": has}
                                       for kind in VOCABULARY["count_room_with_class"]["classes"] for has in (True, False)],
           compute_answer=lambda facts, target: count_holders_with(facts, "room", target["class"], target["has"]),
           phrase=lambda rng, target, count: phrase_count_holders_with(rng, "room", target, count)),
    # How the plan's outline is shaped: square, wide or tall. A plan whose shape is not evident, in between
    # square and elongated, has no target, so it is never asked.
    Family(name="plan_shape", operations=("shape",), frame=("plan",), relations=0,
           find_targets=lambda facts: [{}] if facts.shape else [],
           compute_answer=lambda facts, target: VOCABULARY["shapes"][facts.shape],
           phrase=phrase_plan_shape),
    # Where the plan's entrance is: the facade it faces and the part of the plan it lies in, which differ
    # for an entrance in a facade set back into the plan. Asked only of a plan with a single entrance.
    Family(name="entrance_location", operations=("locate",), frame=("region", "facade"), relations=0,
           find_targets=lambda facts: [{"class": ENTRANCE}] if facts.entrance is not None else [],
           compute_answer=lambda facts, target: entrance_location(facts),
           phrase=phrase_entrance_location),
    # How many of a class the whole plan has: walls as the drawing shows them, or wall segments as the
    # record holds them.
    Family(name="count_in_plan", operations=("count",), frame=("plan",), relations=0,
           find_targets=lambda facts: [{"class": kind} for kind in VOCABULARY["count_in_plan"]["classes"]],
           compute_answer=lambda facts, target: facts.counts[target["class"]],
           phrase=lambda rng, target, count: phrase_count(rng, "count_in_plan", target["class"],
                                                          {"plan": plan_name(rng)}, count)),
    # How many of a class run one way: walls as the drawing shows them, or wall segments as the record
    # holds them.
    Family(name="count_by_direction", operations=("count",), frame=("plan", "direction"), relations=0,
           find_targets=lambda facts: [{"class": kind, "direction": direction}
                                       for kind in VOCABULARY["count_by_direction"]["classes"]
                                       for direction in range(len(VOCABULARY["directions"]))],
           compute_answer=lambda facts, target: facts.count_by_direction(target["class"], target["direction"]),
           phrase=lambda rng, target, count: phrase_count(
               rng, "count_by_direction", target["class"],
               {"plan": plan_name(rng), "direction": VOCABULARY["directions"][target["direction"]]}, count)),
    # How many of a class lie clearly in a half or a quarter of the plan.
    Family(name="count_in_region", operations=("count",), frame=("region",), relations=0,
           balance=("class",), bucket=count_bucket,
           find_targets=lambda facts: [{"class": kind, "row": row, "column": column}
                                       for kind in VOCABULARY["count_in_region"]["classes"] for row, column in REGIONS],
           compute_answer=lambda facts, target: count_in_region(facts, target["class"], target["row"], target["column"]),
           phrase=lambda rng, target, count: phrase_count(
               rng, "count_in_region", target["class"],
               {"region": region_name(rng, target["row"], target["column"], plan_name(rng))}, count)),
    # How many of a class are on a facade of the plan, by where they face.
    Family(name="count_on_facade", operations=("count",), frame=("facade",), relations=0,
           balance=("class",), bucket=count_bucket,
           find_targets=lambda facts: [{"class": kind, "facade": facade}
                                       for kind in VOCABULARY["count_on_facade"]["classes"]
                                       for facade in range(len(VOCABULARY["facades"]["sides"]))],
           compute_answer=lambda facts, target: count_on_facade(facts, target["class"], target["facade"]),
           phrase=lambda rng, target, count: phrase_count(
               rng, "count_on_facade", target["class"],
               {"facade": facade_name(rng, target["facade"], plan_name(rng))}, count)),
    # How many rooms the plan has, balconies among them.
    Family(name="count_rooms", operations=("count",), frame=("plan",), relations=0,
           find_targets=lambda facts: [{"class": "room"}],
           compute_answer=lambda facts, target: facts.rooms,
           phrase=lambda rng, target, count: phrase_count(rng, "count_rooms", "room", {"plan": plan_name(rng)}, count)),
    # Which of two kinds the plan has more of; walls as the drawing shows them.
    Family(name="compare_class_counts", operations=("count", "compare"), frame=("plan",), relations=0,
           find_targets=lambda facts: [{"first": first, "second": second}
                                       for first, second in VOCABULARY["compare_class_counts"]["pairs"]],
           compute_answer=lambda facts, target: more_of(facts, target["first"], target["second"]),
           phrase=phrase_compare),
    # Which of two classes a half or a quarter of the plan has more of, counting what lies clearly in it.
    Family(name="compare_class_counts_in_region", operations=("count", "compare"), frame=("region",), relations=0,
           balance=("first", "second"),
           find_targets=lambda facts: [{"first": first, "second": second, "row": row, "column": column}
                                       for first, second in VOCABULARY["compare_class_counts_in_region"]["pairs"]
                                       for row, column in REGIONS
                                       if told_apart(facts, (first, second), [(row, column)])],
           compute_answer=lambda facts, target: more_in(
               [count_in_region(facts, target[at], target["row"], target["column"]) for at in ("first", "second")],
               [target["first"], target["second"]]),
           phrase=lambda rng, target, more: phrase_compare(
               rng, target, more, "compare_class_counts_in_region",
               lambda: {"region": region_name(rng, target["row"], target["column"], plan_name(rng))})),
    # How many more of one kind the plan has than of another: negative when it has fewer. Each pair is
    # asked both ways round, as the answer depends on which kind comes first.
    Family(name="compare_class_counts_difference", operations=("count", "compare"), frame=("plan",), relations=0,
           find_targets=lambda facts: [{"first": first, "second": second}
                                       for pair in VOCABULARY["compare_class_counts_difference"]["pairs"]
                                       for first, second in (pair, pair[::-1])],
           compute_answer=lambda facts, target: facts.counts[target["first"]] - facts.counts[target["second"]],
           phrase=phrase_difference),
    # Which way more of a class run, horizontal or vertical: walls as the drawing shows them, or wall
    # segments as the record holds them.
    Family(name="compare_direction_counts", operations=("count", "compare"), frame=("plan", "direction"), relations=0,
           find_targets=lambda facts: [{"class": kind} for kind in VOCABULARY["compare_direction_counts"]["classes"]],
           compute_answer=lambda facts, target: more_in(
               [facts.count_by_direction(target["class"], direction) for direction in (0, 1)],
               VOCABULARY["directions"]),
           phrase=lambda rng, target, more: phrase_compare_places(
               rng, "compare_direction_counts", target["class"], VOCABULARY["directions"],
               VOCABULARY["directions"], more)),
    # On which of two facades there are more of a class, by where they face.
    Family(name="compare_facade_class_counts", operations=("count", "compare"), frame=("facade",), relations=0,
           balance=("class",),
           find_targets=lambda facts: [{"class": kind, "first": first, "second": second}
                                       for kind in VOCABULARY["compare_facade_class_counts"]["classes"]
                                       for first, second in FACADE_PAIRS],
           compute_answer=lambda facts, target: more_in(
               [count_on_facade(facts, target["class"], target[at]) for at in ("first", "second")],
               [VOCABULARY["facades"]["sides"][target[at]] for at in ("first", "second")]),
           phrase=lambda rng, target, more: phrase_compare_places(
               rng, "compare_facade_class_counts", target["class"],
               [VOCABULARY["facades"]["sides"][target[at]] for at in ("first", "second")],
               short_facade_names(rng, [target["first"], target["second"]]), more)),
    # Which facade has the most of a class, by where they face.
    Family(name="most_on_facade", operations=("count", "extreme"), frame=("facade",), relations=0,
           find_targets=lambda facts: [{"class": kind} for kind in VOCABULARY["most_on_facade"]["classes"]],
           compute_answer=lambda facts, target: extreme_in(
               [count_on_facade(facts, target["class"], facade) for facade in FACADES],
               [VOCABULARY["facades"]["sides"][facade] for facade in FACADES]),
           phrase=lambda rng, target, most: phrase_extreme(
               rng, "most_on_facade", target["class"], [VOCABULARY["facades"]["sides"][facade] for facade in FACADES],
               short_facade_names(rng, FACADES), most)),
    # Which quarter of the plan has the most of a class; halves overlap, so they are left to comparisons.
    Family(name="most_in_region", operations=("count", "extreme"), frame=("region",), relations=0,
           find_targets=lambda facts: [{"class": kind} for kind in VOCABULARY["most_in_region"]["classes"]
                                       if told_apart(facts, (kind,), QUARTERS)],
           compute_answer=lambda facts, target: extreme_in(
               [count_in_region(facts, target["class"], *quarter) for quarter in QUARTERS],
               [region_label(*quarter) for quarter in QUARTERS]),
           phrase=lambda rng, target, most: phrase_extreme(
               rng, "most_in_region", target["class"], [region_label(*quarter) for quarter in QUARTERS],
               short_region_names(rng, QUARTERS), most)),
    # Which facade has the fewest of a class, by where they face.
    Family(name="fewest_on_facade", operations=("count", "extreme"), frame=("facade",), relations=0,
           find_targets=lambda facts: [{"class": kind} for kind in VOCABULARY["fewest_on_facade"]["classes"]],
           compute_answer=lambda facts, target: extreme_in(
               [count_on_facade(facts, target["class"], facade) for facade in FACADES],
               [VOCABULARY["facades"]["sides"][facade] for facade in FACADES], fewest=True),
           phrase=lambda rng, target, fewest: phrase_extreme(
               rng, "fewest_on_facade", target["class"], [VOCABULARY["facades"]["sides"][facade] for facade in FACADES],
               short_facade_names(rng, FACADES), fewest)),
    # Which quarter of the plan has the fewest of a class.
    Family(name="fewest_in_region", operations=("count", "extreme"), frame=("region",), relations=0,
           find_targets=lambda facts: [{"class": kind} for kind in VOCABULARY["fewest_in_region"]["classes"]
                                       if told_apart(facts, (kind,), QUARTERS)],
           compute_answer=lambda facts, target: extreme_in(
               [count_in_region(facts, target["class"], *quarter) for quarter in QUARTERS],
               [region_label(*quarter) for quarter in QUARTERS], fewest=True),
           phrase=lambda rng, target, fewest: phrase_extreme(
               rng, "fewest_in_region", target["class"], [region_label(*quarter) for quarter in QUARTERS],
               short_region_names(rng, QUARTERS), fewest)),
    # Which quarter of the plan has the most of a class running one way.
    Family(name="most_in_region_by_direction", operations=("count", "extreme"),
           frame=("region", "direction"), relations=0,
           find_targets=lambda facts: [{"class": kind, "direction": direction}
                                       for kind in VOCABULARY["most_in_region_by_direction"]["classes"]
                                       for direction in range(len(VOCABULARY["directions"]))
                                       if told_apart(facts, (kind,), QUARTERS, direction)],
           compute_answer=lambda facts, target: extreme_in(
               [count_in_region(facts, target["class"], *quarter, target["direction"]) for quarter in QUARTERS],
               [region_label(*quarter) for quarter in QUARTERS]),
           phrase=lambda rng, target, most: phrase_extreme(
               rng, "most_in_region_by_direction", target["class"], [region_label(*quarter) for quarter in QUARTERS],
               short_region_names(rng, QUARTERS), most, target["direction"])),
    # Which quarter of the plan has the fewest of a class running one way.
    Family(name="fewest_in_region_by_direction", operations=("count", "extreme"),
           frame=("region", "direction"), relations=0,
           find_targets=lambda facts: [{"class": kind, "direction": direction}
                                       for kind in VOCABULARY["fewest_in_region_by_direction"]["classes"]
                                       for direction in range(len(VOCABULARY["directions"]))
                                       if told_apart(facts, (kind,), QUARTERS, direction)],
           compute_answer=lambda facts, target: extreme_in(
               [count_in_region(facts, target["class"], *quarter, target["direction"]) for quarter in QUARTERS],
               [region_label(*quarter) for quarter in QUARTERS], fewest=True),
           phrase=lambda rng, target, fewest: phrase_extreme(
               rng, "fewest_in_region_by_direction", target["class"], [region_label(*quarter) for quarter in QUARTERS],
               short_region_names(rng, QUARTERS), fewest, target["direction"])),
    # In which of two parts of the plan there are more of a class: opposite halves, or two quarters.
    Family(name="compare_region_class_counts", operations=("count", "compare"), frame=("region",), relations=0,
           balance=("class",),
           find_targets=lambda facts: [{"class": kind, "first": first, "second": second}
                                       for kind in VOCABULARY["compare_region_class_counts"]["classes"]
                                       for first, second in REGION_PAIRS
                                       if told_apart(facts, (kind,), [first, second])],
           compute_answer=lambda facts, target: more_in(
               [count_in_region(facts, target["class"], *target[at]) for at in ("first", "second")],
               [region_label(*target[at]) for at in ("first", "second")]),
           phrase=lambda rng, target, more: phrase_compare_places(
               rng, "compare_region_class_counts", target["class"],
               [region_label(*target[at]) for at in ("first", "second")],
               short_region_names(rng, [target["first"], target["second"]]), more)),
    # Whether there is one of a class in a half or a quarter of the plan, where it lies.
    Family(name="exists_in_region", operations=("exist",), frame=("region",), relations=0,
           balance=("class",),
           find_targets=lambda facts: [{"class": kind, "row": row, "column": column}
                                       for kind in VOCABULARY["exists_in_region"]["classes"] for row, column in REGIONS],
           compute_answer=lambda facts, target: count_in_region(
               facts, target["class"], target["row"], target["column"]) > 0,
           phrase=lambda rng, target, exists: phrase_exists(
               rng, "exists_in_region", target["class"],
               {"region": region_name(rng, target["row"], target["column"], plan_name(rng))}, exists)),
    # Whether there is one of a class on a facade of the plan, where it faces.
    Family(name="exists_on_facade", operations=("exist",), frame=("facade",), relations=0,
           balance=("class",),
           find_targets=lambda facts: [{"class": kind, "facade": facade}
                                       for kind in VOCABULARY["exists_on_facade"]["classes"]
                                       for facade in range(len(VOCABULARY["facades"]["sides"]))],
           compute_answer=lambda facts, target: count_on_facade(facts, target["class"], target["facade"]) > 0,
           phrase=lambda rng, target, exists: phrase_exists(
               rng, "exists_on_facade", target["class"],
               {"facade": facade_name(rng, target["facade"], plan_name(rng))}, exists)),
]
