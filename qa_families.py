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
from typing import Any, Callable

from captioning_utils import config
from plan_facts import Entity, Facts

#: Per family, its questions, the sentences of its answers and what it asks about; and what the plan is called.
VOCABULARY = config("qa_vocabulary.json")

#: What each kind is called, under its name in `Facts.counts`: a class as the image captioning set calls it,
#: a wall as the drawing shows it, and a wall segment as the entity captioning sets call the record's
#: pieces. Its singular and plural names are in the same order, so that a name can be taken in both.
CLASSES = {**config("vocabulary.json")["classes"],
           **{f"{kind} segment": names for kind, names in config("entity_vocabulary.json")["classes"].items()}}


@dataclass(frozen=True)
class Family:
    """A kind of question, as three functions.

    `find_targets` lists every target a plan can be asked about, `compute_answer` works out the answer for
    one as a value, and `phrase` puts question and answer in words, the answer as a whole sentence. The
    value's type is the family's own, a number for one that counts, so that its two other functions agree
    on it between themselves."""
    name: str
    category: str
    find_targets: Callable[[Facts], list]
    compute_answer: Callable[[Facts, dict], Any]
    phrase: Callable[[random.Random, dict, Any], tuple]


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


def phrase_exists(rng: random.Random, family: str, kind: str, where: dict, exists: bool) -> tuple:
    """A yes or no question of whether there is one of a class somewhere, and its answer, both naming the
    class and the place the same; `where` fills the place in the family's sentences."""
    words = VOCABULARY[family]
    singular, plural = class_name(rng, kind)
    names = {"singular": singular, "plural": plural, "a_singular": with_article(singular), **where}
    question = rng.choice(words["questions"]).format(**names)
    return question, words["answers"]["yes" if exists else "no"].format(**names)


def phrase_count_in_plan(rng: random.Random, target: dict, count: int) -> tuple:
    """'How many windows does the layout have?' 'There are 6 windows in the layout.'"""
    words = VOCABULARY["count_in_plan"]
    singular, plural = class_name(rng, target["class"])
    plan = rng.choice(VOCABULARY["plans"])
    question = rng.choice(words["questions"]).format(plural=plural, plan=plan)
    form = "none" if count == 0 else "one" if count == 1 else "many"
    return question, words["answers"][form].format(singular=singular, plural=plural, count=count, plan=plan)


#: Every family, in no order that matters.
FAMILIES = [
    # How many of a class the whole plan has: walls as the drawing shows them, or wall segments as the
    # record holds them.
    Family(name="count_in_plan", category="counting",
           find_targets=lambda facts: [{"class": kind} for kind in VOCABULARY["count_in_plan"]["classes"]],
           compute_answer=lambda facts, target: facts.counts[target["class"]],
           phrase=phrase_count_in_plan),
    # Whether there is one of a class in a half or a quarter of the plan, where it lies.
    Family(name="exists_in_region", category="existence",
           find_targets=lambda facts: [{"class": kind, "row": row, "column": column}
                                       for kind in VOCABULARY["exists_in_region"]["classes"] for row, column in REGIONS],
           compute_answer=lambda facts, target: any(
               entity.kind == target["class"] and in_region(entity, target["row"], target["column"])
               for entity in facts.entities),
           phrase=lambda rng, target, exists: phrase_exists(
               rng, "exists_in_region", target["class"],
               {"region": region_name(rng, target["row"], target["column"], rng.choice(VOCABULARY["plans"]))}, exists)),
    # Whether there is one of a class on a facade of the plan, where it faces.
    Family(name="exists_on_facade", category="existence",
           find_targets=lambda facts: [{"class": kind, "facade": facade}
                                       for kind in VOCABULARY["exists_on_facade"]["classes"]
                                       for facade in range(len(VOCABULARY["facades"]["sides"]))],
           compute_answer=lambda facts, target: any(
               node["class"] == target["class"] and facade == target["facade"]
               for node, facade in zip(facts.record["nodes"], facts.facades)),
           phrase=lambda rng, target, exists: phrase_exists(
               rng, "exists_on_facade", target["class"],
               {"facade": facade_name(rng, target["facade"], rng.choice(VOCABULARY["plans"]))}, exists)),
]
