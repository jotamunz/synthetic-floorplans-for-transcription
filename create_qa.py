"""The QA set of a split, in the conversation format of LLaVA and stored as a Hugging Face dataset: per plan
its id, its image (an `Image` feature, the PNG inside the row), its record, one conversation of
`QUESTIONS` questions about the plan, each answered in a sentence, and the same questions again with each
one's family, what answering it takes (its operations, frame and relations, see `qa_families.py`) and
its answer as a value.

The questions are drawn from the families of `qa_families.py`: a family, by its weight in
`captioning_config/qa_sampling.json`, among those the plan can be asked and not asked yet, then one of its
targets, all alike, or for a family that balances its answers, every group of answers alike. All of it is
drawn at random from the plan's seed. Only the first question shows the image and the record, by
`<image>` and right after it `<record>`, as LLaVA names its image once. The record's nodes and
relationships come per wall segment, so they tell what the drawing's whole walls do not. The plans are the true ones, those a built transcription dataset holds.

The splits are read and written as `captioning_utils.py` does for every set.

    uv run create_qa.py --dataset-dir ./synthetic --split val --output-dir ./qa
    uv run create_qa.py --dataset-dir ./synthetic --split train --output-dir ./qa
"""

import random

from datasets import Features, Image as ImageFeature, List, Value

from captioning_utils import IMAGE_TOKEN, RECORD_FEATURE, RECORD_TOKEN, config, parse_args, write_split
from plan_facts import Facts
from qa_families import FAMILIES

#: How many questions a plan's conversation asks; a plan with fewer families it can be asked asks one of each.
QUESTIONS = 10

#: How likely each family is to be picked, against the others the plan can be asked; 0 never asks it.
WEIGHTS = config("qa_sampling.json")["family_weights"]
if set(WEIGHTS) != {family.name for family in FAMILIES}:
    raise ValueError(f"qa_sampling.json weighs {sorted(set(WEIGHTS) ^ {family.name for family in FAMILIES})} "
                     "differently from the families of qa_families.py")

FEATURES = Features({"id": Value("string"), "image": ImageFeature(), "record": RECORD_FEATURE,
                     "conversations": List({"from": Value("string"), "value": Value("string")}),
                     "questions": List({"family": Value("string"), "operations": List(Value("string")),
                                        "frame": List(Value("string")), "relations": Value("int64"),
                                        "question": Value("string"), "answer": Value("string")})})
SCHEMA = FEATURES.arrow_schema


def pick_target(rng: random.Random, facts: Facts, family, targets: list) -> tuple:
    """One of a family's targets and its answer, every target alike. A family that balances its answers is
    picked from in three steps instead: what it asks about, the fields of its `balance`, every one alike;
    then a group of answers, every group the plan holds for it alike, so that an answer a plan gives once is
    asked as often as one it gives many times; then a target giving it."""
    if family.balance is None:
        target = rng.choice(targets)
        return target, family.compute_answer(facts, target)
    whats = {}
    for target in targets:
        whats.setdefault(tuple(target[field] for field in family.balance), []).append(target)
    groups = {}
    for target in rng.choice(list(whats.values())):
        value = family.compute_answer(facts, target)
        groups.setdefault(family.bucket(value), []).append((target, value))
    return rng.choice(rng.choice(list(groups.values())))


def pick(rng: random.Random, facts: Facts) -> list:
    """The plan's questions, each a family, one of its targets and its answer: a family by its weight among
    those the plan can be asked and not asked yet, then a target of it as `pick_target` picks one. A family
    with no targets in the plan, such as the shape of a plan whose shape is not evident, cannot be picked."""
    askable = [(family, targets) for family in FAMILIES if WEIGHTS[family.name] > 0
               and (targets := family.find_targets(facts))]
    picked = []
    while askable and len(picked) < QUESTIONS:
        at = rng.choices(range(len(askable)), weights=[WEIGHTS[family.name] for family, _ in askable])[0]
        family, targets = askable.pop(at)
        picked.append((family, *pick_target(rng, facts, family, targets)))
    return picked


def columns(record: dict) -> dict:
    """The plan's conversation, and beside it each question with its family, what answering it takes and its
    answer's value."""
    rng = random.Random(record["seed"])
    facts = Facts(record)
    turns, questions = [], []
    for family, target, value in pick(rng, facts):
        question, answer = family.phrase(rng, target, value)
        turns += [{"from": "human", "value": f"{IMAGE_TOKEN}\n{RECORD_TOKEN}\n{question}" if not turns else question},
                  {"from": "gpt", "value": answer}]
        questions.append({"family": family.name, "operations": list(family.operations), "frame": list(family.frame),
                          "relations": family.relations_of(target), "question": question, "answer": str(value)})
    return {"conversations": turns, "questions": questions}


def main() -> None:
    write_split(parse_args("The LLaVA QA set of a split.", "qa"), SCHEMA, columns)


if __name__ == "__main__":
    main()
