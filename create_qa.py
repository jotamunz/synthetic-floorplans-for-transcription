"""The QA set of a split, in the conversation format of LLaVA and stored as a Hugging Face dataset: per plan
its id, its image (an `Image` feature, the PNG inside the row), its record, one conversation of
`QUESTIONS` questions about the plan, each answered in a sentence, and the same questions again with each
one's family, what answering it takes (its operations, frame and relations, see `qa_families.py`) and
its answer as a value.

The questions are drawn from the families of `qa_families.py`: a family, by its weight in
`captioning_config/qa_sampling.json`, among those the plan can be asked and not asked yet, then one of its
targets, all alike, or for a family that balances its answers, every group of answers alike. Then the
question is kept or skipped by what `balance_qa.py` measured, so the set is balanced first: one whose
wording fixes its answer, such as whether there is a door between the living room and the kitchen, is kept
only now and then; any other of a family listed in `balanced_answers` as often as its answer is rare, so
that the family is balanced across plans too. All of it is
drawn at random from the plan's seed. Only the first question shows the image and the record, by
`<image>` and right after it `<record>`, as LLaVA names its image once. The record's nodes and
relationships come per wall segment, so they tell what the drawing's whole walls do not. The plans are the true ones, those a built transcription dataset holds.

The splits are read and written as `captioning_utils.py` does for every set.

    uv run balance_qa.py --dataset-dir ./synthetic --split train
    uv run create_qa.py --dataset-dir ./synthetic --split val --output-dir ./qa
    uv run create_qa.py --dataset-dir ./synthetic --split train --output-dir ./qa
"""

import random

from datasets import Features, Image as ImageFeature, List, Value

from captioning_utils import IMAGE_TOKEN, RECORD_FEATURE, RECORD_TOKEN, config, parse_args, write_split
from plan_facts import Facts
from qa_families import FAMILIES

#: How many questions a plan's conversation asks; a plan with fewer families it can be asked asks one of each.
QUESTIONS = 20

#: How likely each family is to be picked, against the others the plan can be asked, as `balance_qa.py` sets
#: it; 0 never asks it.
WEIGHTS = config("qa_sampling.json")["family_weights"]
if set(WEIGHTS) != {family.name for family in FAMILIES}:
    raise ValueError(f"qa_sampling.json weighs {sorted(set(WEIGHTS) ^ {family.name for family in FAMILIES})} "
                     "differently from the families of qa_families.py")

#: What `balance_qa.py` measured, for `kept` to keep or skip each question picked: per family the
#: wordings whose answer is fixed, kept only as often as the family's rate in `FIXED_KEEP`, or
#: `fixed_wording.keep` for one not given a rate; and per family balanced across plans, how often its other
#: questions give each answer, kept as often as their answer is rare. Before it is measured, every question
#: is kept.
SAMPLING = config("qa_sampling.json")
FIXED = SAMPLING.get("fixed_wordings", {})
FIXED_KEEP = SAMPLING.get("fixed_keep", {})
SHARES = SAMPLING.get("answer_shares", {})

FEATURES = Features({"id": Value("string"), "image": ImageFeature(), "record": RECORD_FEATURE,
                     "conversations": List({"from": Value("string"), "value": Value("string")}),
                     "questions": List({"family": Value("string"), "operations": List(Value("string")),
                                        "frame": List(Value("string")), "relations": Value("int64"),
                                        "question": Value("string"), "answer_type": Value("string"),
                                        "answer": Value("string")})})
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


def wording(target: dict) -> str:
    """What a target's question names, the same for every target naming the same things whatever their
    words: its fields, such as the classes, the region or the facade, as 'first=living|second=kitchen';
    not the position of a node in the record or the counts a sentence names rooms by, which the question
    does not say."""
    return "|".join(f"{field}={value}" for field, value in sorted(target.items())
                    if field != "node" and not isinstance(value, dict))


def kept(rng: random.Random, family, target: dict, value) -> bool:
    """Whether a picked question is kept. One whose wording fixes its answer (`FIXED`), true but answered
    from the question alone, is kept only as often as its family's rate in `FIXED_KEEP`. Any other of a family balanced
    across plans (`SHARES`), where `balance` can only balance answers within one, is kept as often as the
    family's rarest answer against its own, so that over the set those questions give every answer alike;
    one with an answer not met when measuring is always kept. A family so skipped is asked less often,
    which its weight can make up for."""
    if wording(target) in FIXED.get(family.name, {}):
        return rng.random() < FIXED_KEEP.get(family.name, SAMPLING["fixed_wording"]["keep"])
    shares = SHARES.get(family.name)
    share = shares.get(family.bucket(value)) if shares else None
    return not share or rng.random() < min(shares.values()) / share


def pick(rng: random.Random, facts: Facts) -> list:
    """The plan's questions, each a family, one of its targets and its answer: a family by its weight among
    those the plan can be asked and not asked yet, then a target of it as `pick_target` picks one, kept or
    not as `kept` says. A family is tried once a plan, so one not kept leaves its place to another. A family
    with no targets in the plan, such as the shape of a plan whose shape is not evident, cannot be picked."""
    askable = [(family, targets) for family in FAMILIES if WEIGHTS[family.name] > 0
               and (targets := family.find_targets(facts))]
    picked = []
    while askable and len(picked) < QUESTIONS:
        at = rng.choices(range(len(askable)), weights=[WEIGHTS[family.name] for family, _ in askable])[0]
        family, targets = askable.pop(at)
        target, value = pick_target(rng, facts, family, targets)
        if kept(rng, family, target, value):
            picked.append((family, target, value))
    return picked


def columns(record: dict) -> dict:
    """The plan's conversation, and beside it each question with its family, what answering it takes, and its
    answer as JSON of the form its answer type says (`Family.answer`)."""
    rng = random.Random(record["seed"])
    facts = Facts(record)
    turns, questions = [], []
    for family, target, value in pick(rng, facts):
        # A question that turns its target round gives back its value as asked.
        question, answer, *asked = family.phrase(rng, target, value)
        value = asked[0] if asked else value
        turns += [{"from": "human", "value": f"{IMAGE_TOKEN}\n{RECORD_TOKEN}\n{question}" if not turns else question},
                  {"from": "gpt", "value": answer}]
        questions.append({"family": family.name, "operations": list(family.operations), "frame": list(family.frame),
                          "relations": family.relations_of(target), "question": question,
                          "answer_type": family.answer_type, "answer": family.answer(target, value)})
    return {"conversations": turns, "questions": questions}


def main() -> None:
    write_split(parse_args("The LLaVA QA set of a split.", "qa"), SCHEMA, columns)


if __name__ == "__main__":
    main()
