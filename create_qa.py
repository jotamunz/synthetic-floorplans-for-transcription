"""The QA set of a split, in the conversation format of LLaVA and stored as a Hugging Face dataset: per plan
its id, its image (an `Image` feature, the PNG inside the row), its record, one conversation of
`QUESTIONS` questions about the plan, each answered in a sentence, and the same questions again with each
one's family, what answering it takes (its operations, frame and relations, see `qa_families.py`) and
its answer as a value.

The questions are drawn from the families of `qa_families.py`, every question a plan can be asked by any
of them, picked at random from the plan's seed. Only the first question shows the image, by `<image>`, as
LLaVA does. The plans are the true ones, those a built transcription dataset holds.

The splits are read and written as `captioning_utils.py` does for every set.

    uv run create_qa.py --dataset-dir ./synthetic --split val --output-dir ./qa
    uv run create_qa.py --dataset-dir ./synthetic --split train --output-dir ./qa
"""

import random

from datasets import Features, Image as ImageFeature, List, Value

from captioning_utils import IMAGE_TOKEN, RECORD_FEATURE, parse_args, write_split
from plan_facts import Facts
from qa_families import FAMILIES

#: How many questions a plan's conversation asks; a plan that can be asked fewer is asked all of them.
QUESTIONS = 5

FEATURES = Features({"id": Value("string"), "image": ImageFeature(), "record": RECORD_FEATURE,
                     "conversations": List({"from": Value("string"), "value": Value("string")}),
                     "questions": List({"family": Value("string"), "operations": List(Value("string")),
                                        "frame": List(Value("string")), "relations": Value("int64"),
                                        "question": Value("string"), "answer": Value("string")})})
SCHEMA = FEATURES.arrow_schema


def columns(record: dict) -> dict:
    """The plan's conversation, and beside it each question with its family, what answering it takes and its
    answer's value."""
    rng = random.Random(record["seed"])
    facts = Facts(record)
    candidates = [(family, target) for family in FAMILIES for target in family.find_targets(facts)]
    turns, questions = [], []
    for family, target in rng.sample(candidates, min(QUESTIONS, len(candidates))):
        value = family.compute_answer(facts, target)
        question, answer = family.phrase(rng, target, value)
        turns += [{"from": "human", "value": f"{IMAGE_TOKEN}\n{question}" if not turns else question},
                  {"from": "gpt", "value": answer}]
        questions.append({"family": family.name, "operations": list(family.operations), "frame": list(family.frame),
                          "relations": family.relations, "question": question, "answer": str(value)})
    return {"conversations": turns, "questions": questions}


def main() -> None:
    write_split(parse_args("The LLaVA QA set of a split.", "qa"), SCHEMA, columns)


if __name__ == "__main__":
    main()
