"""Balances the QA set: measures how the QA families' answers fall on a split's records, and writes to
`captioning_config/qa_sampling.json` what `create_qa.py` needs to keep or skip each question it picks and
to pick each family as often as any other:

- `fixed_wordings`: per family, the wordings whose answer is fixed, those of the targets naming the same
  things (`create_qa.wording`) that give one answer in at least `fixed_wording.share` of the plans asked,
  once asked at least `fixed_wording.min_asked` times, with that share. Their answer follows from what the
  question names, such as a door between the living room and the kitchen, which every plan has. They stay
  true, so they are kept, but seldom.
- `fixed_keep`: per family with fixed wordings, how often a question of them is kept: `fixed_wording.keep`
  at most, and less where the family's questions are mostly fixed, so that among the questions of the
  family the set holds, at most `fixed_wording.max_share` are fixed.
- `answer_shares`: per family listed in `balanced_answers`, the share of each answer group
  (`Family.bucket`) among its questions whose wording is not fixed, for those to be kept as often as their
  answer is rare, so that over the set they give every answer alike.
- `family_weights`: per family, one over the share of its questions kept, so that a family whose questions
  are often skipped is picked as much more often, and asked about as often as one none of whose are; a
  family weighed 0, never asked, stays so. As a family is asked at most once a plan, a weight can at most
  about double how often it is asked, and a family whose questions are mostly skipped stays rarer.

A family is measured as it is asked: every family a plan can be asked is asked once, its target picked as
`create_qa.pick_target` picks one. Which other families a conversation asks, and how many questions it
has, do not change a family's answers, so neither the weights nor `create_qa.QUESTIONS` make the
measurement stale; what a family asks about does, so the set is balanced again whenever a family's targets,
`balanced_answers` or `fixed_wording` change. Only the labels are read, not the images. Balanced on the
training split, it serves every split alike.

    uv run balance_qa.py --dataset-dir ./synthetic --split train
"""

import argparse
import json
import multiprocessing
import random
from collections import Counter, defaultdict
from pathlib import Path

from captioning_utils import as_predicted, parts
from create_qa import pick_target, wording
from plan_facts import Facts
from qa_families import FAMILIES

#: The sampling config the balance is written into, beside what it is worked out by.
SAMPLING = Path(__file__).parent / "captioning_config" / "qa_sampling.json"


def read_sampling() -> dict:
    return json.loads(SAMPLING.read_text(encoding="utf-8"))


def lines(dataset_dir: Path, split: str):
    """Every record of the split as a line of JSON, part after part."""
    return (line for part in parts(dataset_dir, split)
            for line in open(dataset_dir / f"{part}_labels.jsonl", encoding="utf-8"))


def answers(line: str) -> list:
    """Every family a plan can be asked, each asked once, as its name, the wording of the target picked and
    its answer group."""
    record = as_predicted(json.loads(line))
    rng, facts = random.Random(record["seed"]), Facts(record)
    found = []
    for family in FAMILIES:
        if targets := family.find_targets(facts):
            target, value = pick_target(rng, facts, family, targets)
            found.append((family.name, wording(target), family.bucket(value)))
    return found


def fixed_wordings(found: dict, share: float, min_asked: int) -> dict:
    """Per family, in the order of `FAMILIES`, its wordings whose most common answer is at least `share` of
    the times asked, asked at least `min_asked` times, with that share."""
    fixed = {}
    for family in FAMILIES:
        wordings = {}
        for said, groups in found[family.name].items():
            asked = sum(groups.values())
            top = groups.most_common(1)[0][1] / asked
            if asked >= min_asked and top >= share:
                wordings[said] = round(top, 4)
        if wordings:
            fixed[family.name] = dict(sorted(wordings.items()))
    return fixed


def answer_shares(found: dict, balanced: list, fixed: dict) -> dict:
    """Per balanced family, in the order of `FAMILIES`, the share of each answer group among its questions
    whose wording is not fixed, the most common first."""
    shares = {}
    for family in FAMILIES:
        if family.name not in balanced:
            continue
        groups = Counter()
        for said, counts in found[family.name].items():
            if said not in fixed.get(family.name, {}):
                groups.update(counts)
        if groups:
            asked = sum(groups.values())
            shares[family.name] = {answer: round(count / asked, 4) for answer, count in groups.most_common()}
    return shares


def fixed_share(found: dict, name: str, fixed: dict) -> float:
    """The share of a family's questions whose wording is fixed; 0 for a family never asked."""
    asked = sum(sum(groups.values()) for groups in found[name].values())
    return sum(sum(found[name][said].values()) for said in fixed.get(name, {})) / asked if asked else 0


def other_kept(name: str, shares: dict) -> float:
    """How often a family's questions whose wording is not fixed are kept: as the answer balancing keeps
    them, each answer group as often as the rarest one against its own, so the number of groups times the
    rarest one's share; all of them for a family not balanced."""
    return len(shares[name]) * min(shares[name].values()) if name in shares else 1


def fixed_keep(found: dict, fixed: dict, shares: dict, keep: float, max_share: float) -> dict:
    """Per family with fixed wordings, how often a question of them is kept: `keep`, or less where that
    would leave more than `max_share` of the family's kept questions fixed. With a share `fixed` of its
    questions fixed and the others kept `other` of the time (`other_kept`), a rate `q` leaves
    `fixed q / (fixed q + (1 - fixed) other)` of the kept questions fixed; at most `max_share` when `q` is
    at most `max_share / (1 - max_share) * (1 - fixed) * other / fixed`."""
    rates = {}
    for name in fixed:
        share = fixed_share(found, name, fixed)
        # A family whose questions are all fixed has none to leave room for, and keeps them at `keep`.
        cap = max_share / (1 - max_share) * (1 - share) * other_kept(name, shares) / share if share < 1 else keep
        rates[name] = round(min(keep, cap), 4)
    return rates


def family_weights(found: dict, fixed: dict, shares: dict, rates: dict, weights: dict) -> dict:
    """Per family, in the order of `FAMILIES`, one over the share of its questions kept: those fixed at its
    rate in `rates`, the others as `other_kept` keeps them. A family weighed 0 in `weights` stays 0."""
    found_weights = {}
    for family in FAMILIES:
        share = fixed_share(found, family.name, fixed)
        kept = share * rates.get(family.name, 0) + (1 - share) * other_kept(family.name, shares)
        found_weights[family.name] = 0 if weights.get(family.name) == 0 else round(1 / kept, 2)
    return found_weights


def main() -> None:
    parser = argparse.ArgumentParser(description="Balance the QA set: measure how its families' answers fall and set their weights.")
    parser.add_argument("--dataset-dir", type=Path, default=Path("synthetic"))
    parser.add_argument("--split", default="train", help="A split, or the name its parts share: train for train-00 ….")
    parser.add_argument("--workers", type=int, default=max(1, multiprocessing.cpu_count() - 1))
    args = parser.parse_args()
    sampling = read_sampling()
    balanced, rule = sampling.get("balanced_answers", []), sampling["fixed_wording"]
    unknown = set(balanced) - {family.name for family in FAMILIES}
    if unknown:
        raise ValueError(f"balanced_answers lists {sorted(unknown)}, which are not families of qa_families.py")

    # Per family and wording, how often each answer group is given.
    found = defaultdict(lambda: defaultdict(Counter))
    plans = 0
    with multiprocessing.Pool(args.workers) as pool:
        for plan in pool.imap(answers, lines(args.dataset_dir, args.split), chunksize=64):
            plans += 1
            for name, said, answer in plan:
                found[name][said][answer] += 1
    fixed = fixed_wordings(found, rule["share"], rule["min_asked"])
    shares = answer_shares(found, balanced, fixed)
    rates = fixed_keep(found, fixed, shares, rule["keep"], rule["max_share"])
    weights = family_weights(found, fixed, shares, rates, sampling["family_weights"])

    sampling = read_sampling()
    sampling["family_weights"] = weights
    sampling["fixed_wordings"] = fixed
    sampling["fixed_keep"] = rates
    sampling["answer_shares"] = shares
    SAMPLING.write_text(json.dumps(sampling, indent=2) + "\n", encoding="utf-8")
    print(f"Balanced the QA set on {plans} plans of {args.split} into {SAMPLING.name}.")


if __name__ == "__main__":
    main()
