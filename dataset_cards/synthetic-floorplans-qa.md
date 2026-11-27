---
pretty_name: Synthetic Floor Plans QA
license: cc-by-4.0
language:
  - en
size_categories:
  - 100K<n<1M
task_categories:
  - visual-question-answering
  - image-text-to-text
tags:
  - floor-plans
  - architecture
  - question-answering
  - synthetic
  - llava
configs:
  - config_name: default
    data_files:
      - split: train
        path: data/train-*
      - split: validation
        path: data/val-*
      - split: test
        path: data/test-*
---

# Synthetic Floor Plans QA

Generated floor plan drawings, each with a multi-turn conversation of questions about the plan and their
answers in whole sentences: what it holds, how many, where, and how the counts compare. Beside the
conversation, every question is kept again with its family, what answering it takes and its answer as a
plain value, so that a model's answers can be scored without parsing sentences. The set follows the conversation format of
LLaVA.

The plans are fresh ones from the generator of
[synthetic-floorplans-for-transcription](https://huggingface.co/datasets/benikm91/synthetic-floorplans-for-transcription).
The same plans are captioned as a whole in
[synthetic-floorplans-captioning](https://huggingface.co/datasets/jotamunz/synthetic-floorplans-captioning).

## Intended use

Instruction tuning and evaluation of a vision-language model on floor plans. The questions are asked of
the drawing: the model sees the image only, and every answer can be read from it. The answers are worked
out from the plans' **true records**, so they are ground truth.

The questions are about the plan as a whole, its parts, its kinds of elements and how they stand in one
another, never about single labelled nodes: an element is named by what it is, such as "the entrance" or
"the wall with the entrance", never by a label of its record.

## Usage

```python
from datasets import load_dataset

plans = load_dataset("jotamunz/synthetic-floorplans-qa", split="train")
plans[3]["conversations"]  # ten questions and their answers, in sentences
plans[3]["questions"]      # the same questions, each with its family, tags and answer's value
```

## Data format

| field | type | description |
|---|---|---|
| `id` | string | The plan's seed, padded to 7 digits. |
| `image` | Image | A square grayscale PNG, black on white, drawn from the record, at the size its source was drawn; `metadata.json` gives it. |
| `record` | struct | The plan's whole record, its nodes and relationships, as in its companion sets. |
| `conversations` | list of {`from`, `value`} | Ten questions, each followed by its answer in a sentence. |
| `questions` | list of {`family`, `operations`, `frame`, `relations`, `question`, `answer`} | The same questions, in the same order, each with its family, what answering it takes ([below](#what-a-question-takes)) and its answer's raw value. |

An illustrative row (its words are drawn at random, so a built row reads differently):

```json
{"id": "4004854",
 "image": "<PNG>",
 "record": {"nodes": ["…"], "relationships": ["…"]},
 "conversations": [
   {"from": "human", "value": "<image>\nWhere is the front door of the layout?"},
   {"from": "gpt", "value": "The front door is on the bottom facade and lies in the top left quarter of the layout."},
   {"from": "human", "value": "How many rooms does the floor plan have?"},
   {"from": "gpt", "value": "There are 8 rooms in the floor plan."},
   {"from": "human", "value": "Is there a window on the facade of the plan facing the right?"},
   {"from": "gpt", "value": "Yes, there is a window on the facade of the plan facing the right."}],
 "questions": [
   {"family": "entrance_location", "operations": ["locate"], "frame": ["region", "facade"], "relations": 0, "question": "Where is the front door of the layout?", "answer": "bottom top left"},
   {"family": "count_rooms", "operations": ["count"], "frame": ["plan"], "relations": 0, "question": "How many rooms does the floor plan have?", "answer": "8"},
   {"family": "exists_on_facade", "operations": ["exist"], "frame": ["facade"], "relations": 0, "question": "Is there a window on the facade of the plan facing the right?", "answer": "True"}]}
```

`questions[i]` belongs to the `i`-th question of `conversations`, its `question` the same text without
`<image>`. Its `family` is one of those [below](#question-families), and its `operations`, `frame` and
`relations` are the family's. Its `answer` is the value the sentence was written from: a whole number in digits, `True` or
`False`, or one of the words listed for its family [below](#question-families).

## Conversations

Each plan gets a conversation of 10 questions, each from a different family. A question is picked in two
steps:

1. **A family**, at random by its weight among the families the plan can be asked and has not been asked
   yet. Every family weighs the same, so a family with many targets, such as `exists_in_region`, is asked
   as often as one with a single target, such as `plan_shape`. A family that does not apply to a plan has
   no targets there and is never picked for it, such as the shape of a plan that is neither clearly square
   nor clearly elongated, so no question is ever asked without an answer.
2. **A target** of it, every target alike, except in the families whose answers lean one way within a
   plan, which balance them: `exists_in_region`, `exists_on_facade`, `count_in_region`, `count_on_facade`,
   `count_inside_walls_meeting_facade`, `count_rooms_with_class_on_facade`,
   `compare_class_counts_in_region`, `compare_facade_class_counts` and `compare_region_class_counts`.
   These pick what they ask about first, such as the class, every one alike; then group the answers the
   plan gives to the remaining targets, such as each facade or region, and make every group as likely as
   any other, counts grouped as `0` to `4` and `5+`. So when one facade of a plan has no windows and three
   have some, the facade without is asked as often as the other three together, and the entrance, which
   faces one facade of four, is asked about its own facade half the time.

The picks and all word choices come from a random generator seeded by the plan, so a plan always gets the
same conversation.

`<image>` opens the first question only, followed by a new line, and later questions leave it out, as
LLaVA does. Every answer is a whole sentence, naming what the question asked about the same way the
question did.

## Terms

The questions share a few terms, each with one meaning across the set.

- **Classes.** Walls (outside and inside), doors, windows and the entrance, the plan's one outside door.
  Each is named with synonyms, such as "outside wall", "exterior wall" and "perimeter wall", or "entrance"
  and "front door"; the plan is "floor plan", "layout", "plan" and so on.
- **Walls and wall segments.** A *wall* is a straight wall as the drawing shows it. A *wall segment* is a
  piece of one as the record holds it, ended wherever another wall meets it, so one wall can be several
  segments. Questions about walls count walls; questions about wall segments count segments.
- **Openings in walls.** Every door, window and the entrance stands in one wall segment, as the record's
  `in` relationship says, and so in the wall that segment is a piece of. A wall *has* a window when a
  window stands in any of its segments. Two openings are in the same wall when they stand in the same
  straight wall, even across a place where another wall meets it; a corner or a set-back ends the wall.
- **Rooms.** Every room but the living room is entered through a door of its own, so a plan has one room
  more than it has doors. Balconies are rooms. Which room has which openings is found from the drawing's
  walls: the walls run through their doors and windows, so together they enclose every room, and an
  opening belongs to the rooms on either side of it. A door belongs to two rooms; a window and the
  entrance to one.
- **Direction.** A wall, door or window is horizontal or vertical, the way it runs.
- **Regions: where something lies.** The plan's halves (top, bottom, left, right) and quarters (top left,
  top right, bottom left, bottom right), measured on the box around its outside walls. Around the middle
  lies a central band reaching 10% of the plan's size to each side, along each axis, and a node lies in a
  half only if all of it is past the band. So a door crossing the middle is in neither the left nor the
  right half, and the counts of two opposite halves can add up to less than the plan's count.
- **Facades: where something faces.** A window, the entrance or an outside wall is on the facade it faces,
  the side of the plan where the outside is: top, bottom, left or right. Where a node lies and which way
  it faces are two different facts: an entrance in a facade set back into the plan can lie in the plan's
  top half and face the bottom.
- **Shape.** Measured on the box around the outside walls: *square* when one side is at most 1.1 times
  the other, *wide* or *tall* when it is at least 1.5 times. Plans in between have no evident shape and are
  never asked about it.

## Question families

A family is one kind of question. Its targets are what it can be asked about, such as each class it
counts and each region it counts them in. Every answer below is a raw value as `questions` holds it.

The raw values use fixed words: the facades `top`, `bottom`, `left`, `right`; the halves `top`, `bottom`,
`left`, `right`; the quarters `top left`, `top right`, `bottom left`, `bottom right`; the classes as the
targets name them.

### What a question takes

Instead of one category, every question carries three descriptions of what answering it takes, the same
for every question of a family:

- **operations**, what the answer computes, in order: `exist`, `count`, `compare`, `extreme` (the most or
  the fewest), `locate` or `shape`. Comparisons and extremes count first, so they start with `count`.
- **frame**, the spatial filters the question applies: `plan` for the whole plan, `region` for where
  something lies, `facade` for where it faces and `direction` for which way it runs.
- **relations**, how many relations between entities the answer follows: an opening standing `in` a
  wall, walls `joined` where they meet, or a room's walls and openings. Filtering and counting follow none.

| family | operations | frame | relations |
|---|---|---|---|
| `exists_in_region` | exist | region | 0 |
| `exists_on_facade` | exist | facade | 0 |
| `count_in_plan` | count | plan | 0 |
| `count_by_direction` | count | plan, direction | 0 |
| `count_in_region` | count | region | 0 |
| `count_on_facade` | count | facade | 0 |
| `count_rooms` | count | plan | 0 |
| `compare_class_counts` | count, compare | plan | 0 |
| `compare_class_counts_in_region` | count, compare | region | 0 |
| `compare_class_counts_difference` | count, compare | plan | 0 |
| `compare_direction_counts` | count, compare | plan, direction | 0 |
| `compare_facade_class_counts` | count, compare | facade | 0 |
| `compare_region_class_counts` | count, compare | region | 0 |
| `most_on_facade`, `fewest_on_facade` | count, extreme | facade | 0 |
| `most_in_region`, `fewest_in_region` | count, extreme | region | 0 |
| `most_in_region_by_direction`, `fewest_in_region_by_direction` | count, extreme | region, direction | 0 |
| `entrance_location` | locate | region, facade | 0 |
| `plan_shape` | shape | plan | 0 |
| `count_outline_corners` | count | plan | 1 |
| `count_inside_walls_meeting_facade` | count | facade | 1 |
| `count_wall_with_class` | count | plan | 1 |
| `count_room_with_class` | count | plan | 1 |
| `count_rooms_with_class_on_facade` | count | facade | 1 |
| `entrance_wall_has_class` | exist | plan | 2 |
| `room_class_count` | count | plan | 2 |

A question following relations takes more than reading each element on its own: "How many walls have
windows?" follows each window to the wall it stands in, one relation, and "Is there a window in the same
wall as the front door?" follows the entrance to its wall and that wall to its windows, two.

### Existence and counting

| family | asks | targets | raw answers |
|---|---|---|---|
| `exists_in_region` | Is there a window in the top half of the plan? | door, window, entrance × 4 halves and 4 quarters | `True`, `False` |
| `exists_on_facade` | Does the left facade of the layout have a window? | window, entrance × 4 facades | `True`, `False` |
| `count_in_plan` | How many interior walls does the layout have? | outside wall, inside wall, outside wall segment, inside wall segment, door, window | a whole number, `0` or more |
| `count_by_direction` | How many vertical doors are there in the plan? | the same six × horizontal, vertical | a whole number, `0` or more |
| `count_in_region` | How many doors are there in the bottom left quarter of the floor plan? | door, window × 4 halves and 4 quarters | a whole number, `0` or more |
| `count_on_facade` | How many windows does the top facade of the plan have? | window × 4 facades | a whole number, `0` or more |
| `count_rooms` | How many rooms are there in the layout? | the plan | a whole number, `1` or more |

### Comparisons and extremes

| family | asks | targets | raw answers |
|---|---|---|---|
| `compare_class_counts` | Are there more windows or doors in the plan? | window–door, inside wall–outside wall, window–outside wall, door–inside wall | the class there are more of, `window`, `door`, `inside wall` or `outside wall`; `same` |
| `compare_class_counts_in_region` | Are there more windows or doors in the top left quarter of the plan? | window–door × 4 halves and 4 quarters | `window`, `door`, `same` |
| `compare_class_counts_difference` | How many more windows than doors does the plan have? | the same four pairs as `compare_class_counts`, each asked both ways round | a whole number, the first class's count less the second's: positive when there are more, negative when fewer, `0` when as many |
| `compare_direction_counts` | Are there more horizontal or vertical doors in the plan? | outside wall, inside wall, door, window | `horizontal`, `vertical`, `same` |
| `compare_facade_class_counts` | Are there more windows on the left facade or on the top facade of the plan? | window × the 6 pairs of facades | the facade with more, one of the two asked; `same` |
| `compare_region_class_counts` | Are there more doors in the top half or in the bottom half of the plan? | door, window × top–bottom, left–right and the 6 pairs of quarters | the region with more, one of the two asked; `same` |
| `most_on_facade` | Which facade of the plan has the most windows? | window | the facade with the most; several, joined by `, ` in the order top, bottom, left, right, when they share it (`top, left`); `none` when no facade has any |
| `fewest_on_facade` | Which facade of the plan has the fewest windows? | window | the facade with the fewest; several, joined by `, ` as above, when they share it; `none` when no facade has any |
| `most_in_region` | Which quarter of the plan has the most doors? | door, window; quarters only, as halves overlap | the quarter with the most; several, joined by `, ` in the order top left, top right, bottom left, bottom right, when they share it; `none` when no quarter has any |
| `fewest_in_region` | Which quarter of the plan has the fewest doors? | door, window | the quarter with the fewest; several, joined by `, ` as above, when they share it; `none` when no quarter has any |
| `most_in_region_by_direction` | Which quarter of the plan has the most vertical windows? | door, window × horizontal, vertical | as `most_in_region` |
| `fewest_in_region_by_direction` | Which quarter of the plan has the fewest horizontal doors? | door, window × horizontal, vertical | as `fewest_in_region` |

The two places of a comparison, and the two classes of `compare_class_counts`, are asked about in either
order; the raw answer names the one with more whatever the order. When every place shares the most or the
fewest, the raw answer lists all four and the sentence says that every facade or quarter has the same
number. A fewest answer can be a place with none, so long as another place has some; when no place has
any, most and fewest both answer `none`.

The comparisons and extremes above that count in halves or quarters are not asked when every place they count has none of the class only because what the plan has of it lies in
the central band beside those places: the drawing would show it there while the answer says there is none.
So `none`, and `same` for two places with none, mean that the plan has none of the class there or nearby,
not even in the band. The existence and counting questions about regions are asked as they are.

### Location and shape

| family | asks | targets | raw answers |
|---|---|---|---|
| `entrance_location` | Where is the front door of the layout? | the entrance, in a plan with exactly one | the facade it faces, then the region it lies in, separated by a space: `bottom top left`, `left left`, `top middle`. The region is a quarter, a half when it lies clearly on one axis only, or `middle` when it lies on neither |
| `plan_shape` | What shape is the layout? | the plan, when its shape is evident | `square`, `wide`, `tall` |

`entrance_location` gives both facts on purpose: "The front door is on the bottom facade and lies in the
top left quarter of the layout." The facade is always the raw answer's first word.

### Following relations

| family | asks | targets | raw answers |
|---|---|---|---|
| `count_outline_corners` | How many corners does the outline of the plan have? | the plan | a whole number, `4` or more |
| `count_inside_walls_meeting_facade` | How many interior walls meet the left facade of the plan? | 4 facades | a whole number, `0` or more |
| `count_wall_with_class` | How many exterior walls have windows? / How many partition wall segments do not have any doors? | outside wall, outside wall segment × window; inside wall, inside wall segment × door; each × with, without | a whole number, `0` or more |
| `count_room_with_class` | How many rooms have at least one window? / How many rooms are without windows? | window × with, without | a whole number, `0` or more |
| `count_rooms_with_class_on_facade` | How many rooms have at least one window on the left facade of the plan? | window × 4 facades | a whole number, `0` or more |
| `entrance_wall_has_class` | Is there a window in the same wall as the front door? | window, in a plan with exactly one entrance | `True`, `False` |
| `room_class_count` | How many doors does the room with the front door have? | the room the entrance opens into × door, window; in a plan with exactly one entrance | a whole number, `0` or more |

- An outline's corners are where it turns, outwards or inwards, so a set-back adds corners; where an
  inside wall meets a facade is not a corner.
- An inside wall meets a facade when one of its ends runs into an outside wall facing that way, as the
  record's `joined` relationship says; a wall meeting two facades counts for both.
- `count_wall_with_class` counts walls or wall segments, as its target says, and `count_room_with_class`
  rooms; for a target *without*, they count those that have none of the class. Of one class, those with
  and those without add up to all of that kind. Having one is said several ways, such as "have windows",
  "have at least one window" and "have one or more windows", and not having one as "have no windows",
  "do not have any windows" and "are without windows".
- `count_rooms_with_class_on_facade` counts the rooms with at least one window facing the asked way; a
  corner room with windows on two facades counts for both.
- `entrance_wall_has_class` asks about the whole wall, as the drawing shows it.
- `room_class_count` names its room by the entrance it opens into, and counts the openings in that room's
  walls: a door between it and another room counts, the entrance itself does not.

## Statistics

To be added: how often each family, operation, frame and number of relations is asked, and how its raw
answers are distributed. A build counts them in its `metadata.json`.

## Splits

| split | plans | seeds | files |
|---|---|---|---|
| train | 200,000 | 3,000,000 – 3,199,999 | `data/train-0000k-of-00004.parquet` |
| validation | 5,000 | 4,000,000 – 4,004,999 | `data/val-00000-of-00001.parquet` |
| test | 5,000 | 5,000,000 – 5,004,999 | `data/test-00000-of-00001.parquet` |

A plan's `id` is its seed. The seeds are apart from those of
[synthetic-floorplans-for-transcription](https://huggingface.co/datasets/benikm91/synthetic-floorplans-for-transcription),
so a model trained on that dataset has not seen these plans.

## Limitations

- Answers are balanced only within a plan, among the targets a family asks about there. A family with a
  single target per class, such as `count_in_plan` or `plan_shape`, is not balanced at all, and an answer
  rare across plans stays rare.
- Regions are coarse, and a node near the middle of the plan is in no half or quarter on that axis.
- Rooms are counted from doors, which holds for every generated plan but not for plans in general.
- The plans are generated, and all their walls are horizontal or vertical.

## Regenerating

The set is built with the `instruction-tuning` branch of
[synthetic-floorplans-for-transcription](https://github.com/jotamunz/synthetic-floorplans-for-transcription/tree/instruction-tuning):
the plans from their seeds and drawn, then the conversations. A seed always gives the same plan. The
families are in `qa_families.py`, the facts they are worked out from in `plan_facts.py`, and their words
in `captioning_config/qa_vocabulary.json`.

```bash
uv run create_synthetic_records.py --output-dir ./plans --split val --first-seed 4000000 --count 5000
uv run create_synthetic_records.py --output-dir ./plans --split test --first-seed 5000000 --count 5000
for part in 0 1 2 3; do
    uv run create_synthetic_records.py --output-dir ./plans --split "train-0$part" --first-seed $((3000000 + part * 50000)) --count 50000
done
for split in val test train-00 train-01 train-02 train-03; do
    uv run draw_records.py --dataset-dir ./plans --split "$split"
done
./build_qa.sh ./plans ./qa
```

## License

CC BY 4.0, as synthetic-floorplans-for-transcription.
