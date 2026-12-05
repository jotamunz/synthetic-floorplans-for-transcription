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
   {"from": "human", "value": "<image>\n<record>\nWhere is the front door of the layout?"},
   {"from": "gpt", "value": "The front door is on the bottom facade and lies in the top left quarter of the layout."},
   {"from": "human", "value": "How many rooms does the floor plan have?"},
   {"from": "gpt", "value": "There are 8 rooms in the floor plan."},
   {"from": "human", "value": "How many windows does the right facade of the plan have?"},
   {"from": "gpt", "value": "There are 2 windows on the right facade of the plan."}],
 "questions": [
   {"family": "entrance_location", "operations": ["locate"], "frame": ["region", "facade"], "relations": 0, "question": "Where is the front door of the layout?", "answer": "bottom top left"},
   {"family": "count_total_rooms", "operations": ["count"], "frame": ["plan"], "relations": 0, "question": "How many rooms does the floor plan have?", "answer": "8"},
   {"family": "count_windows_on_facade", "operations": ["count"], "frame": ["facade"], "relations": 0, "question": "How many windows does the right facade of the plan have?", "answer": "2"}]}
```

`questions[i]` belongs to the `i`-th question of `conversations`, its `question` the same text without
`<image>` and `<record>`. Its `family` is one of those [below](#question-families), and its `operations`, `frame` and
`relations` are the family's. Its `answer` is the value the sentence was written from: a whole number in digits, `True` or
`False`, or one of the words listed for its family [below](#question-families).

## Conversations

Each plan gets a conversation of 10 questions, each from a different family. A question is picked in two
steps:

1. **A family**, at random by its weight among the families the plan can be asked and has not been asked
   yet. Every family weighs the same, so a family with many targets, such as `exists_furniture_in_region`, is asked
   as often as one with a single target, such as `count_total_rooms`. A family that does not apply to a plan has
   no targets there and is never picked for it, such as the location of the entrance in a plan without
   exactly one, so no question is ever asked without an answer.
2. **A target** of it, every target alike, except in the families whose answers lean one way within a
   plan, which balance them: `exists_room_in_region`, `exists_furniture_in_region`,
   `count_openings_in_region`, `count_rooms_in_region`, `count_furniture_in_region`, `count_windows_on_facade`,
   `count_inside_walls_meeting_facade`,
   `compare_openings_in_region`, `compare_windows_between_facades` and `compare_openings_between_regions`.
   These pick what they ask about first, such as the class, every one alike; then group the answers the
   plan gives to the remaining targets, such as each facade or region, and make every group as likely as
   any other, counts grouped as `0` to `4` and `5+`. So when one facade of a plan has no windows and three
   have some, the facade without is asked as often as the other three together, and the entrance, which
   faces one facade of four, is asked about its own facade half the time.

The picks and all word choices come from a random generator seeded by the plan, so a plan always gets the
same conversation.

`<image>` and then `<record>` open the first question only, each followed by a new line, and later
questions leave them out, as LLaVA does with its image. The training code puts the image's features in
place of `<image>` and the record's embeddings in place of `<record>`. The record holds its walls per
segment, so it tells what the drawing's whole walls do not, such as how many wall segments there are. Every answer is a whole sentence, naming what the question asked about the same way the
question did.

## Terms

The questions share a few terms, each with one meaning across the set.

- **Classes**, in five groups, each listed once in the vocabulary's `classes`, so that every family asks
  about the same classes by the same names.
  - **Walls:** outside and inside walls, as the drawing shows them, and outside and inside wall segments,
    as the record holds them.
  - **Openings:** doors and windows.
  - **Structures:** the walls and the openings together.
  - **Rooms:** living room, kitchen, bedroom, bathroom, storage room and balcony, the record's room nodes.
  - **Furniture:** the 21 classes of the record's furniture nodes, from bed and sofa to sink and plant.

  The **entrance**, the plan's one outside door, belongs to no group: only the families about it,
  `entrance_location` and `exists_windows_in_entrance_wall`, ask about it. A family asks about a
  whole group unless the tables below say it leaves some classes out. Each class is named with synonyms, such as "outside wall", "exterior wall" and "perimeter wall", or "entrance"
  and "front door"; the plan is "floor plan", "layout", "plan" and so on.
- **Walls and wall segments.** A *wall* is a straight wall as the drawing shows it. A *wall segment* is a
  piece of one as the record holds it, ended wherever another wall meets it, so one wall can be several
  segments. Questions about walls count walls; questions about wall segments count segments.
- **Openings in walls.** Every door, window and the entrance stands in one wall segment, as the record's
  `in` relationship says, and so in the wall that segment is a piece of. A wall *has* a window when a
  window stands in any of its segments. Two openings are in the same wall when they stand in the same
  straight wall, even across a place where another wall meets it; a corner or a set-back ends the wall.
- **Rooms.** The record holds every room as a node with its type: living room, kitchen, bedroom,
  bathroom, storage room or balcony. **A balcony is never a room**: every question about rooms leaves
  balconies out, as an apartment's rooms are counted and as the captions count them. Questions about the
  kinds of room, such as how many balconies a plan has, still ask about balconies by name. A plan with two
  bedrooms, a living room, a kitchen, a bathroom and a balcony has five rooms. Which room has which
  openings is read from the record's `borders` relationship, which links every door, window and the
  entrance to the rooms on either side of it: a door borders two rooms, a window and the entrance one.
- **Direction.** A wall, door or window is horizontal or vertical, the way it runs.
- **Regions: where something lies.** The plan's halves (top, bottom, left, right) and quarters (top left,
  top right, bottom left, bottom right), measured on the box around its outside walls. Around the middle
  lies a central band reaching 10% of the plan's size to each side, along each axis, and a node lies in a
  half only if all of it is past the band. So a door crossing the middle is in neither the left nor the
  right half, and the counts of two opposite halves can add up to less than the plan's count. A piece of furniture lies
  where its whole box does, as any node; a room, which has no points, where the middle of the box around
  the walls and openings it borders does.
- **Facades: where something faces.** A window, the entrance or an outside wall is on the facade it faces,
  the side of the plan where the outside is: top, bottom, left or right. Where a node lies and which way
  it faces are two different facts: an entrance in a facade set back into the plan can lie in the plan's
  top half and face the bottom.

## Question families

A family is one kind of question. Its targets are what it can be asked about, such as each class it
counts and each region it counts them in. Every answer below is a raw value as `questions` holds it.

The raw values use fixed words: the facades `top`, `bottom`, `left`, `right`; the halves `top`, `bottom`,
`left`, `right`; the quarters `top left`, `top right`, `bottom left`, `bottom right`; the classes as the
targets name them.

### What a question takes

Instead of one category, every question carries three descriptions of what answering it takes, the same
for every question of a family:

- **operations**, what the answer computes, in order: `exist`, `count`, `compare`, `extreme` (the most)
  or `locate`. Comparisons and extremes count first, so they start with `count`.
- **frame**, the spatial filters the question applies: `plan` for the whole plan, `region` for where
  something lies, `facade` for where it faces and `direction` for which way it runs.
- **relations**, how many relations between entities the answer follows: an opening standing `in` a
  wall, walls `joined` where they meet, or a room's walls and openings. Filtering and counting follow none.

| family | operations | frame | relations |
|---|---|---|---|
| `exists_room_in_region`, `exists_furniture_in_region` | exist | region | 0 |
| `count_structures_in_plan`, `count_rooms_in_plan`, `count_furniture_in_plan` | count | plan | 0 |
| `count_structures_by_direction` | count | plan, direction | 0 |
| `count_openings_in_region`, `count_rooms_in_region`, `count_furniture_in_region` | count | region | 0 |
| `count_windows_on_facade` | count | facade | 0 |
| `count_total_rooms` | count | plan | 0 |
| `compare_openings_in_plan` | count, compare | plan | 0 |
| `compare_openings_in_region` | count, compare | region | 0 |
| `difference_openings_in_plan` | count, compare | plan | 0 |
| `compare_structures_by_direction` | count, compare | plan, direction | 0 |
| `compare_windows_between_facades` | count, compare | facade | 0 |
| `compare_openings_between_regions` | count, compare | region | 0 |
| `most_windows_on_facade` | count, extreme | facade | 0 |
| `most_opening_in_region` | count, extreme | region | 0 |
| `entrance_location` | locate | region, facade | 0 |
| `count_outline_corners` | count | plan | 1 |
| `count_inside_walls_meeting_facade` | count | facade | 1 |
| `count_walls_with_openings` | count | plan | 1 |
| `count_total_rooms_with_windows` | count | plan | 1 |
| `exists_windows_in_entrance_wall` | exist | plan | 2 |
| `count_windows_in_room` | count | plan | 1 |

A question following relations takes more than reading each element on its own: "How many walls have
windows?" follows each window to the wall it stands in, one relation, and "Is there a window in the same
wall as the front door?" follows the entrance to its wall and that wall to its windows, two.

### Existence and counting

| family | asks | targets | raw answers |
|---|---|---|---|
| `exists_room_in_region` | Is there a bathroom in the top half of the plan? | the 6 kinds of room × 4 halves and 4 quarters | `True`, `False` |
| `exists_furniture_in_region` | Is there a bathtub in the top left quarter of the layout? | the 21 classes of furniture × 4 halves and 4 quarters | `True`, `False` |
| `count_structures_in_plan` | How many interior walls does the layout have? | the structures: outside wall, inside wall, outside wall segment, inside wall segment, door, window | a whole number, `0` or more |
| `count_rooms_in_plan` | How many bedrooms are there in the plan? | the 6 kinds of room, balconies among them | a whole number, `0` or more |
| `count_furniture_in_plan` | How many beds does the layout have? | the 21 classes of furniture | a whole number, `0` or more |
| `count_structures_by_direction` | How many vertical doors are there in the plan? | the structures × horizontal, vertical | a whole number, `0` or more |
| `count_openings_in_region` | How many doors are there in the bottom left quarter of the floor plan? | door, window × 4 halves and 4 quarters | a whole number, `0` or more |
| `count_rooms_in_region` | How many bedrooms are there in the right half of the plan? | the 6 kinds of room × 4 halves and 4 quarters | a whole number, `0` or more |
| `count_furniture_in_region` | How many plants are there in the top half of the layout? | the 21 classes of furniture × 4 halves and 4 quarters | a whole number, `0` or more |
| `count_windows_on_facade` | How many windows does the top facade of the plan have? | window × 4 facades | a whole number, `0` or more |
| `count_total_rooms` | How many rooms are there in the layout? | the plan | a whole number, `1` or more: the record's rooms, balconies left out |

### Comparisons and extremes

| family | asks | targets | raw answers |
|---|---|---|---|
| `compare_openings_in_plan` | Are there more windows or doors in the plan? | window–door | `window`, `door`, `same` |
| `compare_openings_in_region` | Are there more windows or doors in the top left quarter of the plan? | window–door × 4 halves and 4 quarters | `window`, `door`, `same` |
| `difference_openings_in_plan` | How many more windows than doors does the plan have? | window–door, asked both ways round | a whole number, the first class's count less the second's: positive when there are more, negative when fewer, `0` when as many |
| `compare_structures_by_direction` | Are there more horizontal or vertical doors in the plan? | the structures but outside walls: inside wall, outside wall segment, inside wall segment, door, window | `horizontal`, `vertical`, `same` |
| `compare_windows_between_facades` | Are there more windows on the left facade or on the top facade of the plan? | window × the 6 pairs of facades | the facade with more, one of the two asked; `same` |
| `compare_openings_between_regions` | Are there more doors in the top half or in the bottom half of the plan? | door, window × top–bottom, left–right and the 6 pairs of quarters | the region with more, one of the two asked; `same` |
| `most_windows_on_facade` | Which facade of the plan has the most windows? | window | the facade with the most; several, joined by `, ` in the order top, bottom, left, right, when they share it (`top, left`); `none` when no facade has any |
| `most_opening_in_region` | Which quarter of the plan has the most doors? | door, window; quarters only, as halves overlap | the quarter with the most; several, joined by `, ` in the order top left, top right, bottom left, bottom right, when they share it; `none` when no quarter has any |

The two places of a comparison, and the two classes of `compare_openings_in_plan`, are asked about in either
order; the raw answer names the one with more whatever the order. When every place shares the most, the raw
answer lists all four and the sentence says that every facade or quarter has the same number; when no
place has any, the answer is `none`.

The comparisons and extremes above that count in halves or quarters are not asked when every place they count has none of the class only because what the plan has of it lies in
the central band beside those places: the drawing would show it there while the answer says there is none.
So `none`, and `same` for two places with none, mean that the plan has none of the class there or nearby,
not even in the band. The existence and counting questions about regions are asked as they are.

### Location

| family | asks | targets | raw answers |
|---|---|---|---|
| `entrance_location` | Where is the front door of the layout? | the entrance, in a plan with exactly one | the facade it faces, then the region it lies in, separated by a space: `bottom top left`, `left left`, `top middle`. The region is a quarter, a half when it lies clearly on one axis only, or `middle` when it lies on neither |

`entrance_location` gives both facts on purpose: "The front door is on the bottom facade and lies in the
top left quarter of the layout." The facade is always the raw answer's first word.

### Following relations

| family | asks | targets | raw answers |
|---|---|---|---|
| `count_outline_corners` | How many corners does the outline of the plan have? | the plan | a whole number, `4` or more |
| `count_inside_walls_meeting_facade` | How many interior walls meet the left facade of the plan? | 4 facades | a whole number, `0` or more |
| `count_walls_with_openings` | How many exterior walls have windows? / How many partition wall segments do not have any doors? | outside wall, outside wall segment × window; inside wall, inside wall segment × door; each × with, without | a whole number, `0` or more |
| `count_total_rooms_with_windows` | How many rooms have at least one window? / How many rooms are without windows? | window × with, without | a whole number, `0` or more |
| `exists_windows_in_entrance_wall` | Is there a window in the same wall as the front door? | window, in a plan with exactly one entrance | `True`, `False` |
| `count_windows_in_room` | How many windows does the kitchen have? / How many windows do the bedrooms have in total? | every kind of room the plan has, balconies among them | a whole number, `0` or more |

- An outline's corners are where it turns, outwards or inwards, so a set-back adds corners; where an
  inside wall meets a facade is not a corner.
- An inside wall meets a facade when one of its ends runs into an outside wall facing that way, as the
  record's `joined` relationship says; a wall meeting two facades counts for both.
- `count_walls_with_openings` counts walls or wall segments, as its target says, and `count_total_rooms_with_windows`
  rooms, balconies left out; for a target *without*, they count those that have none of the class. Of one class, those with
  and those without add up to all of that kind. Having one is said several ways, such as "have windows",
  "have at least one window" and "have one or more windows", and not having one as "have no windows",
  "do not have any windows" and "are without windows".
- `exists_windows_in_entrance_wall` asks about the whole wall, as the drawing shows it.
- `count_windows_in_room` counts the windows bordering the rooms of a kind, as the record's `borders`
  relationship says. Of a kind the plan has one of, it asks about that room; of a kind it has several of,
  such as two bedrooms, about all of them together, so that the question never has to tell them apart.
  Balconies are asked about by name, though they are no rooms: they never have a window, so they answer
  `0` ("The balcony has no windows.").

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
  single target per class, such as `count_structures_in_plan` or `count_total_rooms`, is not balanced at all, and an answer
  rare across plans stays rare.
- Regions are coarse, and a node near the middle of the plan is in no half or quarter on that axis.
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
