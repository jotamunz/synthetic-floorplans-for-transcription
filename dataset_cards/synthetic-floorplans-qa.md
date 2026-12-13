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
value in JSON, its form named by its answer type, so that a model's answers can be scored against values
rather than sentences. The set follows the conversation format of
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
plans[3]["conversations"]  # twenty questions and their answers, in sentences
plans[3]["questions"]      # the same questions, each with its family, tags, answer type and answer
```

## Data format

| field | type | description |
|---|---|---|
| `id` | string | The plan's seed, padded to 7 digits. |
| `image` | Image | A square grayscale PNG, black on white, drawn from the record, at the size its source was drawn; `metadata.json` gives it. |
| `record` | struct | The plan's whole record, its nodes and relationships, as in its companion sets. |
| `conversations` | list of {`from`, `value`} | Twenty questions, each followed by its answer in a sentence. |
| `questions` | list of {`family`, `operations`, `frame`, `relations`, `question`, `answer_type`, `answer`} | The same questions, in the same order, each with its family, what answering it takes ([below](#what-a-question-takes)), its answer type and its answer as JSON. |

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
   {"family": "locate_entrance", "operations": ["locate"], "frame": ["region", "facade"], "relations": 0, "question": "Where is the front door of the layout?", "answer_type": "location", "answer": "{\"facade\": \"bottom\", \"region\": \"top left\"}"},
   {"family": "count_total_rooms", "operations": ["count"], "frame": ["plan"], "relations": 0, "question": "How many rooms does the floor plan have?", "answer_type": "number", "answer": "8"},
   {"family": "count_windows_on_facade", "operations": ["count"], "frame": ["facade"], "relations": 0, "question": "How many windows does the right facade of the plan have?", "answer_type": "number", "answer": "2"}]}
```

`questions[i]` belongs to the `i`-th question of `conversations`, its `question` the same text without
`<image>` and `<record>`. Its `family` is one of those [below](#question-families), its `operations` and `frame` are the
family's, and its `relations` those its target follows ([below](#what-a-question-takes)). Its `answer` is
the value the sentence was written from, as JSON in the form its `answer_type` names, the same for every
question of a family:

| `answer_type` | `answer` | example |
|---|---|---|
| `bool` | `true` or `false` | `true` |
| `number` | a whole number, negative only for a difference | `3`, `-2` |
| `choice` | `correct`, one of the `options` the question offers, with `same` among them where the two can tie | `{"correct": "bedroom", "options": ["bedroom", "bathroom"]}` |
| `list` | the items, each as often as there are, in no order that matters; empty for none | `["living", "bedroom", "bedroom"]`, `[]` |
| `location` | the `facade` and the `region` the question asks for, of those its frame names | `{"region": "top left"}`, `{"facade": "right", "region": "top right"}` |

Every word of an answer is a value's own, a class or a side as the record and the
[family table](#question-families) name it, never a word of the sentence. Whatever depends on the order
two things are named in follows the question: a difference is the first named less the second, a position
the first room's against the second.

## Conversations

Each plan gets a conversation of 20 questions, each from a different family. A question is picked in
three steps:

1. **A family**, at random by its weight among the families the plan can be asked and has not been asked
   yet. A family's weight, set by `balance_qa.py`, is one over the share of its questions step 3 keeps, so
   that every family is asked about as often as it would be were none skipped, and a family with many
   targets, such as `exists_furniture_in_region`, as often as one with a single target, such as
   `count_total_rooms`; a weight can at most about double how often a family is asked, as each is asked at
   most once a plan, so a family whose questions are mostly skipped, such as `compare_unique_room_areas`,
   stays rarer. A family that does not apply to a plan has no targets there and is never picked for it,
   such as the location of the entrance in a plan without exactly one, so no question is ever asked
   without an answer.
2. **A target** of it, every target alike, except in the families whose answers lean one way within a
   plan, which balance them:
   - counts: `count_inside_walls_meeting_facade`, `count_openings_in_region`, `count_rooms_in_region`,
     `count_furniture_in_region` and `count_windows_on_facade`;
   - comparisons: `compare_openings_in_region`, `compare_openings_between_regions` and
     `compare_windows_between_facades`;
   - yes or no: `unique_room_shape`, `exists_window_in_room`, `exists_furniture_in_room`,
     `exists_window_in_unique_room_with_furniture`, `exists_window_in_repeated_room_with_furniture`,
     `exists_balcony_in_bedroom_with_furniture`, `exists_bathroom_in_bedroom_with_furniture`,
     `exists_room_in_region` and `exists_furniture_in_region`.

   These pick what they ask about first, such as the class, every one alike; then group the answers the
   plan gives to the remaining targets, such as each facade or region, and make every group as likely as
   any other, counts grouped as `0` to `4` and `5+`. A family that picks nothing first, such as
   `exists_window_in_room`, groups all its targets by answer, so `True` and `False` are alike. So when one facade of a plan has no windows and three
   have some, the facade without is asked as often as the other three together, and the entrance, which
   faces one facade of four, is asked about its own facade half the time.
3. **Kept or not**, by how the answers fall across plans, measured beforehand on the training split's
   plans (`balance_qa.py`), the same measurement serving every split. A question not kept leaves
   its place to another family, so the plan still gets 20 questions, and a family whose questions are
   skipped is asked less often than its weight alone would make it.
   - **Questions whose wording fixes the answer** are kept 1 time in 5 at most. A wording is what a
     question names, the same whatever its words, such as a door between the living room and the kitchen;
     its answer is fixed when one answer is given in at least 95% of the plans it is asked, asked at least
     100 times. Such a question is true, as every kitchen in the set opens off the living room, but
     answered from the question alone, so it is asked now and then rather than not at all. Any family can
     have such wordings, such as whether the kitchen has a window or how many sofas a plan has. In a
     family whose questions are mostly fixed, they are kept less often still, so that they are at most 20%
     of the family's questions in the set: in `compare_unique_room_areas`, where only the kitchen against a
     bedroom is not fixed, and in `exists_door_between_unique_rooms`, where only the pairs with a bathroom
     are not.
   - **The other questions of the families whose answers lean one way across plans**, where balancing
     within a plan cannot help, as for a family with one target per plan: `exists_door_between_unique_rooms`,
     `exists_window_in_entrance_wall`, `exists_balcony_in_bedroom_with_furniture`,
     `exists_bathroom_in_bedroom_with_furniture` and `plan_shape`. A question is kept as often as its family's rarest answer against its own: a family
     answering `True` 80% of the time keeps a `True` question 20 times in 80 and every `False` one, so over
     the set these questions answer `True` and `False` alike.

The picks and all word choices come from a random generator seeded by the plan, so a plan always gets the
same conversation.

`<image>` and then `<record>` open the first question only, each followed by a new line, and later
questions leave them out, as LLaVA does with its image. The training code puts the image's features in
place of `<image>` and the record's embeddings in place of `<record>`. The record holds its walls per
segment, so it tells what the drawing's whole walls do not, such as how many wall segments there are. Every answer is a whole sentence, naming what the question asked about the same way the
question did.

## Terms

The questions share a few terms, each with one meaning across the set.

The entities, operations, frames and relations every question is described by are defined
[below](#what-a-question-takes); these terms say what the words in the questions mean.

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
  right half, and the counts of two opposite halves can add up to less than the plan's count. A piece of
  furniture lies where its whole box does, as any node. A room, which has no points, lies where its area
  does, the area the walls it borders close, cut at the plain middle with no band: it is clearly in a half
  or quarter when at least 75% of its area lies there, and clearly out of it when at most 25% does.
  Anything else lies **partly** there: a room with between 25% and 75% of its area there, a room whose
  walls close no area, and a door, window or piece of furniture that is not clearly in a half or quarter
  but lies in it in part or in the central band beside it. The drawing shows such a thing there in part,
  so the region questions are not asked where it would make their answer unclear (see the
  [notes](#notes-on-the-families)).
- **Facades: where something faces.** A window, the entrance or an outside wall is on the facade it faces,
  the side of the plan where the outside is: top, bottom, left or right. Where a node lies and which way
  it faces are two different facts: an entrance in a facade set back into the plan can lie in the plan's
  top half and face the bottom.

## Question families

A family is one kind of question. Its targets are what it can be asked about, such as each class it
counts and each region it counts them in. Every answer below is a raw value, as `answer` holds it in
JSON of the family's answer type: `True` and `False` as `true` and `false`, a value listing several as a
`list` and `none` as an empty one, a comparison as the `correct` one of a `choice`, a location as its
parts.

The raw values use fixed words: the facades `top`, `bottom`, `left`, `right`; the halves `top`, `bottom`,
`left`, `right`; the quarters `top left`, `top right`, `bottom left`, `bottom right`; the classes as the
targets name them.

### What a question takes

A question is about entities, and carries three descriptions of what answering it takes: its
operations and frame are the same for every question of a family, its relations can depend on its target.

#### Entities

What a question asks about: the classes, in five groups, each listed once in the vocabulary's `classes`,
so that every family asks about the same classes by the same names, and the entrance and the plan itself.
A family asks about a whole group unless the [notes](#notes-on-the-families) say it leaves some classes
out. Each is named with synonyms, such as "outside wall", "exterior wall" and "perimeter wall", or
"entrance" and "front door"; the plan is "floor plan", "layout", "plan" and so on.

| entity | classes | in the record |
|---|---|---|
| **walls** | outside and inside walls, as the drawing shows them; outside and inside wall segments, as the record holds them | a node per segment, with its two end points; segments of one wall are `joined` |
| **openings** | doors and windows | a node with its two end points, standing `in` a wall segment |
| **structures** | the walls and the openings together | |
| **entrance** | the plan's one outside door, in no group; asked about only by its own families | a node like a door's, standing `in` an outside wall segment |
| **rooms** | living room, kitchen, bedroom, bathroom, storage room and balcony; a balcony is asked about by name but is never a room (see [Terms](#terms)) | a node with its class and no points; the walls and openings around it `borders` |
| **furniture** | the 21 classes, from bed and sofa to sink and plant | a node with the two corners of its box, linked to nothing |
| **plan** | the whole plan: its outline, its size and shape | the outside walls |

#### Operations

What the answer computes, in the order it computes them. A family has one or more.

| operation | the answer … | example |
|---|---|---|
| `exist` | says whether there is one: `True` or `False` | Is there a bathtub in the top half of the plan? |
| `count` | says how many: a whole number | How many windows does the kitchen have? |
| `shape` | measures the plan or a room: its area, or its height against its width | Is the layout taller than it is wide? |
| `locate` | says where something the question names lies: a region, a facade, or a side of another room | Where is the kitchen? |
| `compare` | picks one of two: the one with more, the larger, or the side one lies on; after `count`, `shape` or `locate` | Are there more windows or doors in the plan? |
| `extreme` | picks the place with the most, of every place the question looks at; after `count` | Which facade of the plan has the most windows? |
| `list` | names every one that qualifies, joined by `, `, or `none` | Which rooms have a balcony? |

#### Frame

Where the question looks: the places it names and keeps to, given in the question rather than found by
the answer. A family has one or more.

| frame | the question keeps to … | example |
|---|---|---|
| `plan` | the whole plan, no place in particular | How many bedrooms are there in the plan? |
| `region` | a half or quarter of the plan, where something lies (see [Terms](#terms)) | How many doors are there in the left half of the plan? |
| `facade` | a side of the plan the outside is on, where something faces (see [Terms](#terms)) | Which rooms lie along the left facade of the plan? |
| `direction` | horizontal or vertical, which way something runs | How many vertical inside walls are there? |

**Frame or `locate`.** A place the question gives is its frame; a place the answer gives is `locate`.
"Which rooms lie along the left facade?" frames the facade and lists rooms; "Which facades does the
kitchen lie along?" locates the kitchen and lists facades. A question that goes through the places it
names, counting in each and picking one, frames them and compares or takes the extreme: "Which facade has
the most windows?" is `count, extreme` in the frame `facade`. `locate_entrance` and
`locate_unique_room` name in their frame the kind of place their answer gives.

#### Relations

How many of the record's relationships the answer follows. They are counted as the record's tokens link
its nodes, not as a person reads the drawing, so that the set shows how much the relationship tokens help.

| relationship | links |
|---|---|
| `in` | an opening or the entrance to the wall segment it stands in |
| `joined` | two wall segments where they meet |
| `borders` | a wall segment, door, window or the entrance to a room on its side |

The count follows these rules:

- **What a node's own class and points tell follows none:** how many there are, which way one runs,
  where it lies, the facade it faces, its size. Furniture is placed by its box alone.
- **A whole wall is one relationship.** The record holds walls as segments, linked by `joined` where one
  carries on from another, so a question about walls as the drawing shows them follows `joined` once,
  and the same question about segments follows none.
- **A room's place, size or shape is one relationship.** A room node has no points; it is the area the
  walls it `borders` close. Comparing two rooms follows one for each in parallel, so still one.
- **Furniture in a room is one relationship:** the item is placed by its box, the room by its `borders`.
- **Passing from room to room is two relationships:** room, door and room, or room, inside wall segment
  and room, are linked by two `borders`.
- **Steps in a row add up:** the window in the same wall as the entrance follows `in` to the entrance's
  segment, `joined` to the whole wall and `in` to its windows, three.

### Families

The families in the order `qa_families.py` lists them. A family whose targets follow different numbers of
relationships has a row for each, with an example of its own, its name on the first. The relations column gives the number and
the relationships followed. An example shows with a slash the forms a family's question takes that change what
it asks, such as one room or every room of a kind, a half or a quarter: "Does the/every bathroom have a
bathtub?". Wordings that only say the same in other words are not shown.

| family | example | operations | frame | relations | raw answers |
|---|---|---|---|---|---|
| `count_outline_corners` | How many corners does the outline of the plan have? | count | plan | 1: `joined` | a whole number, `4` or more |
| `count_inside_walls_meeting_facade` | How many interior walls meet the left facade of the plan? | count | facade | 2: `joined`, `joined` | a whole number, `0` or more |
| `plan_shape` | Is the layout taller than it is wide? | shape | plan | 0 | `True`, `False` |
| `unique_room_shape` | Is the kitchen taller than it is wide? | shape | plan | 1: `borders` | `True`, `False` |
| `compare_unique_room_areas` | Which is larger, the kitchen or the bathroom? | shape, compare | plan | 1: `borders` | the kind of the larger room, one of the two asked: `kitchen` |
| `count_structures_in_plan` | How many exterior/interior walls does the layout have? | count | plan | 1: `joined` | a whole number, `0` or more |
|  | How many doors/interior wall segments does the layout have? | count | plan | 0 | a whole number, `0` or more |
| `count_rooms_in_plan` | How many bedrooms are there in the plan? | count | plan | 0 | a whole number, `0` or more |
| `count_furniture_in_plan` | How many beds does the layout have? | count | plan | 0 | a whole number, `0` or more |
| `count_structures_by_direction` | How many horizontal/vertical exterior/interior walls are there in the plan? | count | plan, direction | 1: `joined` | a whole number, `0` or more |
|  | How many horizontal/vertical doors/interior wall segments are there in the plan? | count | plan, direction | 0 | a whole number, `0` or more |
| `count_total_rooms` | How many rooms are there in the layout? | count | plan | 0 | a whole number, `1` or more |
| `count_total_rooms_with_windows` | How many rooms have/have no windows? | count | plan | 1: `borders` | a whole number, `0` or more |
| `count_walls_with_openings` | How many exterior walls have/have no windows? How many interior walls have/have no doors? | count | plan | 2: `in`, `joined` | a whole number, `0` or more |
|  | How many exterior wall segments have/have no windows? How many interior wall segments have/have no doors? | count | plan | 1: `in` | a whole number, `0` or more |
| `compare_openings_in_plan` | Are there more windows or doors in the plan? | count, compare | plan | 0 | `window`, `door`, `same` |
| `difference_openings_in_plan` | How many more windows than doors/doors than windows does the plan have? | count, compare | plan | 0 | a whole number, the first class's count less the second's: negative when fewer, `0` when as many |
| `compare_structures_by_direction` | Are there more horizontal or vertical interior walls in the plan? | count, compare | plan, direction | 1: `joined` | `horizontal`, `vertical`, `same` |
|  | Are there more horizontal or vertical doors/interior wall segments in the plan? | count, compare | plan, direction | 0 | `horizontal`, `vertical`, `same` |
| `count_total_rooms_from_living_room` | How many rooms open off the living room? | count | plan | 2: `borders`, `borders` | a whole number, `0` or more |
| `count_windows_in_room` | How many windows does the kitchen have/do the bedrooms have in total? | count | plan | 1: `borders` | a whole number, `0` or more |
| `count_openings_in_region` | How many doors are there in the left half/bottom left quarter of the floor plan? | count | region | 0 | a whole number, `0` or more |
| `count_rooms_in_region` | How many bedrooms are there in the right half/top right quarter of the plan? | count | region | 1: `borders` | a whole number, `0` or more |
| `count_furniture_in_region` | How many plants are there in the top half/top left quarter of the layout? | count | region | 0 | a whole number, `0` or more |
| `compare_openings_in_region` | Are there more windows or doors in the top half/top left quarter of the plan? | count, compare | region | 0 | `window`, `door`, `same` |
| `most_opening_in_region` | Which quarter of the plan has the most doors? | count, extreme | region | 0 | the quarter with the most, or several joined by `, ` in the order top left, top right, bottom left, bottom right; `none` |
| `compare_openings_between_regions` | Are there more doors in the top half or in the bottom half/in the top left quarter or in the bottom right quarter of the plan? | count, compare | region | 0 | the region with more, one of the two asked; `same` |
| `count_windows_on_facade` | How many windows does the top facade of the plan have? | count | facade | 0 | a whole number, `0` or more |
| `compare_windows_between_facades` | Are there more windows on the left facade or on the top facade of the plan? | count, compare | facade | 0 | the facade with more, one of the two asked; `same` |
| `most_windows_on_facade` | Which facade of the plan has the most windows? | count, extreme | facade | 0 | the facade with the most, or several joined by `, ` in the order top, bottom, left, right: `top, left`; `none` |
| `exists_bedroom_with_bathroom` | Does any bedroom have its own bathroom? | exist | plan | 2: `borders`, `borders` | `True`, `False` |
| `exists_door_between_unique_rooms` | Is there a door between the kitchen and the bathroom? | exist | plan | 2: `borders`, `borders` | `True`, `False` |
| `exists_window_in_entrance_wall` | Is there a window in the same wall as the front door? | exist | plan | 3: `in`, `joined`, `in` | `True`, `False` |
| `exists_window_in_room` | Does the/every bedroom have a window? Do both bedrooms have a window? | exist | plan | 1: `borders` | `True`, `False` |
| `exists_furniture_in_room` | Does the/every bathroom have a bathtub? Do both bathrooms have a bathtub? | exist | plan | 1: `borders` | `True`, `False` |
| `exists_window_in_unique_room_with_furniture` | Is there a window in the room with the bathtub? | exist | plan | 2: `borders`, `borders` | `True`, `False` |
| `exists_window_in_repeated_room_with_furniture` | Is there a window in the bedroom with the desk? | exist | plan | 2: `borders`, `borders` | `True`, `False` |
| `exists_balcony_in_bedroom_with_furniture` | Does the bedroom with the desk open onto a balcony? | exist | plan | 3: `borders`, `borders`, `borders` | `True`, `False` |
| `exists_bathroom_in_bedroom_with_furniture` | Does the bedroom with the desk have its own bathroom? | exist | plan | 3: `borders`, `borders`, `borders` | `True`, `False` |
| `exists_room_in_region` | Is there a bathroom in the top half/top left quarter of the plan? | exist | region | 1: `borders` | `True`, `False` |
| `exists_furniture_in_region` | Is there a bathtub in the bottom half/top left quarter of the layout? | exist | region | 0 | `True`, `False` |
| `list_rooms_with_balcony` | Which rooms have a balcony? | list | plan | 2: `borders`, `borders` | the kind of every room with a door onto a balcony, joined by `, ` in the order living, kitchen, bedroom, bathroom, storage: `living, bedroom, bedroom`; `none` |
| `list_adjacent_rooms` | Which rooms does the kitchen share a wall with? | list | plan | 2: `borders`, `borders` | the kind of every room it shares a wall with, joined by `, ` in the order living, kitchen, bedroom, bathroom, storage: `living, bedroom, bedroom`; `none` |
| `list_rooms_on_facade` | Which rooms lie along the left facade of the plan? | list | facade | 1: `borders` | the kind of every room along it, joined by `, ` in the same order: `kitchen, bedroom, bedroom`; `none` |
| `list_facades_for_unique_room` | Which facades does the kitchen lie along? | locate, list | facade | 1: `borders` | the facades it lies along, joined by `, ` in the order top, bottom, left, right: `top, left` |
| `list_furniture_in_unique_room` | What furniture is in the living room? | list | plan | 1: `borders` | the class of every item in the room, repeated as often as there are, joined by `, ` in the vocabulary's order of furniture: `sofa, coffee table, dining, plant, plant`; `none` |
| `locate_entrance` | Where is the front door of the layout? | locate | region, facade | 0 | the facade it faces, then the region it lies in: `bottom, top left`, `left, left`, `top, middle` |
| `locate_unique_room` | Where is the kitchen? | locate | region | 1: `borders` | the quarter or half it lies in: `top left`, `bottom` |
| `locate_repeated_room_with_furniture` | Where is the bedroom with the desk? | locate | region | 2: `borders`, `borders` | the quarter or half it lies in: `top left`, `bottom` |
| `compare_unique_room_positions` | Is the kitchen above or below the bathroom? Is the kitchen to the left or to the right of the bathroom? | locate, compare | plan | 1: `borders` | how the first room asked lies against the second: `above`, `below`, `left`, `right` |

### Notes on the families

In the order of the table:

- **`count_outline_corners`** counts where the outline turns, outwards or inwards, so a set-back adds
  corners; where an inside wall meets a facade is not a corner.
- **`count_inside_walls_meeting_facade`** counts the inside walls with an end running into an outside wall
  facing that way, one `joined` to make the inside wall whole and one to the outside wall; a wall meeting
  two facades counts for both. Asked of all 4 facades.
- **`plan_shape`**, **`unique_room_shape`** and **`compare_unique_room_areas`** rest on two sizes and are
  not asked when the larger is less than 20% larger than the smaller for a height and a width, or 10% for
  two areas, as the drawing would barely tell them apart; so a plan or room that is not taller is wider.
  The plan is scaled to fill its image, so they compare sizes and never ask for one in metres.
  - `plan_shape` measures the plan across and up and down its outside walls.
  - `unique_room_shape` asks about each kind the plan has a single room of, balconies left out,
    measured by the box around the area the walls it `borders` close, so an L-shaped room is as tall
    and wide as its arms reach.
  - `compare_unique_room_areas` asks which of two such rooms is larger by that area, leaving out the
    living room, which is the larger in almost every pair.
  - None asks about a room whose walls close no area.
- **`count_structures_in_plan`** and **`count_structures_by_direction`** ask about every structure: outside
  and inside walls, follow one `joined`; their segments, doors and windows none. The second asks each
  horizontal and vertical.
- **`count_rooms_in_plan`** asks about 5 kinds of room, balconies among them, leaving out the living
  room, as every plan has exactly one, and
  **`count_furniture_in_plan`** about the 21 classes of furniture.
- **`count_total_rooms`** counts the record's rooms, balconies left out.
- **`count_total_rooms_with_windows`** and **`count_walls_with_openings`** ask about those with an opening
  and those without; of one class, the two add up to all of that kind. `count_total_rooms_with_windows`
  counts rooms, balconies left out. `count_walls_with_openings` asks outside walls and their segments
  about windows, inside walls and their segments about doors. Having one is said several ways, such as
  "have windows", "have at least one window" and "have one or more windows", and not having one as "have
  no windows", "do not have any windows" and "are without windows".
- **`compare_openings_in_plan`** and **`difference_openings_in_plan`** ask about windows and doors, in
  either order; the difference is the first asked less the second.
- **`compare_structures_by_direction`** asks about every structure but outside walls, which run as often
  one way as the other.
- **`count_total_rooms_from_living_room`** counts the rooms with a door into the living room, balconies
  left out.
- **`count_windows_in_room`** counts the windows bordering the rooms of a kind. Of a kind the plan has one
  of, it asks about that room; of a kind it has several of, such as two bedrooms, about all of them
  together ("How many windows do the bedrooms have in total?"), so that it never has to tell them apart.
  Balconies are asked about by name, though they are no rooms: they never have a window, so they answer
  `0`.
- **`count_openings_in_region`**, **`count_rooms_in_region`** and **`count_furniture_in_region`** ask
  about doors and windows, the 6 kinds of room and the 21 classes of furniture, each in the 4 halves and
  the 4 quarters. They count what lies clearly in the region, and are not asked of a class and region
  where anything of the class lies partly there, as the count would hang on where the drawing is cut.
  They ask only about classes the plan has, so that a count of `0` means the class lies elsewhere in
  the plan, not that the plan has none, which `count_rooms_in_plan` and `count_furniture_in_plan` ask.
- **`compare_openings_in_region`**, **`most_opening_in_region`** and **`compare_openings_between_regions`**
  are not asked when every place they count has none of the class only because what the plan has of it
  lies in the central band beside those places: the drawing would show it there while the answer says
  there is none. So `none`, and `same` for two places with none, mean that the plan has none of the class
  there or nearby. `most_opening_in_region` asks about quarters only, as halves overlap;
  `compare_openings_between_regions` about the top and bottom halves, the left and right halves and the 6
  pairs of quarters.
- **`count_windows_on_facade`**, **`compare_windows_between_facades`** and **`most_windows_on_facade`**
  count windows by the facade they face: the 4 facades, the 6 pairs of them, and all 4 at once.
- The two places of a comparison are asked about in either order; the raw answer names the one with more
  whatever the order, among the two as `options`, and `same`. When every place shares the most, the raw answer of an extreme lists all four and
  the sentence says that every facade or quarter has the same number; when no place has any, the answer
  is `none`.
- **`exists_bedroom_with_bathroom`** is asked of a plan with a bedroom. A bedroom has its own bathroom
  when a door leads from it into a bathroom; the plan's other bathrooms open off the living room.
- **`exists_door_between_unique_rooms`** asks whether a door leads between two rooms, each the plan's only room
  of its kind, balconies left out, and only of two rooms that share a wall: both border the same inside
  wall segment. Two rooms sharing a wall and two joined by a door are both two `borders` apart, through a
  wall segment or through a door, so the question tells which links them. The rooms are asked about in
  either order, and answers are picked as for `exists_window_in_room`.
- **`exists_window_in_entrance_wall`** is asked of a plan with exactly one entrance, about the whole wall
  as the drawing shows it: the entrance `in` its segment, `joined` along the wall, and a window `in` it.
- **`exists_window_in_room`** asks whether a room borders a window, for every kind of room the plan has,
  balconies left out. Of a kind the plan has one of, it asks about that room ("Does the kitchen have a
  window?"); of a kind it has several of, whether every one of them does ("Do both bedrooms have a
  window?", "Do all the bedrooms have a window?"), so that it never has to tell them apart. `False` then
  means that at least one of them has none. Most rooms have a window, so the questions of a plan are
  picked by answer, `True` and `False` alike.
- **`exists_furniture_in_room`** asks the same of furniture, balconies among the rooms, and only about
  what a room of the kind may have or not: a living room's armchair, coffee table, TV, dining table,
  shelves, plant, and the sink and fridge of a kitchenette; a kitchen's dining table and fridge; a
  bedroom's nightstand, wardrobe and desk; a bathroom's bathtub, shower and washer; a balcony's bistro
  table and plant. What every room of a kind has, such as a bedroom's bed, and what none has, would answer
  the same in every plan; a storage room has only shelves and is not asked about. The record does not
  link furniture to rooms: an item is in the room that encloses the middle of its box, the room's area
  closed by the walls it `borders` and the item's place read from its points. Answers are picked as for
  `exists_window_in_room`.
- **`exists_window_in_unique_room_with_furniture`** and **`exists_window_in_repeated_room_with_furniture`** ask
  whether a room has a window, the room found through a piece of furniture in it, placed as
  `exists_furniture_in_room` places it: one relationship to the room, one to its windows. Answers are
  picked as for `exists_window_in_room`.
  - `exists_window_in_unique_room_with_furniture` does not name the room: "Is there a window in the room with the
    bathtub?". It asks about every furniture class the plan has exactly one item of, standing in a room
    that is the plan's only one of its kind, balconies left out; one of several rooms of a kind is left to
    `exists_window_in_repeated_room_with_furniture`. Many such items give the room's kind away, such as a
    sofa the living room's, but the room is still reached through the item.
  - `exists_window_in_repeated_room_with_furniture` names the kind and tells one of several rooms of it
    apart by an item only that one has: "Is there a window in the bedroom with the desk?". It asks about a
    kind the plan has two or more rooms of, balconies left out, and the items `exists_furniture_in_room`
    asks about for that kind, and only when those rooms differ on having a window, so that the answer
    hangs on telling the right one apart.
- **`exists_balcony_in_bedroom_with_furniture`** and **`exists_bathroom_in_bedroom_with_furniture`** ask
  the same of a bedroom told apart by its nightstand, wardrobe or desk: whether it opens onto a balcony,
  or has a bathroom of its own ("Does the bedroom with the desk have its own bathroom?"). They follow
  three relationships: one to the bedroom through the item, then `borders` to the door and `borders` to
  the balcony or bathroom beyond it. They are asked of a plan with two or more bedrooms, only when the
  bedrooms differ on the answer. Most bedrooms have neither, so answers are picked as for
  `exists_window_in_room`.
- **`exists_room_in_region`** and **`exists_furniture_in_region`** ask about the 6 kinds of room and the 21
  classes of furniture, each in the 4 halves and the 4 quarters. The answer is `True` when one lies
  clearly in the region. They are not asked when none does but one lies partly there, as the drawing would
  show it there while the answer says there is none; so `False` means that nothing of the class lies in
  the region even in part. Like the count families, they ask only about classes the plan has, so `False`
  means the class lies elsewhere. A living room, large and often across the middle, is seldom asked
  about.
- **`list_rooms_with_balcony`** lists one kind per room with a balcony, and its sentence names each kind
  by how many of the plan's rooms of it have one, so that it never has to tell rooms of a kind apart:
  "The living room and one of the bedrooms have a balcony."
- **`list_adjacent_rooms`** asks about a kind the plan has a single room of, balconies left out, and
  lists the rooms bordering the same inside wall segments, whether or not a door joins them. Each
  neighbouring room is listed once, so two bedrooms are listed twice, and named like
  `list_rooms_with_balcony`: "The kitchen shares a wall with the living room and both bedrooms."
  Balconies are never listed.
- **`list_rooms_on_facade`** is asked of all 4 facades and lists the rooms that border an outside wall
  facing that way, balconies left out, named like `list_rooms_with_balcony`.
- **`list_facades_for_unique_room`** asks about a kind the plan has a single room of, balconies among
  them, when that room borders an outside wall: the living room always, a kitchen or storage room when
  there is one, a bedroom or bathroom only in a plan with just one. A room lies along a facade when it
  borders an outside wall facing that way; which way the wall faces is read from its points.
- **`list_furniture_in_unique_room`** asks what a room holds, for a kind the plan has a single room of,
  balconies among them: the living room always, a kitchen when there is one, a bedroom, bathroom or
  balcony only in a plan with just one. A storage room has nothing but shelves and is not asked about.
  Part of each list is what every room of the kind has, such as a bathroom's toilet and basin, but the
  rest changes from plan to plan, so the whole list has to be read, with nothing left out and nothing
  added. The raw answer repeats a class for every item, as `list_rooms_with_balcony` repeats a kind; the
  sentence names each class once with how many: "The living room has a sofa, a coffee table, a dining
  table and 2 plants." An item is in the room as `exists_furniture_in_room` places it. A balcony may
  have nothing, and answers `none`.
- **`locate_entrance`** is asked of a plan with exactly one entrance and gives both facts on purpose:
  "The front door is on the bottom facade and lies in the top left quarter of the layout." The facade is
  always the raw answer's first word; the region is a quarter, a half when the entrance lies clearly on
  one axis only, or `middle` when it lies on neither.
- **`locate_unique_room`** asks about a kind the plan has a single room of, balconies among them, and
  only when the room lies clearly in a part of the plan: a quarter holding at least 75% of its area, or
  else a half that does. A room in neither, as the living room often is, in the plan's middle, is not
  asked about.
- **`locate_repeated_room_with_furniture`** asks where one of several rooms of a kind lies, balconies left
  out, telling it apart by an item only it has, of those `exists_furniture_in_room` asks about for the
  kind: "Where is the bedroom with the desk?". The item is placed in its room as `exists_furniture_in_room`
  places it, one relationship, and the room by the walls it `borders`, another. The room must lie clearly
  in a quarter or a half, as for `locate_unique_room`, and is skipped otherwise. As the rooms of the kind
  lie in different places, the answer hangs on finding the right one.
- **`compare_unique_room_positions`** asks about two kinds the plan has a single room of each, balconies among
  them, whether the first lies above or below the second, or left or right of it. It is asked only when
  the box around one room lies wholly on that side of the box around the other, so that rooms sharing a
  wall qualify and rooms overlapping on that axis do not. Asked either way round, the answer turned
  with it, so that it is always the position of the room the question names first.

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
- Regions are coarse, and a node near the middle of the plan is in no half or quarter on that axis. The
  region questions leave out what lies partly in a region, so a plan is asked fewer of them about large
  rooms and the middle of the plan.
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
