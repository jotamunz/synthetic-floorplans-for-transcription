# synthetic-floorplans-for-transcription

This repo generates synthetic floor plans and builds five datasets from them:

| dataset | what a row holds | used for |
|---|---|---|
| [Transcription](#transcription) | a drawing and its record | training a model to read a drawing into a record |
| [Captioning](#captioning) | a drawing and a caption of the whole plan | aligning a vision encoder with a language model |
| [Node captioning](#node-captioning) | a drawing, its record and captions of single nodes | aligning a record decoder's node embeddings with a language model |
| [Relationship captioning](#relationship-captioning) | a drawing, its record and captions of single relationships | aligning a record decoder's relationship embeddings with a language model |
| [QA](#qa) | a drawing, its record and questions about the plan with their answers | instruction tuning and evaluating a model on floor plans |

Every plan is generated from its seed, so a seed always gives the same plan, record and drawing. A
record lists the plan's walls, doors, windows and rooms, which walls are joined, which wall each opening
stands in and which rooms each wall and opening borders. A plan keeps the rules a plan must -- walls
horizontal or vertical, exactly one wall between two rooms, every room reachable and opening off the
living room, windows only in outside walls -- and is furnished, so that each room shows what it is. Its
drawing is drawn from the record and its furniture alone.

## Datasets

### Transcription

Per plan, the drawing a model reads and the record it should write: 1,000,000 training plans in twenty
parts, 5,000 each for validation and test, images at 256 px. What a plan holds and how it is made is in
[its card](dataset_cards/synthetic.md), which each build copies into its folder as `README.md`. Built from
its seeds; stopped, the build takes up again where it was:

```
./build_synthetic.sh ./synthetic 256 20     # folder, image size, training parts
```

Generating is what takes the time, about 42,000 plans an hour on ten cores, furniture and all;
drawing is a few minutes for all of them. The steps on their own:

```
uv run create_synthetic_records.py --output-dir ./synthetic --split val --first-seed 1000000 --count 5000
uv run draw_records.py --dataset-dir ./synthetic --split val                # --size 256 for smaller images
uv run preview_records.py --dataset-dir ./synthetic --split train-00 --output ./synthetic/train_examples_8x16.png
uv run describe_records.py --dataset-dir ./synthetic --card dataset_cards/synthetic.md
```

- `synthetic.py` generates a plan from its seed, checks it and writes its record;
- `furnish.py` furnishes its rooms, so that each shows what it is;
- `draw.py` draws a record and its furniture, the furniture's symbols from `icons.py`.

#### Browse the plans

Sample plans by seed in a web UI, each drawn from its record with the record over it; the rooms it
was laid out from can be shown too.

```
uv run view_synthetic.py
```

#### Compare with ResPlan

How the plans compare with the real ones of [ResPlan](https://github.com/m-agour/ResPlan): outline
corners, and per kind of room how many doors it has.

```
./download_resplan.sh
uv run compare_resplan.py --resplan ./source/ResPlan.pkl
```

### Captioning

The same plans in the conversation format of LLaVA: per plan its image, one of LLaVA's detailed
description prompts, and a caption of the plan as a flat's listing, from its true record: how many rooms
it has and what they are, then a sentence per room on its furniture, its windows and the way they face,
its balcony and a bedroom's own bathroom, and one on the entrance, in a shuffled order. Furniture is never
counted. See
[its card](dataset_cards/synthetic-floorplans-captioning.md).

> A four-room apartment with a bedroom, a balcony, a living room, a kitchen and a bathroom. The bathroom
> has no windows, and has a toilet, a washbasin and a shower. The entrance is in the living room and faces
> the bottom. …

Built from the true records of a built transcription dataset:

```
./build_captioning.sh ./synthetic-rooms ./captioning
```

or a split at a time (`--split train` reads `train-00` … in order):

```
uv run create_captioning.py --dataset-dir ./synthetic-rooms --split val --output-dir ./captioning
```

Its questions and words are in `captioning_config/captioning_vocabulary.json`, and the names of the
classes, which every set shares, in `captioning_config/shared_vocabulary.json`.

### Node captioning

The same plans, each with its whole record and a conversation of questions about ten of its nodes,
picked at random by seed. The record's order names them `N0`, `N1`, …, and `<record>` stands in the first
question only. A node is answered by its class, which way it runs (walls and openings only) and the
sides of the plan it is clearly on, a room by the middle of the walls and openings it borders. See [its card](dataset_cards/synthetic-floorplans-node-captioning.md).

> What is N7? → a horizontal external wall segment at the top right of the apartment layout

```
./build_node_captioning.sh ./predicted ./node-captioning
```

### Relationship captioning

The same plans, each with its whole record and a conversation of questions about ten of its
relationships, picked at random by seed. The record's order names them `R0`, `R1`, …, and a relationship
is answered by the two nodes it links, in either order: walls `joined`, continuing one another in a line or
meeting at an angle, an opening `in` its wall, or a wall or window that `borders` a room and a door that
opens into it. See [its card](dataset_cards/synthetic-floorplans-relationship-captioning.md).

> What is R16? → N5 and N27 are connected
>
> What is R7? → N12 opens into N45

```
./build_relationship_captioning.sh ./predicted ./relationship-captioning
```

Both are built from predicted records: a transcribing model's output, a folder per part (`val/`,
`train-00/` …) with its `predicted_records.jsonl`. `build_predicted.sh` lays them out as a built transcription
dataset, `{part}_labels.jsonl`, and draws them, `{part}_images.npy`, so that the drawing shows the
record the rows hold. Its furniture is drawn from the predicted nodes, in the look and scale of the
true plan of the same seed, read from the dataset the model read (`furnish_predicted.py`). The records
are otherwise kept as the model wrote them, so that `N` and `R` are the rows of their embeddings; and
every set reads a true record the same way, its furniture among its nodes, after the plan's
(`captioning_utils.as_predicted`):

```
./build_predicted.sh ../detr-in-dimwit/d2g/out/embeddings ./synthetic-rooms ./predicted
```

Any dataset laid out this way can be the source instead, `./synthetic` for the true records, or a split
at a time:

```
uv run create_node_captioning.py --dataset-dir ./predicted --split val --output-dir ./node-captioning
uv run create_relationship_captioning.py --dataset-dir ./predicted --split val --output-dir ./relationship-captioning
```

Their questions and words are in `captioning_config/entity_vocabulary.json`, and the node captioning
set's class names in `captioning_config/shared_vocabulary.json`, shared by every set.

### QA

The same plans, each with its true record, a conversation of twenty questions about the plan, answered in
sentences, and the same questions again with their family, what answering them takes (operations, frame
and how many relations they follow) and their answers as plain values. The questions come from 46
families, from counting windows on a facade to whether the wall with the entrance has a window, and are
asked of the drawing and the record together, `<image>` and then `<record>` opening the first question.
See [its card](dataset_cards/synthetic-floorplans-qa.md).

> How many rooms have at least one window? → 5 rooms of the plan have at least one window.

```
./build_qa.sh ./synthetic ./qa
```

or a split at a time:

```
uv run create_qa.py --dataset-dir ./synthetic --split val --output-dir ./qa
```

The families are in `qa_families.py`, the facts they are answered from in `plan_facts.py`, their words in
`captioning_config/qa_vocabulary.json`, and how often each is picked in `captioning_config/qa_sampling.json`.
That config also holds how the answers fall across plans: the wordings whose answer is fixed, which the
build asks only now and then, at most a fifth of any family's questions, and how often the families it
lists in `balanced_answers` give each answer, which the build balances; and the family weights that make
up for the questions so skipped. `uv run balance_qa.py --dataset-dir ./synthetic --split train` measures
and sets all of it, before a build and again whenever a family's targets, `balanced_answers` or
`fixed_wording` change.
`describe_qa.py`, the build's last step, counts what a build holds in `qa/metadata.json`.
