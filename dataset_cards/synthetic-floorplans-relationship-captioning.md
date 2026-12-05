---
pretty_name: Synthetic Floor Plans Relationship Captioning
license: cc-by-4.0
language:
  - en
size_categories:
  - 100K<n<1M
task_categories:
  - image-text-to-text
tags:
  - floor-plans
  - architecture
  - captioning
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

# Synthetic Floor Plans Relationship Captioning

Generated floor plans of furnished flats with multi-turn conversations about single relationships of
their records: which two nodes a labelled relationship links, and how. The set is meant for aligning the relationship
embeddings of a record decoder with a language model, and uses LLaVA's conversation format with a
`<record>` token in place of `<image>`.

The plans are fresh ones from the generator of
[synthetic-floorplans-for-transcription](https://huggingface.co/datasets/benikm91/synthetic-floorplans-for-transcription).
Two companions use the same plans:
[synthetic-floorplans-node-captioning](https://huggingface.co/datasets/jotamunz/synthetic-floorplans-node-captioning)
asks about the nodes themselves, and
[synthetic-floorplans-captioning](https://huggingface.co/datasets/jotamunz/synthetic-floorplans-captioning)
captions each plan as a whole.

## Intended use

This set is meant to be built from **predicted records**, the output of a model transcribing a drawing,
and not from the true synthetic records. A decoder writes its relationships and their embeddings in the
same order, so `R0` in a question is the decoder's first relationship and its first embedding.

The dataset itself does not depend on where a record came from. A row's image, record and conversation
are all built from one record, the image drawn from it, so they agree with each other and work the same
whether that record is predicted or true.

## Usage

```python
from datasets import load_dataset

plans = load_dataset("jotamunz/synthetic-floorplans-relationship-captioning", split="train")
plans[3]["record"]         # the nodes and relationships the questions and answers name
plans[3]["conversations"]  # ten questions and their answers
```

## Data format

| field | type | description |
|---|---|---|
| `id` | string | The plan's seed, padded to 7 digits. |
| `image` | Image | A square grayscale PNG, black on white, drawn from the record alone, at the size its source was drawn; `metadata.json` gives it. |
| `record` | struct | The plan's whole record, its nodes and relationships, described [below](#the-record). |
| `conversations` | list of {`from`, `value`} | Ten questions, each followed by its answer. |

```json
{"id": "4000000",
 "image": "<PNG>",
 "record": {"nodes": ["…"], "relationships": ["…"]},
 "conversations": [
   {"from": "human", "value": "What is R16?\n<record>"},
   {"from": "gpt", "value": "N5 and N27 are connected"},
   {"from": "human", "value": "What does R60 represent?"},
   {"from": "gpt", "value": "N11 holds N41"},
   {"from": "human", "value": "What does R7 represent?"},
   {"from": "gpt", "value": "N45 is bordered by N12"}]}
```

`R{j}` is relationship `j` of the row's `record`, and `N{i}` in an answer is node `i`. The labels are not
stored, because the record's order defines them: a decoder that writes relationships and their
embeddings in that order can match `R{j}` directly to its text and its embedding. `<record>` is a
placeholder for the training code to fill: **the rows hold the record itself but no embeddings**.

## The record

Every row holds the whole record it was built from: the relationships the questions are about, and the
nodes their answers name. Its drawing and answers follow from that record alone.

```json
{"nodes": [{"class": "outside wall", "points": [[124.0, 90.0], [220.0, 90.0]]}, "…"],
 "relationships": [{"type": "joined", "nodes": [0, 1]}, "…"]}
```

- A **node** has a class and its points, in pixels of the image, x from the left and y from the top.
  The plan's own nodes come first: walls and openings (`outside wall`, `inside wall`, `door`,
  `outside door`, `window`), each the two ends of its segment. Then its rooms (`living`, `kitchen`,
  `bedroom`, `bathroom`, `storage`, `balcony`), which have no points (`null`). Then its furniture (`bed`,
  `sofa`, `toilet` …), each the corners of the box of its ink.
- A **relationship** has a type and the two nodes it links, as positions in `nodes`. `joined` links two
  wall segments that share an end, `in` links an opening to the wall segment it stands in, opening
  first, and `borders` links a wall segment or opening to a room beside it, room second. An inside wall
  or a door borders two rooms, an outside wall, a window or the entrance one. Furniture has no
  relationships.

The format is the one of
[synthetic-floorplans-for-transcription](https://huggingface.co/datasets/benikm91/synthetic-floorplans-for-transcription),
whose card describes it in full.

## Conversations

Each conversation asks about 10 relationships, picked at random from the plan's relationships; a plan
with fewer is asked about all of them. A record has about 120 relationships on average, from 14 to about
200. On the validation split, 50% of the relationships are `borders`, 39% `joined` and 11% `in`, and the
questions follow about the same mix. No relationship is asked about twice in a conversation. The picks and all word choices come from a
random generator seeded by the plan, so a plan always gets the same conversation.

The questions are "What is R14?", "Describe R14." and "What does R14 represent?". `<record>` appears
once, in the first question, before or after the text, and later questions leave it out, as LLaVA does
with `<image>`.

## Answers

An answer names the two nodes a relationship links. Its wording follows what the relationship is, and
which order the nodes appear in varies:

| type | meaning | forms |
|---|---|---|
| `joined`, in one line | Two wall segments share an end and run on in the same direction. | N8 continues N3 · N3 carries on from N8 · N8 extends N3 |
| `joined`, at an angle | Two wall segments share an end and turn. | N3 meets N7 · N7 is connected to N3 · N3 and N7 are joined |
| `in` | An opening stands in a wall segment. | N41 is in N3 · N41 sits in N3 · N3 contains N41 |
| `borders`, a door or the entrance | The door opens into the room. | N12 opens into N44 · N12 leads to N44 · N44 is entered through N12 |
| `borders`, a wall segment or window | It lies on the edge of the room. | N3 borders N44 · N3 runs along N44 · N44 is lined by N3 · N44 has N3 on its boundary |

The generator joins two wall segments exactly where they share an end, and ends a wall wherever another
meets it. So two segments in one line are only ever joined where a third comes in, at a T or a cross;
on the validation records about a quarter of the `joined` relationships are in one line. Whether they
are is read from the record's points, allowing a predicted segment to be tilted by up to about 6°. About
a fifth of the `borders` relationships are a door's or the entrance's.

For `joined`, both orders say the same thing, so the nodes appear in either order. For `in` and
`borders`, the sentence always keeps its meaning: the opening is in the wall segment and the wall
segment contains it; the wall segment or opening borders the room and the room is bordered by it, and a
door opens into the room and the room is entered through it.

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

- Answers say what the record says, not what the original plan holds. In a set built from predictions,
  an error of the prediction shows in the image and the answers alike, so they stay consistent with
  each other but can differ from the original plan. A tilted segment, which only a prediction holds,
  is drawn tilted. A predicted relationship can be wrong in kind as well, such as a node joined to
  itself or a `borders` relationship to something other than a room, and it is answered as the record
  holds it.
- The shares quoted on this card were measured on true records. Predicted records can differ, and a
  model that writes no relationships gives this set nothing to ask about.
- An answer names node labels only, and does not say what the two nodes are; the node captioning set
  covers that.
- Two `joined` wall segments can look like one straight wall in the drawing.
- Every question is about something that exists, so the set has no negative examples.
- The plans are generated, and all their walls are horizontal or vertical.

## Regenerating

The set is built with the `instruction-tuning` branch of
[synthetic-floorplans-for-transcription](https://github.com/jotamunz/synthetic-floorplans-for-transcription/tree/instruction-tuning):
the plans from their seeds, a transcribing model's records of them, drawn anew, then the
conversations. A seed always gives the same plan. Questions and
words are in `captioning_config/entity_vocabulary.json`.

```bash
./build_synthetic.sh ./plans 256 4
```

The model transcribes the drawings and writes its records to a folder per part, `val/`, `train-00/` …,
each with a `predicted_records.jsonl` of one plan per line, its `seed`, `nodes` and `relationships`, in the
format of the plans' own, the furniture among the nodes. `build_predicted.sh` lays them out as the
plans are and draws them, the furniture in the look of the true plan of the same seed, and the set is
built from them:

```bash
./build_predicted.sh ./predictions ./plans ./predicted
./build_relationship_captioning.sh ./predicted ./relationship-captioning
```

Built from `./plans` instead, the set holds the true records.

## License

CC BY 4.0, as synthetic-floorplans-for-transcription.
