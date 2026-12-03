---
pretty_name: Synthetic Floor Plans Captioning
license: cc-by-4.0
language:
  - en
size_categories:
  - 100K<n<1M
task_categories:
  - image-to-text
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

# Synthetic Floor Plans Captioning

Generated floor plan drawings of furnished flats, each with a caption describing the plan as a listing:
how many rooms it has and what they are, what furniture each room holds, which way its windows face, the
balconies it opens onto, and where the entrance is. The set is meant for aligning a vision encoder with a
language model, and follows the conversation format of
[LLaVA](https://github.com/haotian-liu/LLaVA).

The plans are fresh ones from the generator of
[synthetic-floorplans-for-transcription](https://huggingface.co/datasets/benikm91/synthetic-floorplans-for-transcription),
and each row holds its plan's record. Every caption is computed from that record, the same record the
drawing is rendered from, so nothing in a caption is estimated or annotated by hand. Two companions
ask about single entities of the same plans:
[synthetic-floorplans-node-captioning](https://huggingface.co/datasets/jotamunz/synthetic-floorplans-node-captioning)
about nodes, and
[synthetic-floorplans-relationship-captioning](https://huggingface.co/datasets/jotamunz/synthetic-floorplans-relationship-captioning)
about relationships.

```python
from datasets import load_dataset

plans = load_dataset("jotamunz/synthetic-floorplans-captioning", split="train")
plans[3]["image"]          # a PIL image
plans[3]["record"]         # the nodes and relationships it is drawn from
plans[3]["conversations"]  # one question and its caption
```

## Data format

| field | type | description |
|---|---|---|
| `id` | string | The plan's seed, padded to 7 digits. |
| `image` | Image | A square grayscale PNG, black on white, drawn from the record alone, at the size its source was drawn; `metadata.json` gives it. |
| `record` | struct | The plan's nodes and relationships, described [below](#the-record). |
| `conversations` | list of {`from`, `value`} | One human question and one `gpt` answer. |

```json
{"id": "0000003",
 "image": "<PNG>",
 "record": {"nodes": ["…"], "relationships": ["…"]},
 "conversations": [
   {"from": "human", "value": "<image>\nGive a brief description of the image."},
   {"from": "gpt", "value": "a tall layout comprising a few doors, multiple exterior walls, a handful of internal walls, the front door facing the right and some outer windows."}]}
```

LLaVA's datasets ship their images in a zip and name each in its `image` field. Here the image is in the
row, so the dataset viewer shows it and nothing needs unpacking. For training code that expects the
original layout, write each image to `{id}.png` and set `image` to that name.

## The record

Every row holds the record its plan was generated with, and its drawing and answers follow from that
record alone.

```json
{"nodes": [{"class": "outside wall", "points": [[124.0, 90.0], [220.0, 90.0]]}, "…"],
 "relationships": [{"type": "joined", "nodes": [0, 1]}, "…"]}
```

- A **node** has a class and its points, in pixels of the image, x from the left and y from the top.
  The plan's own nodes come first: walls and openings (`outside wall`, `inside wall`, `door`,
  `outside door`, `window`), each the two ends of its segment. Then its rooms (`living`, `kitchen`,
  `bedroom`, `bathroom`, `storage`, `balcony`), which have no points (`null`). Then its furniture (`bed`,
  `sofa`, `toilet` …), each the corners of the box of its ink, back-left then front-right.
- A **relationship** has a type and the two nodes it links, as positions in `nodes`. `joined` links two
  walls that share an end, `in` links an opening to the wall it stands in, opening first, and `borders`
  links a wall or opening to a room beside it, room second. Furniture has no relationships: an item's
  room is the one whose walls enclose it.

The format is the one of
[synthetic-floorplans-for-transcription](https://huggingface.co/datasets/benikm91/synthetic-floorplans-for-transcription),
whose card describes it in full.

## Questions

Each question is one of LLaVA's 16 prompts for a detailed description, each with `<image>` before and
after it. The plan with seed `s` gets question `s mod 32`, so all of them are asked equally often.

## Captions

A caption describes the plan as a flat's listing. All word choices and the order of its sentences come
from a random generator seeded by the plan, so a plan always gets the same caption. The shares below
were measured on the 5,000 validation plans.

**The opening sentence** counts the rooms and lists them, balconies among them, in a shuffled order: "A
five-room flat with two bedrooms, a balcony, a kitchen, a living room and a bathroom." Every room counts
except balconies, as listings do. Plans have from 1 to 10 rooms, most of them 4 to 8. The plan is called
what the drawing shows, "a five-room floor plan", "a line drawing of a five-room floor plan", "a
five-room apartment layout" …, or the flat it is, "a five-room apartment".

**A sentence per room**, balconies excepted, names the room first and then says, in a shuffled order:

- **its furniture.** Each item is the room whose walls enclose the middle of its box. Furniture is never
  counted: a class the room holds more than one of is named in the plural ("has a bed, nightstands and a
  wardrobe"). A kitchen counter, sink, hob or fridge in the living room is said apart, as an open
  kitchen: "has an open kitchen with a sink and a hob".
- **its windows and the way they face.** A window faces where the outside is, so a window in a facade set
  back into the plan faces the way it opens wherever it lies: "has a window facing the top", "has
  windows towards the left and bottom". A room without windows says so, "has no windows": half the
  bathrooms, a third of the living rooms and 5% of the bedrooms have none.
- **the balcony it opens onto**, with the balcony's furniture: "opens onto a balcony with a bistro table
  and plants". A balcony opens off the living room or a bedroom.
- **a bedroom's own bathroom**, the one a door leads into from it: "has an ensuite bathroom".

What is said of a room comes in one run, set apart by commas ("has no windows, opens onto a balcony, and
has a bed and a desk"), or the first and then the rest ("has a bed and a desk; it also has no windows").

**The entrance** has a sentence of its own: the room it opens into, always the living room, and the way it
faces, as the windows do: "The entrance is in the living room and faces the left."

The room sentences and the entrance's come in a shuffled order. Several rooms of one kind are told apart
only by their order in the caption: "a bedroom", "another bedroom", "a third bedroom".

**Synonyms:** many classes have several names, such as "living room" and "living area", or "wardrobe" and
"closet". A caption calls a class the same throughout. An evaluation should map them back to their class.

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

- The plans are generated, and all their walls are horizontal or vertical. Real floor plans are more
  varied, and the drawings carry no text or dimensions.
- Rooms of one kind are not told apart by where they lie or how large they are.
- Captions say which way windows and the entrance face, never where in the plan they lie.
- Details of the drawn furniture that the record does not hold, such as a single or double bed or the
  chairs around a table, are not described.

## Regenerating

The set is built with the `instruction-tuning` branch of
[synthetic-floorplans-for-transcription](https://github.com/jotamunz/synthetic-floorplans-for-transcription/tree/instruction-tuning):
the plans from their seeds, then the captions. A seed always gives the same plan. Questions and words
are in `captioning_config/captioning_vocabulary.json`, and the names of the classes in
`captioning_config/shared_vocabulary.json`.

```bash
./build_synthetic.sh ./synthetic-rooms 256 4
./build_captioning.sh ./synthetic-rooms ./captioning
```

## License

CC BY 4.0, as synthetic-floorplans-for-transcription.
