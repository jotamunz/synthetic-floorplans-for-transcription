"""The facts a plan's record implies, beyond what it lists: which way each node runs, where it lies and the
facade it is on, how many walls the drawing shows and how many pieces the record holds, how the plan is
shaped and which way its entrance faces. Every set that describes a plan, its captions and its questions,
says these facts in words, and takes them from here so that all of them mean the same by them.

The facts are numbers, each the index of its words in the vocabularies:

- a node's direction: 0 horizontal, 1 vertical;
- where a node lies: row 0 not clear, 1 top, 2 bottom; column 0 not clear, 1 left, 2 right;
- the plan's shape: 0 not evident, 1 square, 2 wide, 3 tall;
- the way the entrance faces, and the facade a node is on: 0 top, 1 bottom, 2 left, 3 right.

Where a node lies and which way it faces are two facts: an entrance in a facade set back into the plan
can lie in its top half and face the bottom. The image's y runs downwards, so the top is where y is
smaller.

A wall is a straight wall as the drawing shows it; a wall segment is a piece of one as the record holds
it, ended wherever another wall meets it. The record's classes name its pieces, so a node of class
'outside wall' is an outside wall segment. `entities` holds the record's nodes, its segments among them,
`walls` the walls the drawing shows, and `counts` counts both.

    facts = Facts(record)
    facts.counts["outside wall"]            # 16 walls, as the drawing shows them
    facts.counts["outside wall segment"]    # 23 pieces, as the record holds them
    facts.walls[3].direction    # 1, vertical, a whole wall
    facts.openings_by_wall[3]   # Counter({'window': 2}), the openings standing in it
    facts.openings_by_room[0]   # Counter({'door': 3, 'window': 2}), the openings of a room's walls
    facts.entities[12].row      # 1, the top
    facts.entrance              # 1, facing the bottom
    facts.facades[12]           # 2, on the left facade; None for a node in no facade
    facts.shape                 # 2, wide
"""

from collections import Counter
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import shapely
from shapely.geometry import LineString

#: How far the central band reaches from the plan's middle along each axis, as a share of the plan's size
#: along it. A node lies on a side only if all of it is past the band, so one crossing the middle does not.
CLEAR = 0.1

#: How many times longer one side of the outline may be than the other for it to be evidently square,
#: and must be at least for it to be evidently wide or tall; in between, its shape is not evident.
SQUARE = 1.1
ELONGATED = 1.5

#: The class of the plan's entrance, and the classes of its walls.
ENTRANCE = "outside door"
WALLS = ("outside wall", "inside wall")
#: The classes of the nodes in the plan's facades: its outside walls and the openings in them.
FACADE = ("outside wall", "outside door", "window")


@dataclass(frozen=True)
class Entity:
    """A node of the record, or a wall as the drawing shows it, with the way it runs and where it lies. Its
    kind is its class as the record names it: a node of class 'outside wall' is a segment, an entity of
    `Facts.walls` of that kind the whole wall."""
    kind: str
    direction: int
    row: int
    column: int


def side(start: float, end: float, low: float, high: float) -> int:
    """Which side of the plan a stretch from `start` to `end` is clearly on, along one axis running from
    `low` to `high`: 1 before the central band, 2 after it, 0 when any of it is in the band."""
    band = CLEAR * (high - low)
    centre = (low + high) / 2
    if max(start, end) < centre - band:
        return 1
    if min(start, end) > centre + band:
        return 2
    return 0


def join_walls(record: dict, kind: str) -> list:
    """The walls of a class as the drawing shows them, each as its two ends. The record ends a wall wherever
    another meets it, so that walls are joined where they share an end; a wall joins the segments of a
    class that carry on along the same line from where one ends, as the drawing shows them, one wall."""
    pieces = sorted((y0 == y1, y0 if y0 == y1 else x0, min(x0, x1) if y0 == y1 else min(y0, y1),
                     max(x0, x1) if y0 == y1 else max(y0, y1))
                    for node in record["nodes"] if node["class"] == kind for (x0, y0), (x1, y1) in [node["points"]])
    walls = []
    for at, (horizontal, line, start, end) in enumerate(pieces):
        # A segment carries on the wall before it if the segment before it on the same line ends where it starts.
        before = pieces[at - 1] if at else None
        if before and before[0] == horizontal and before[1] == line and before[3] == start:
            walls[-1][3] = end
        else:
            walls.append([horizontal, line, start, end])
    return [[[start, line], [end, line]] if horizontal else [[line, start], [line, end]]
            for horizontal, line, start, end in walls]


class Facts:
    """The facts of one record, each worked out the first time it is asked for."""

    def __init__(self, record: dict):
        self.record = record

    @cached_property
    def outline(self) -> np.ndarray:
        """The ends of the plan's outside walls."""
        return np.array([point for node in self.record["nodes"] if node["class"] == "outside wall"
                         for point in node["points"]])

    @cached_property
    def bounds(self) -> tuple:
        """The lowest and highest x and y of the plan's outside walls."""
        return self.outline.min(axis=0), self.outline.max(axis=0)

    def entity(self, kind: str, points: list) -> Entity:
        """A stretch of the plan, with the way it runs and where it lies. One that is tilted, as a predicted
        node can be, runs the way it spans further."""
        low, high = self.bounds
        (x0, y0), (x1, y1) = points
        return Entity(kind, int(abs(y1 - y0) > abs(x1 - x0)), side(y0, y1, low[1], high[1]), side(x0, x1, low[0], high[0]))

    @cached_property
    def entities(self) -> list:
        """Every node, in the record's order; a wall's is a wall segment."""
        return [self.entity(node["class"], node["points"]) for node in self.record["nodes"]]

    @cached_property
    def walls(self) -> list:
        """Every wall as the drawing shows it, outside walls first, each of them along its whole length."""
        return [self.entity(kind, points) for kind in WALLS for points in join_walls(self.record, kind)]

    @cached_property
    def holders(self) -> dict:
        """The wall segment every opening stands in, by their positions in the record: its `in` relationship,
        which names the opening first."""
        return {opening: segment for relationship in self.record["relationships"] if relationship["type"] == "in"
                for opening, segment in [relationship["nodes"]]}

    @cached_property
    def segment_walls(self) -> dict:
        """The wall of `walls` every wall segment is a piece of, by the segment's position in the record and
        the wall's in `walls`: the wall of its class on its line whose ends reach past both of its own."""
        joined = [(kind, points) for kind in WALLS for points in join_walls(self.record, kind)]
        found = {}
        for at, node in enumerate(self.record["nodes"]):
            if node["class"] not in WALLS:
                continue
            (x0, y0), (x1, y1) = node["points"]
            for index, (kind, ((a, b), (c, d))) in enumerate(joined):
                horizontal = y0 == y1 and b == d == y0 and a <= min(x0, x1) and max(x0, x1) <= c
                vertical = x0 == x1 and a == c == x0 and b <= min(y0, y1) and max(y0, y1) <= d
                if kind == node["class"] and (horizontal or vertical):
                    found[at] = index
                    break
        return found

    @cached_property
    def openings_by_segment(self) -> dict:
        """How many openings of each class stand in every wall segment, by the segment's position in the
        record; a segment with none is left out."""
        found = {}
        for opening, segment in self.holders.items():
            found.setdefault(segment, Counter())[self.record["nodes"][opening]["class"]] += 1
        return found

    @cached_property
    def openings_by_wall(self) -> dict:
        """How many openings of each class stand in every wall as the drawing shows it, by its position in
        `walls`: those of all its segments; a wall with none is left out."""
        found = {}
        for segment, openings in self.openings_by_segment.items():
            found.setdefault(self.segment_walls[segment], Counter()).update(openings)
        return found

    @cached_property
    def room_outlines(self) -> list:
        """Every room, balconies among them, as a polygon: the areas all walls enclose. The record runs a wall
        through its doors and windows, so the walls alone close every room."""
        walls = [LineString(node["points"]) for node in self.record["nodes"] if node["class"] in WALLS]
        return list(shapely.get_parts(shapely.polygonize(walls)))

    @cached_property
    def opening_rooms(self) -> dict:
        """The rooms every opening opens into, by the opening's position in the record and the rooms' in
        `room_outlines`: those a pixel to either side of its middle. A door opens into two rooms, and a
        window or the entrance into one, the other side being outside."""
        found = {}
        for at, node in enumerate(self.record["nodes"]):
            if node["class"] in WALLS:
                continue
            (x0, y0), (x1, y1) = node["points"]
            middle_x, middle_y = (x0 + x1) / 2, (y0 + y1) / 2
            across = [(0, -1), (0, 1)] if y0 == y1 else [(-1, 0), (1, 0)]
            found[at] = [room for dx, dy in across for room, outline in enumerate(self.room_outlines)
                         if shapely.contains_xy(outline, middle_x + dx, middle_y + dy)]
        return found

    @cached_property
    def openings_by_room(self) -> list:
        """How many openings of each class every room has, in the order of `room_outlines`: those in its
        walls."""
        found = [Counter() for _ in self.room_outlines]
        for at, rooms in self.opening_rooms.items():
            for room in rooms:
                found[room][self.record["nodes"][at]["class"]] += 1
        return found

    @cached_property
    def counts(self) -> Counter:
        """How many of each kind the plan has: of every class as many as the record holds, except walls,
        which are counted both ways, 'outside wall' as the drawing shows them and 'outside wall segment'
        as the record holds them, and the same for inside walls."""
        counts = Counter(node["class"] for node in self.record["nodes"])
        for kind in WALLS:
            counts[f"{kind} segment"] = counts[kind]
            counts[kind] = sum(wall.kind == kind for wall in self.walls)
        return counts

    def count_by_direction(self, kind: str, direction: int) -> int:
        """How many of a kind run one way, 0 horizontal or 1 vertical, by its name in `counts`: walls as
        the drawing shows them, anything else, wall segments among them, as the record holds them."""
        if kind in WALLS:
            return sum(wall.kind == kind and wall.direction == direction for wall in self.walls)
        node_class = kind.removesuffix(" segment")
        return sum(entity.kind == node_class and entity.direction == direction for entity in self.entities)

    @cached_property
    def rooms(self) -> int:
        """How many rooms the plan has, balconies among them. The generator gives every room but the living
        room one door, into it from the room it opens off, so a plan has one room more than doors."""
        return self.counts["door"] + 1

    @cached_property
    def shape(self) -> int:
        """How the plan's outline lies, measured on the box around its outside walls."""
        width, height = np.ptp(self.outline, axis=0)
        if max(width, height) <= SQUARE * min(width, height):
            return 1
        if width >= ELONGATED * height:
            return 2
        if height >= ELONGATED * width:
            return 3
        return 0

    @cached_property
    def footprint(self):
        """The area inside the plan: its outside walls joined into polygons."""
        walls = [LineString(node["points"]) for node in self.record["nodes"] if node["class"] == "outside wall"]
        return shapely.union_all(shapely.get_parts(shapely.polygonize(walls)))

    @cached_property
    def outline_corners(self) -> int:
        """How many corners the plan's outline has: the places along the footprint's edge where it turns,
        outwards or inwards. Where outside walls carry on straight, or an inside wall meets one, it does not."""
        corners = 0
        for part in shapely.get_parts(self.footprint):
            points = np.array(part.exterior.coords[:-1])
            before, after = points - np.roll(points, 1, axis=0), np.roll(points, -1, axis=0) - points
            corners += int(np.count_nonzero(before[:, 0] * after[:, 1] - before[:, 1] * after[:, 0]))
        return corners

    @cached_property
    def walls_meeting_facades(self) -> list:
        """Which facades every inside wall meets, in the order of `walls`: the facades of the outside wall
        segments any of its segments is joined to; none for an outside wall."""
        found = [set() for _ in self.walls]
        nodes = self.record["nodes"]
        for relationship in self.record["relationships"]:
            if relationship["type"] != "joined":
                continue
            for inside, outside in (relationship["nodes"], relationship["nodes"][::-1]):
                if nodes[inside]["class"] == "inside wall" and nodes[outside]["class"] == "outside wall":
                    found[self.segment_walls[inside]].add(self.facades[outside])
        return found

    def facing(self, points: list) -> int:
        """Which way a node in the plan's facade faces, where the outside is.

        A horizontal node faces the top or the bottom, a vertical one the left or the right; which of the
        two, by where the outside is: the footprint lies on the other side of it. So a node in a facade set
        back into the plan faces the way it opens, wherever in the plan it lies.
        """
        (x0, y0), (x1, y1) = points
        middle_x, middle_y = (x0 + x1) / 2, (y0 + y1) / 2
        # A pixel past the node towards the top, or the left: inside the footprint, it faces the other way.
        if y0 == y1:
            return 1 if shapely.contains_xy(self.footprint, middle_x, middle_y - 1) else 0
        return 3 if shapely.contains_xy(self.footprint, middle_x - 1, middle_y) else 2

    @cached_property
    def facades(self) -> list:
        """The facade every node is on, in the record's order: the way it faces for an outside wall
        segment and the openings in them, None for any other node."""
        return [self.facing(node["points"]) if node["class"] in FACADE else None for node in self.record["nodes"]]

    @cached_property
    def entrance(self) -> int | None:
        """Which way the plan's entrance faces; None unless the plan has exactly one."""
        doors = [node["points"] for node in self.record["nodes"] if node["class"] == ENTRANCE]
        if len(doors) != 1:
            return None
        return self.facing(doors[0])
