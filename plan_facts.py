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

The rooms are nodes without points; what each holds is read off the `borders` relationships: the walls
that close it, the windows it has, the balconies it opens onto and the furniture inside it.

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
    facts.room_furniture[44]    # Counter({'nightstand': 2, 'bed': 1}), the furniture of a room
    facts.room_windows[44]      # [0, 2], a window facing the top and one facing the left
    facts.room_balconies[42]    # [48], the balconies a room opens onto
    facts.room_ensuites[44]     # [47], a bedroom's own bathroom
    facts.entrance_room         # 42, the room the entrance opens into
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
#: The classes of the plan's own nodes, its walls and openings; and the kinds of its rooms, nodes without
#: points. Any other node with points is an item of furniture.
PLAN = ("outside wall", "inside wall", "door", "outside door", "window")
ROOMS = ("living", "kitchen", "bedroom", "bathroom", "storage", "balcony")


@dataclass(frozen=True)
class Entity:
    """A node of the record, or a wall as the drawing shows it, with the way it runs and where it lies. Its
    kind is its class as the record names it: a node of class 'outside wall' is a segment, an entity of
    `Facts.walls` of that kind the whole wall. A room or an item of furniture runs no way: its direction
    is None."""
    kind: str
    direction: int | None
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
        """Every node, in the record's order; a wall's is a wall segment. Only the plan's walls and openings
        run a way. An item of furniture lies where its box does. A room, which has no points, lies where
        the middle of `room_boxes` does: rooms are large, and placed by all of their box few would be
        clearly on a side. A room that borders nothing lies nowhere in particular."""
        low, high = self.bounds
        found = []
        for at, node in enumerate(self.record["nodes"]):
            if node.get("points") is None:
                box = self.room_boxes.get(at)
                if box is None:
                    found.append(Entity(node["class"], None, 0, 0))
                else:
                    (x0, y0), (x1, y1) = box
                    middle_x, middle_y = (x0 + x1) / 2, (y0 + y1) / 2
                    found.append(Entity(node["class"], None, side(middle_y, middle_y, low[1], high[1]),
                                        side(middle_x, middle_x, low[0], high[0])))
                continue
            entity = self.entity(node["class"], node["points"])
            found.append(entity if node["class"] in PLAN else Entity(entity.kind, None, entity.row, entity.column))
        return found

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
    def rooms_of(self) -> dict:
        """The rooms every wall and opening borders, by their positions in the record: its `borders`
        relationships, which name the wall or opening first. An inside wall or a door borders two rooms,
        an outside wall, a window or the entrance one."""
        found = {}
        for relationship in self.record["relationships"]:
            if relationship["type"] == "borders":
                piece, room = relationship["nodes"]
                found.setdefault(piece, []).append(room)
        return found

    @cached_property
    def room_boxes(self) -> dict:
        """The box around the walls and openings every room borders, as its lowest and highest corner, by
        the room's position in the record; a room that borders none is left out. Unlike `room_shapes`, it
        needs no closed outline, so a predicted room whose walls do not close still has one."""
        nodes = self.record["nodes"]
        points = {}
        for piece, rooms in self.rooms_of.items():
            if nodes[piece]["class"] not in PLAN or nodes[piece].get("points") is None:
                continue
            for room in rooms:
                points.setdefault(room, []).extend(nodes[piece]["points"])
        return {room: (np.min(found, axis=0).tolist(), np.max(found, axis=0).tolist()) for room, found in points.items()}

    @cached_property
    def room_nodes(self) -> list:
        """The positions in the record of the plan's rooms, balconies among them, in its order."""
        return [at for at, node in enumerate(self.record["nodes"]) if node["class"] in ROOMS]

    @cached_property
    def room_shapes(self) -> dict:
        """Every room as a polygon, by its position in the record: the area the walls it borders close."""
        nodes = self.record["nodes"]
        walls = {room: [] for room in self.room_nodes}
        for piece, rooms in self.rooms_of.items():
            if nodes[piece]["class"] in WALLS:
                for room in rooms:
                    walls.setdefault(room, []).append(LineString(nodes[piece]["points"]))
        return {room: shapely.union_all(shapely.get_parts(shapely.polygonize(lines))) for room, lines in walls.items()}

    @cached_property
    def room_windows(self) -> dict:
        """The way each window of every room faces, by the room's position in the record, in the record's
        order of the windows; a room without windows has none."""
        found = {room: [] for room in self.room_nodes}
        for at, node in enumerate(self.record["nodes"]):
            if node["class"] == "window":
                for room in self.rooms_of.get(at, []):
                    found.setdefault(room, []).append(self.facing(node["points"]))
        return found

    @cached_property
    def room_furniture(self) -> dict:
        """How many items of each class of furniture every room has, by its position in the record: those
        whose box has its middle in the room. The record does not link furniture to rooms; an item's room
        is the one whose walls enclose it."""
        found = {room: Counter() for room in self.room_nodes}
        for node in self.record["nodes"]:
            if node["class"] in PLAN or node["class"] in ROOMS or "points" not in node:
                continue
            (x0, y0), (x1, y1) = node["points"]
            for room, shape in self.room_shapes.items():
                if shapely.contains_xy(shape, (x0 + x1) / 2, (y0 + y1) / 2):
                    found.setdefault(room, Counter())[node["class"]] += 1
                    break
        return found

    @cached_property
    def room_doors(self) -> dict:
        """The rooms every room has a door into, by the positions in the record of both: those a door
        between them borders."""
        nodes = self.record["nodes"]
        found = {room: [] for room in self.room_nodes}
        for at, node in enumerate(nodes):
            rooms = self.rooms_of.get(at, [])
            if node["class"] == "door" and len(rooms) == 2:
                for room, other in (rooms, rooms[::-1]):
                    found.setdefault(room, []).append(other)
        return found

    def doors_into(self, room: int, kind: str) -> list:
        """The rooms of a kind a room has a door into, by their positions in the record."""
        return [other for other in self.room_doors.get(room, []) if self.record["nodes"][other]["class"] == kind]

    @cached_property
    def room_balconies(self) -> dict:
        """The balconies every room opens onto, by the positions in the record of both. A balcony opens off
        the living room or a bedroom."""
        return {room: self.doors_into(room, "balcony") for room in self.room_nodes
                if self.record["nodes"][room]["class"] != "balcony"}

    @cached_property
    def room_ensuites(self) -> dict:
        """The bathrooms every bedroom has a door into, its own, by the positions in the record of both;
        the plan's other bathrooms open off the living room."""
        return {room: self.doors_into(room, "bathroom") for room in self.room_nodes
                if self.record["nodes"][room]["class"] == "bedroom"}

    @cached_property
    def entrance_room(self) -> int | None:
        """The position in the record of the room the entrance opens into; None unless the plan has exactly
        one entrance, bordering one room."""
        doors = [at for at, node in enumerate(self.record["nodes"]) if node["class"] == ENTRANCE]
        if len(doors) != 1 or len(self.rooms_of.get(doors[0], [])) != 1:
            return None
        return self.rooms_of[doors[0]][0]

    @cached_property
    def entrance(self) -> int | None:
        """Which way the plan's entrance faces; None unless the plan has exactly one."""
        doors = [node["points"] for node in self.record["nodes"] if node["class"] == ENTRANCE]
        if len(doors) != 1:
            return None
        return self.facing(doors[0])
