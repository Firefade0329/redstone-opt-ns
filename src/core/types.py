"""Basic vocabulary: blocks, directions, coordinates.

Axes follow the game: +x east, +y up, +z south.
"""
from __future__ import annotations

from enum import Enum, IntEnum

from pydantic import BaseModel, ConfigDict, model_validator


class BlockType(IntEnum):
    AIR = 0
    SOLID = 1
    GLASS = 2
    SLAB_TOP = 3
    DUST = 4
    TORCH = 5
    REPEATER = 6
    COMP_CMP = 7
    COMP_SUB = 8
    TARGET = 9
    RS_BLOCK = 10


class Direction(str, Enum):
    N = "N"
    S = "S"
    E = "E"
    W = "W"
    U = "U"
    D = "D"


Coord = tuple[int, int, int]

HORIZONTAL_DIRS: tuple[Direction, ...] = (Direction.N, Direction.S, Direction.E, Direction.W)
CARDINAL_6_DIRS: tuple[Direction, ...] = (*HORIZONTAL_DIRS, Direction.U, Direction.D)

DIR_VECTORS: dict[Direction, Coord] = {
    Direction.N: (0, 0, -1),
    Direction.S: (0, 0, 1),
    Direction.E: (1, 0, 0),
    Direction.W: (-1, 0, 0),
    Direction.U: (0, 1, 0),
    Direction.D: (0, -1, 0),
}
_OPPOSITE = {
    Direction.N: Direction.S, Direction.S: Direction.N,
    Direction.E: Direction.W, Direction.W: Direction.E,
    Direction.U: Direction.D, Direction.D: Direction.U,
}
_LEFT = {Direction.N: Direction.W, Direction.W: Direction.S, Direction.S: Direction.E, Direction.E: Direction.N}
_RIGHT = {v: k for k, v in _LEFT.items()}

DIODES = frozenset({BlockType.REPEATER, BlockType.COMP_CMP, BlockType.COMP_SUB})
COMPARATORS = frozenset({BlockType.COMP_CMP, BlockType.COMP_SUB})
#: blocks that carry a time-varying state of their own
TIMED = frozenset({BlockType.TORCH, *DIODES})
#: blocks counted as redstone parts in cost reports
ACTIVE = frozenset({BlockType.DUST, BlockType.TARGET, BlockType.RS_BLOCK, *TIMED})


def add_coord(a: Coord, b: Coord) -> Coord:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def sub_coord(a: Coord, b: Coord) -> Coord:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def offset_coord(c: Coord, d: Direction, steps: int = 1) -> Coord:
    v = DIR_VECTORS[d]
    return (c[0] + v[0] * steps, c[1] + v[1] * steps, c[2] + v[2] * steps)


def opposite_dir(d: Direction) -> Direction:
    return _OPPOSITE[d]


def left_dir(d: Direction) -> Direction:
    """Horizontal direction to the left when looking along ``d``."""
    return _LEFT[d]


def right_dir(d: Direction) -> Direction:
    return _RIGHT[d]


def mirror_dir(d: Direction, axis: str) -> Direction:
    """Mirror along ``axis``: ``"x"`` swaps E/W, ``"z"`` swaps N/S."""
    if axis == "x" and d in (Direction.E, Direction.W):
        return _OPPOSITE[d]
    if axis == "z" and d in (Direction.N, Direction.S):
        return _OPPOSITE[d]
    if axis not in ("x", "z"):
        raise ValueError(f"mirror axis must be 'x' or 'z', got {axis!r}")
    return d


class BlockState(BaseModel):
    """One placed block.

    ``direction`` is the OUTPUT direction for repeaters/comparators and the direction pointing
    away from the host for torches (``U`` = standing). It is ``U`` for everything else.
    """

    model_config = ConfigDict(frozen=True)

    block_type: BlockType = BlockType.AIR
    direction: Direction = Direction.U
    delay: int = 1
    dust_dot: bool = False

    @model_validator(mode="after")
    def _check(self) -> "BlockState":
        t, d = self.block_type, self.direction
        if t in DIODES and d not in HORIZONTAL_DIRS:
            raise ValueError(f"{t.name} needs a horizontal direction, got {d.value}")
        if t is BlockType.TORCH and d is Direction.D:
            raise ValueError("a torch cannot hang from a ceiling")
        if t not in TIMED and d is not Direction.U:
            raise ValueError(f"{t.name} has no direction; leave it at U")
        if not 1 <= self.delay <= 4:
            raise ValueError("repeater delay must be 1..4")
        if t is not BlockType.REPEATER and self.delay != 1:
            raise ValueError(f"{t.name} has no delay setting")
        if self.dust_dot and t is not BlockType.DUST:
            raise ValueError("dust_dot only applies to DUST")
        return self


AIR = BlockState()


def block(kind: BlockType | str, direction: Direction | str = Direction.U, delay: int = 1,
          dot: bool = False) -> BlockState:
    """Short constructor: ``block("REPEATER", "E", 2)``."""
    t = BlockType[kind] if isinstance(kind, str) else BlockType(kind)
    return BlockState(block_type=t, direction=Direction(direction), delay=delay, dust_dot=dot)
