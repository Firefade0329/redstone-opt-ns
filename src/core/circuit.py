"""A circuit is a sparse map from coordinates to blocks."""
from __future__ import annotations

import json
from typing import Any, Iterable, Mapping

from pydantic import BaseModel, Field, field_validator

from .types import ACTIVE, AIR, BlockState, BlockType, Coord, Direction, add_coord, mirror_dir

#: one-character codes used by ``from_layers`` / ``to_layers``
_GLYPH_TO_BLOCK: dict[str, tuple[BlockType, Direction, int]] = {
    ".": (BlockType.AIR, Direction.U, 1),
    "#": (BlockType.SOLID, Direction.U, 1),
    "G": (BlockType.GLASS, Direction.U, 1),
    "_": (BlockType.SLAB_TOP, Direction.U, 1),
    "+": (BlockType.DUST, Direction.U, 1),
    "X": (BlockType.TARGET, Direction.U, 1),
    "R": (BlockType.RS_BLOCK, Direction.U, 1),
}
_ARROWS = {"N": "^", "S": "v", "E": ">", "W": "<", "U": "u"}
_FROM_ARROW = {v: Direction(k) for k, v in _ARROWS.items()}
_KIND = {"t": BlockType.TORCH, "c": BlockType.COMP_CMP, "s": BlockType.COMP_SUB,
         "1": BlockType.REPEATER, "2": BlockType.REPEATER, "3": BlockType.REPEATER, "4": BlockType.REPEATER}


def glyph(b: BlockState) -> str:
    """Two-character text code of a block (``1>`` = repeater, delay 1, output east)."""
    t = b.block_type
    if t is BlockType.TORCH:
        return "t" + _ARROWS[b.direction.value]
    if t is BlockType.COMP_CMP:
        return "c" + _ARROWS[b.direction.value]
    if t is BlockType.COMP_SUB:
        return "s" + _ARROWS[b.direction.value]
    if t is BlockType.REPEATER:
        return str(b.delay) + _ARROWS[b.direction.value]
    if b.dust_dot:
        return "+."
    for g, (bt, _, _) in _GLYPH_TO_BLOCK.items():
        if bt is t:
            return g + g if t is not BlockType.AIR else ".."
    raise ValueError(t)


def parse_glyph(s: str) -> BlockState:
    s = s.strip()
    if s in ("+.",):
        return BlockState(block_type=BlockType.DUST, dust_dot=True)
    if s[0] in _GLYPH_TO_BLOCK and (len(s) == 1 or s[1] == s[0]):
        t, d, n = _GLYPH_TO_BLOCK[s[0]]
        return BlockState(block_type=t, direction=d, delay=n)
    if len(s) == 2 and s[0] in _KIND and s[1] in _FROM_ARROW:
        t = _KIND[s[0]]
        return BlockState(block_type=t, direction=_FROM_ARROW[s[1]],
                          delay=int(s[0]) if t is BlockType.REPEATER else 1)
    raise ValueError(f"unknown block code {s!r}")


class Circuit(BaseModel):
    name: str = "unnamed"
    blocks: dict[Coord, BlockState] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("blocks")
    @classmethod
    def _drop_air(cls, v: dict[Coord, BlockState]) -> dict[Coord, BlockState]:
        return {c: b for c, b in v.items() if b.block_type is not BlockType.AIR}

    # -- access -----------------------------------------------------------------------------
    def get(self, coord: Coord) -> BlockState:
        return self.blocks.get(coord, AIR)

    def set(self, coord: Coord, state: BlockState) -> None:
        if state.block_type is BlockType.AIR:
            self.blocks.pop(coord, None)
        else:
            self.blocks[coord] = state

    def non_air_coords(self) -> list[Coord]:
        return sorted(self.blocks)

    def bounding_box(self) -> tuple[Coord, Coord]:
        if not self.blocks:
            return (0, 0, 0), (0, 0, 0)
        cs = list(self.blocks)
        lo = tuple(min(c[i] for c in cs) for i in range(3))
        hi = tuple(max(c[i] for c in cs) for i in range(3))
        return lo, hi  # type: ignore[return-value]

    def size(self) -> Coord:
        lo, hi = self.bounding_box()
        return (hi[0] - lo[0] + 1, hi[1] - lo[1] + 1, hi[2] - lo[2] + 1) if self.blocks else (0, 0, 0)

    def bounding_volume(self) -> int:
        x, y, z = self.size()
        return x * y * z

    def component_count(self) -> int:
        return sum(1 for b in self.blocks.values() if b.block_type in ACTIVE)

    def block_count(self) -> int:
        return len(self.blocks)

    # -- transforms ---------------------------------------------------------------------------
    def translate(self, offset: Coord) -> "Circuit":
        return self._with({add_coord(c, offset): b for c, b in self.blocks.items()})

    def mirror(self, axis: str, pivot: int = 0) -> "Circuit":
        """Reflect along ``axis``; coordinate ``a`` goes to ``2*pivot - a``."""
        i = {"x": 0, "z": 2}[axis]

        def m(c: Coord) -> Coord:
            lc = list(c)
            lc[i] = 2 * pivot - lc[i]
            return tuple(lc)  # type: ignore[return-value]

        return self._with({m(c): b.model_copy(update={"direction": mirror_dir(b.direction, axis)})
                           for c, b in self.blocks.items()})

    def rotate_y(self, quarter_turns: int = 1) -> "Circuit":
        """Rotate clockwise seen from above (N -> E -> S -> W)."""
        nxt = {Direction.N: Direction.E, Direction.E: Direction.S, Direction.S: Direction.W,
               Direction.W: Direction.N, Direction.U: Direction.U}
        blocks = dict(self.blocks)
        for _ in range(quarter_turns % 4):
            blocks = {(-c[2], c[1], c[0]): b.model_copy(update={"direction": nxt[b.direction]})
                      for c, b in blocks.items()}
        return self._with(blocks)

    def merge(self, other: "Circuit", strict: bool = True) -> "Circuit":
        clash = [c for c in other.blocks if c in self.blocks and self.blocks[c] != other.blocks[c]]
        if strict and clash:
            raise ValueError(f"overlapping voxels: {sorted(clash)[:5]}")
        return self._with({**self.blocks, **other.blocks})

    def _with(self, blocks: dict[Coord, BlockState]) -> "Circuit":
        return Circuit(name=self.name, blocks=blocks, metadata=dict(self.metadata))

    # -- text formats ---------------------------------------------------------------------------
    @classmethod
    def from_layers(cls, layers: Iterable[str], name: str = "unnamed", origin: Coord = (0, 0, 0)) -> "Circuit":
        """Build from bottom-to-top text layers. Rows run north to south, columns west to east.

        Codes are separated by blanks, e.g. ``"## ##\\n1> ++"``.
        """
        blocks: dict[Coord, BlockState] = {}
        ox, oy, oz = origin
        for y, layer in enumerate(layers):
            rows = [r for r in layer.strip("\n").splitlines() if r.strip()]
            for z, row in enumerate(rows):
                for x, code in enumerate(row.split()):
                    b = parse_glyph(code)
                    if b.block_type is not BlockType.AIR:
                        blocks[(ox + x, oy + y, oz + z)] = b
        return cls(name=name, blocks=blocks)

    def to_layers(self) -> list[str]:
        lo, hi = self.bounding_box()
        return ["\n".join(" ".join(glyph(self.get((x, y, z))) for x in range(lo[0], hi[0] + 1))
                          for z in range(lo[2], hi[2] + 1)) for y in range(lo[1], hi[1] + 1)]

    def to_json(self) -> str:
        items = [[*c, b.block_type.name, b.direction.value, b.delay, int(b.dust_dot)]
                 for c, b in sorted(self.blocks.items())]
        return json.dumps({"name": self.name, "blocks": items, "metadata": self.metadata}, ensure_ascii=False)

    @classmethod
    def from_json(cls, data: str | Mapping[str, Any]) -> "Circuit":
        obj = json.loads(data) if isinstance(data, str) else data
        blocks = {(x, y, z): BlockState(block_type=BlockType[t], direction=Direction(d), delay=n, dust_dot=bool(dot))
                  for x, y, z, t, d, n, dot in obj["blocks"]}
        return cls(name=obj.get("name", "unnamed"), blocks=blocks, metadata=obj.get("metadata", {}))
