"""Symmetries of redstone layouts, for search deduplication and solver symmetry breaking.

Translations, reflections along x or z and quarter turns about the vertical axis map a layout to
one with the same signal netlist. (Only the game's update order can tell them apart, and circuits
that depend on it are rejected elsewhere.) Vertical flips are not symmetries: dust needs a floor.
"""
from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import product
from typing import TYPE_CHECKING

from ..core.circuit import Circuit
from ..core.spec import PortSpec
from ..core.types import DIR_VECTORS, BlockState, Coord, Direction

if TYPE_CHECKING:
    from .quotient import Lattice

_BY_VECTOR = {v: d for d, v in DIR_VECTORS.items()}


@dataclass(frozen=True)
class Transform:
    """Reflect (``x -> -x`` and/or ``z -> -z``), then turn clockwise ``turns`` times, then shift."""

    mirror_x: bool = False
    mirror_z: bool = False
    turns: int = 0
    shift: Coord = (0, 0, 0)

    def vector(self, v: Coord) -> Coord:
        x, y, z = v
        if self.mirror_x:
            x = -x
        if self.mirror_z:
            z = -z
        for _ in range(self.turns % 4):
            x, z = -z, x
        return (x, y, z)

    def coord(self, c: Coord) -> Coord:
        x, y, z = self.vector(c)
        return (x + self.shift[0], y + self.shift[1], z + self.shift[2])

    def direction(self, d: Direction) -> Direction:
        return _BY_VECTOR[self.vector(DIR_VECTORS[d])]

    def block(self, b: BlockState) -> BlockState:
        d = self.direction(b.direction)
        return b if d is b.direction else b.model_copy(update={"direction": d})

    def circuit(self, c: Circuit) -> Circuit:
        return Circuit(name=c.name, metadata=dict(c.metadata),
                       blocks={self.coord(p): self.block(b) for p, b in c.blocks.items()})

    def ports(self, ports: Iterable[PortSpec]) -> list[PortSpec]:
        return [p.model_copy(update={"coord": self.coord(p.coord)}) for p in ports]


#: the eight ways to put a layout down (four turns, with and without a reflection)
ORIENTATIONS: tuple[Transform, ...] = (
    Transform(), Transform(turns=1), Transform(turns=2), Transform(turns=3),
    Transform(mirror_x=True), Transform(mirror_z=True),
    Transform(mirror_x=True, turns=1), Transform(mirror_x=True, turns=3))
GROUPS: dict[str, tuple[Transform, ...]] = {
    "translation": ORIENTATIONS[:1],
    "mirror": (Transform(), Transform(mirror_x=True), Transform(mirror_z=True), Transform(turns=2)),
    "rotation": ORIENTATIONS[:4],
    "full": ORIENTATIONS,
}


def _block_code(b: BlockState) -> tuple[int, str, int, bool]:
    return (int(b.block_type), b.direction.value, b.delay, b.dust_dot)


def _form(circuit: Circuit, ports: Sequence[tuple[str, Coord]], t: Transform) -> tuple[tuple, Coord]:
    cells = [t.vector(c) for c in circuit.blocks] or [(0, 0, 0)]
    lo = tuple(min(c[i] for c in cells) for i in range(3))
    down = lambda c: tuple(a - b for a, b in zip(t.vector(c), lo))  # noqa: E731
    blocks = tuple(sorted((down(c), _block_code(t.block(b))) for c, b in circuit.blocks.items()))
    return (blocks, tuple((n, down(c)) for n, c in ports)), (-lo[0], -lo[1], -lo[2])


def _port_list(ports: Iterable[PortSpec] | Mapping[str, Coord]) -> list[tuple[str, Coord]]:
    items = ports.items() if isinstance(ports, Mapping) else ((p.name, p.coord) for p in ports)
    return sorted(items)


def canonical_form(circuit: Circuit, ports: Iterable[PortSpec] | Mapping[str, Coord] = (),
                   group: str = "full") -> tuple[Circuit, Transform]:
    """Smallest equivalent layout (minimum corner at the origin) and the transform that gives it.

    ``ports`` are carried along, so layouts with different port positions stay distinct.
    """
    plist = _port_list(ports)
    best = min(GROUPS[group], key=lambda t: _form(circuit, plist, t)[0])
    t = Transform(best.mirror_x, best.mirror_z, best.turns, _form(circuit, plist, best)[1])
    return t.circuit(circuit), t


def canonical_key(circuit: Circuit, ports: Iterable[PortSpec] | Mapping[str, Coord] = (),
                  group: str = "full") -> tuple:
    """Hashable key that is equal exactly for layouts related by the chosen symmetry group."""
    plist = _port_list(ports)
    return min(_form(circuit, plist, t)[0] for t in GROUPS[group])


def box_symmetries(dims: Coord, lattice: "Lattice | None" = None) -> list[Transform]:
    """Non-trivial symmetries that map the box ``0..dims-1`` (and the lattice, if given) to itself."""
    out = []
    for t in ORIENTATIONS[1:]:
        corner = t.vector((dims[0] - 1, dims[1] - 1, dims[2] - 1))
        if tuple(abs(v) + 1 for v in corner) != tuple(dims):
            continue
        full = Transform(t.mirror_x, t.mirror_z, t.turns, (max(0, -corner[0]), 0, max(0, -corner[2])))
        if lattice is not None and type(lattice)([t.vector(b) for b in lattice.basis]) != lattice:
            continue
        out.append(full)
    return out


def voxels(dims: Coord) -> Iterator[Coord]:
    return product(range(dims[0]), range(dims[1]), range(dims[2]))  # type: ignore[return-value]


def voxel_permutation(dims: Coord, t: Transform) -> dict[Coord, Coord]:
    """Where a box symmetry sends each voxel (for lex-leader constraints)."""
    return {c: t.coord(c) for c in voxels(dims)}


def is_lex_leader(circuit: Circuit, dims: Coord, lattice: "Lattice | None" = None) -> bool:
    """True when no box symmetry gives a smaller block-code sequence; exactly one layout per
    orbit passes (ties are self-symmetric layouts)."""
    def seq(c: Circuit) -> list[tuple]:
        return [_block_code(c.get(v)) for v in voxels(dims)]

    here = seq(circuit)
    return all(here <= seq(t.circuit(circuit)) for t in box_symmetries(dims, lattice))


def port_placements(dims: Coord, choices: Mapping[str, Iterable[Coord]],
                    lattice: "Lattice | None" = None, interchangeable: Sequence[Sequence[str]] = ()) -> list[dict[str, Coord]]:
    """One representative per symmetry class of port placements.

    ``choices`` lists the allowed voxels per port, ports never share a voxel. Names listed together
    in ``interchangeable`` may be swapped freely (e.g. the operands of an adder).
    """
    names = sorted(choices)
    syms = [Transform(), *box_symmetries(dims, lattice)]
    allowed = {n: set(choices[n]) for n in names}

    def key(p: Mapping[str, Coord]) -> tuple:
        p = dict(p)
        for grp in interchangeable:
            for n, c in zip(sorted(grp), sorted(p[n] for n in grp)):
                p[n] = c
        return tuple(p[n] for n in names)

    out: dict[tuple, dict[str, Coord]] = {}
    for combo in product(*(sorted(allowed[n]) for n in names)):
        if len(set(combo)) < len(combo):
            continue
        place = dict(zip(names, combo))
        images = [{n: t.coord(c) for n, c in place.items()} for t in syms]
        orbit = min(key(i) for i in images if all(i[n] in allowed[n] for n in names))
        out.setdefault(orbit, place)
    return list(out.values())
