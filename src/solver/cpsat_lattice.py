"""Periodic worlds for the CP-SAT encoder.

A module is searched inside a box of voxels. The built world is the union of ``g(box)`` over a set of
placements ``g`` (translations by a lattice, plus a mirrored/glided partner for AB tilings). A voxel
outside the own copy is therefore still one of the box's structure variables, seen through ``g``.

Copies whose surroundings are images of each other need only one set of constraints. ``Tiling.reps``
lists one placement per class; it is just the identity unless copies A and B see different
neighbourhoods (an up/down staggered AB stack) or the world is a finite stack.
"""
from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from itertools import product

from ..core.circuit import Circuit
from ..core.spec import LatticeSpec, PortSpec
from ..core.types import Coord, Direction, mirror_dir


@dataclass(frozen=True)
class Placement:
    """``(x, y, z) -> (sx*x + ox, y + oy, sz*z + oz)`` with ``sx, sz`` in ``{1, -1}``."""

    sx: int = 1
    sz: int = 1
    offset: Coord = (0, 0, 0)

    def __call__(self, c: Coord) -> Coord:
        o = self.offset
        return (self.sx * c[0] + o[0], c[1] + o[1], self.sz * c[2] + o[2])

    def direction(self, d: Direction) -> Direction:
        if self.sx < 0:
            d = mirror_dir(d, "x")
        return mirror_dir(d, "z") if self.sz < 0 else d

    def after(self, inner: "Placement") -> "Placement":
        """The placement ``c -> self(inner(c))``."""
        return Placement(self.sx * inner.sx, self.sz * inner.sz, self(inner.offset))

    def inverse(self) -> "Placement":
        o = self.offset
        return Placement(self.sx, self.sz, (-self.sx * o[0], -o[1], -self.sz * o[2]))

    def apply(self, circuit: Circuit) -> Circuit:
        return Circuit(name=circuit.name, metadata=dict(circuit.metadata), blocks={
            self(c): b.model_copy(update={"direction": self.direction(b.direction)})
            for c, b in circuit.blocks.items()})


IDENTITY = Placement()


@dataclass
class Tiling:
    """``translations`` generates the lattice; ``partner`` is the B copy of an AB pair, if any.

    ``stack`` instead lists the placements of a finite stack; its copies may exchange signals and each
    one gets its own dynamic variables.

    ``phases=n`` gives n successive copies of an endless stack their own dynamic variables, so that signals
    passed along the stack can be told apart from a module's own ones.
    """

    box: Coord
    translations: tuple[Coord, ...] = ()
    partner: Placement | None = None
    stack: tuple[Placement, ...] = ()
    phases: int = 1
    reps: list[Placement] = field(init=False)
    _near: list[Placement] = field(init=False, repr=False)
    _where: dict[Coord, list[tuple[Placement, Coord]]] = field(init=False, repr=False)
    _reduced: dict[Coord, tuple[int, ...] | None] = field(init=False, repr=False, default_factory=dict)

    def __post_init__(self) -> None:
        if self.stack and (self.translations or self.partner):
            raise ValueError("a finite stack has no lattice")
        if self.phases > 1 and (self.partner or len(self.translations) != 1 or self.stack):
            raise ValueError("phases need a plain stack along one vector")
        if self.stack:
            self.reps = list(self.stack)
        elif self.phases > 1:
            t, n = self.translations[0], self.phases
            self.reps = [Placement(offset=(k * t[0], k * t[1], k * t[2])) for k in range(n)]
            self.translations = ((n * t[0], n * t[1], n * t[2]),)
        else:
            self.reps = [IDENTITY]
            if self.partner is not None and not self._is_group():
                self.reps.append(self.partner)
        self._near = list(self._placements_near())
        self._where = {}
        for g in self._near:
            for v in self.voxels():
                self._where.setdefault(g(v), []).append((g, v))

    # -- geometry -----------------------------------------------------------------------------------
    def voxels(self) -> Iterator[Coord]:
        X, Y, Z = self.box
        return ((x, y, z) for y in range(Y) for x in range(X) for z in range(Z))

    def _reduce(self, o: Coord) -> tuple[int, ...] | None:
        """Lattice coordinates of a pure translation, or ``None`` if it is not in the lattice."""
        if o not in self._reduced:
            span = range(-16, 17) if len(self.translations) <= 2 else range(-8, 9)
            self._reduced[o] = next(
                (n for n in product(span, repeat=len(self.translations))
                 if all(sum(k * a[i] for k, a in zip(n, self.translations)) == o[i] for i in range(3))), None)
        return self._reduced[o]

    def _is_group(self) -> bool:
        """True if B maps the whole tiling onto itself, i.e. A and B see mirror-image surroundings."""
        p = self.partner
        assert p is not None
        twice = p.after(p)
        if self._reduce(twice.offset) is None:
            return False
        return all(self._reduce((p.sx * a[0], a[1], p.sz * a[2])) is not None for a in self.translations)

    def _placements_near(self) -> Iterator[Placement]:
        """Placements that touch some representative's box grown by three voxels."""
        if self.stack:
            yield from self.stack
            return
        bases = self.reps if self.phases > 1 else [IDENTITY] + ([self.partner] if self.partner else [])
        span = range(-9, 10) if len(self.translations) <= 1 else range(-5, 6)
        X, Y, Z = self.box
        for n in product(span, repeat=len(self.translations)):
            t = tuple(sum(k * a[i] for k, a in zip(n, self.translations)) for i in range(3))
            for base in bases:
                g = Placement(base.sx, base.sz, (base.offset[0] + t[0], base.offset[1] + t[1], base.offset[2] + t[2]))
                lo, hi = _box_of(g, self.box)
                for r in self.reps:
                    rl, rh = _box_of(r, self.box)
                    if all(lo[i] <= rh[i] + 3 and hi[i] >= rl[i] - 3 for i in range(3)):
                        yield g
                        break

    def candidates(self, p: Coord) -> list[tuple[Placement, Coord]]:
        """All ``(placement, box voxel)`` that could put a block at world position ``p``."""
        return self._where.get(p, [])

    def canon(self, g: Placement) -> tuple[int, Placement]:
        """``(i, h)`` such that the surroundings of copy ``g`` are the image under ``h`` of those of
        ``reps[i]`` and ``g = h after reps[i]``."""
        for i, r in enumerate(self.reps):
            h = g.after(r.inverse())
            if g == r:
                return i, IDENTITY
            if self.stack:
                continue
            if len(self.reps) == 1 or (h.sx == 1 and h.sz == 1 and self._reduce(h.offset) is not None):
                return i, h
        raise ValueError(f"{g} is not a copy of this tiling")

    def clashing(self) -> list[list[Coord]]:
        """Groups of box voxels that fall on the same world position (at most one may be filled)."""
        seen: set[tuple[Coord, ...]] = set()
        for cands in self._where.values():
            if len(cands) > 1:
                seen.add(tuple(sorted({v for _, v in cands})))
        return [list(s) for s in sorted(seen) if len(s) > 1]

    def self_overlap(self) -> list[Coord]:
        """Box voxels that collide with their own image; they can never be filled."""
        return sorted({v for c in self._where.values() for i, (_, v) in enumerate(c)
                       if any(w == v for _, w in c[:i])})

    # -- finished circuits -----------------------------------------------------------------------------
    def neighbour_copies(self) -> list[Placement]:
        """The copies next to the identity copy, itself first."""
        if self.stack:
            return list(self.stack)
        X, Y, Z = self.box
        out = [IDENTITY]
        for g in self._near:
            lo, hi = _box_of(g, self.box)
            if g != IDENTITY and all(lo[i] <= m and hi[i] >= -1 for i, m in enumerate((X, Y, Z))):
                out.append(g)
        return out

    def build(self, circuit: Circuit, copies: Iterable[Placement] | None = None) -> Circuit:
        """The physical world made of the given copies (default: one ring of neighbours)."""
        world = Circuit(name=f"{circuit.name}_tiled")
        for g in copies if copies is not None else self.neighbour_copies():
            world = world.merge(_strict(world, g.apply(circuit)))
        return world

    def ports(self, ports: Sequence[PortSpec], copies: Iterable[Placement] | None = None) -> list[PortSpec]:
        """Port ``A`` of the k-th copy becomes ``A@k``."""
        return [p.model_copy(update={"name": f"{p.name}@{k}", "coord": g(p.coord)})
                for k, g in enumerate(copies if copies is not None else self.neighbour_copies()) for p in ports]

    def cell_volume(self) -> int:
        """Stacked volume per module: pitch times cross-section (1D), or the lattice determinant."""
        X, Y, Z = self.box
        half = 2 if self.partner is not None else self.phases
        if len(self.translations) == 3:
            a, b, c = self.translations
            det = (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
                   + a[2] * (b[0] * c[1] - b[1] * c[0]))
            return abs(det) // half
        if len(self.translations) == 1:
            a = self.translations[0]
            axis = max(range(3), key=lambda i: abs(a[i]))
            ends = [_box_of(g, self.box) for g in (IDENTITY, *([self.partner] if self.partner else []))]
            dims = [max(hi[i] for _, hi in ends) - min(lo[i] for lo, _ in ends) + 1 for i in range(3)]
            dims[axis] = abs(a[axis])
            return dims[0] * dims[1] * dims[2] // half
        if len(self.translations) == 2:
            a, b = self.translations
            n = (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])
            axis = max(range(3), key=lambda i: abs(n[i]))
            return abs(n[axis]) * self.box[axis] // half
        return X * Y * Z


def _strict(world: Circuit, other: Circuit) -> Circuit:
    clash = set(world.blocks) & set(other.blocks)
    if clash:
        raise ValueError(f"copies collide at {sorted(clash)[:4]}")
    return other


def _box_of(g: Placement, box: Coord) -> tuple[Coord, Coord]:
    a, b = g((0, 0, 0)), g((box[0] - 1, box[1] - 1, box[2] - 1))
    return (tuple(min(p, q) for p, q in zip(a, b)), tuple(max(p, q) for p, q in zip(a, b)))  # type: ignore


def single(box: Coord) -> Tiling:
    """A free-standing module."""
    return Tiling(box)


def periodic(box: Coord, *basis: Coord) -> Tiling:
    """Pure translations, e.g. ``periodic((2, 4, 5), (2, 0, 0))``; oblique vectors are fine."""
    return Tiling(box, translations=tuple(basis))


def ab_pair(box: Coord, pair: Coord, transform: str = "mirror_x", stagger: Coord = (0, 0, 0)) -> Tiling:
    """Alternating A/B stack along x or y with the pair pitch in ``pair``; B sits half a pair further.

    ``mirror_x`` / ``mirror_z`` reflect B inside its slot, ``turn`` turns it by 180 degrees, ``shift_half`` only
    moves it. ``stagger`` displaces B in addition.
    """
    if sorted(map(bool, pair)) != [False, False, True] or max(pair) <= 0 or max(pair) % 2 or pair[2]:
        raise ValueError("the pair vector must be (even, 0, 0) or (0, even, 0)")
    s = tuple(p // 2 + q for p, q in zip(pair, stagger))
    if transform == "mirror_x":
        b = Placement(-1, 1, (box[0] - 1 + s[0], s[1], s[2]))
    elif transform == "mirror_z":
        b = Placement(1, -1, (s[0], s[1], box[2] - 1 + s[2]))
    elif transform == "turn":
        b = Placement(-1, -1, (box[0] - 1 + s[0], s[1], box[2] - 1 + s[2]))
    elif transform in ("shift_half", "none"):
        b = Placement(1, 1, s)
    else:
        raise ValueError(f"unknown AB transform {transform!r}")
    return Tiling(box, translations=(pair,), partner=b)


def finite_stack(box: Coord, step: Coord, count: int) -> Tiling:
    """``count`` copies in a row that may influence each other (independent inputs per copy)."""
    return Tiling(box, stack=tuple(Placement(offset=(step[0] * k, step[1] * k, step[2] * k)) for k in range(count)))


def tiling_from_spec(lattice: LatticeSpec, box: Coord) -> Tiling:
    if lattice.type == "none":
        return single(box)
    if lattice.type == "ab_tileable_1d":
        return ab_pair(box, lattice.basis[0], lattice.ab_transform)
    return periodic(box, *lattice.basis)
