"""Tileable volume, collision and isolation checks in the quotient space Z^3 / L.

A module is repeated at every point of a lattice ``L`` spanned by 0 to 3 integer vectors. Two
voxels are the same cell of the tiled world when they differ by a lattice vector, so a module may
have any outline (hooks, notches) as long as no two of its blocks are congruent.

Volume per module
-----------------
* rank 3: ``|det(a1, a2, a3)|``, the exact share of space.
* rank 1: step along the dominant axis ``k`` of ``a1`` times the bounding area of the module seen
  along ``k``. A sideways part of ``a1`` shears the stack and does not change the volume.
* rank 2: area of the cell projected along the axis ``k`` closest to the plane normal, times the
  module's extent along ``k``.
* rank 0: bounding box.
* A/B pairs: half the volume of the pair.

Electrical isolation
--------------------
``isolation_check`` compiles the real tiled world and compares what each part of the centre copy
reads there with what it reads when built alone. No difference means the copies cannot influence
each other for any input at any time; that is a proof, not a simulation.
"""
from __future__ import annotations

import random
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from itertools import product

from ..core.circuit import Circuit
from ..core.spec import LatticeSpec, PhysicsConfig, PortSpec, load_physics
from ..core.types import Coord, add_coord
from ..physics.rules import Netlist, PlacementError, Reads, compile_netlist, placement_problems
from ..physics.simulator import StaticRedstoneSimulator
from .symmetry import Transform

#: farthest distance (in every axis) between a part and a block that can change what it reads
INTERACTION_REACH = 2


def _neg(c: Coord) -> Coord:
    return (-c[0], -c[1], -c[2])


# ------------------------------------------------------------------------------------------------
# lattice arithmetic
# ------------------------------------------------------------------------------------------------
class Lattice:
    """Translation lattice spanned by 0 to 3 linearly independent integer vectors."""

    def __init__(self, basis: Iterable[Sequence[int]] = ()) -> None:
        self.basis: tuple[Coord, ...] = tuple(tuple(int(x) for x in b) for b in basis)  # type: ignore[misc]
        if len(self.basis) > 3 or any(len(b) != 3 for b in self.basis):
            raise ValueError("a lattice needs at most three 3-vectors")
        self._hnf, self._pivots, self._u = _hermite(self.basis)
        if len(self._hnf) != len(self.basis):
            raise ValueError(f"basis vectors are linearly dependent: {self.basis}")

    @classmethod
    def from_spec(cls, spec: LatticeSpec) -> "Lattice":
        return cls(spec.basis)

    def __repr__(self) -> str:
        return f"Lattice({list(self.basis)})"

    def __eq__(self, other: object) -> bool:
        """Equal as sets of points, whatever basis they were given in."""
        return isinstance(other, Lattice) and self._reduced == other._reduced

    def __hash__(self) -> int:
        return hash(self._reduced)

    @property
    def rank(self) -> int:
        return len(self.basis)

    @cached_property
    def _reduced(self) -> tuple[Coord, ...]:
        rows = [list(r) for r in self._hnf]
        for i, j in enumerate(self._pivots):
            for k in range(i):
                q = rows[k][j] // rows[i][j]
                rows[k] = [a - q * b for a, b in zip(rows[k], rows[i])]
        return tuple(tuple(r) for r in rows)  # type: ignore[return-value]

    def decompose(self, c: Coord) -> tuple[Coord, tuple[int, ...]]:
        """``c = representative + sum(n_i * basis_i)``; the representative is unique per class."""
        rest, n = list(c), [0] * self.rank
        for i, (row, j) in enumerate(zip(self._hnf, self._pivots)):
            q = rest[j] // row[j]
            rest = [a - q * b for a, b in zip(rest, row)]
            for k in range(self.rank):
                n[k] += q * self._u[i][k]
        return tuple(rest), tuple(n)  # type: ignore[return-value]

    def canon(self, c: Coord) -> Coord:
        return self.decompose(c)[0]

    def congruent(self, a: Coord, b: Coord) -> bool:
        return self.canon(a) == self.canon(b)

    def point(self, n: Sequence[int]) -> Coord:
        return tuple(sum(k * b[i] for k, b in zip(n, self.basis)) for i in range(3))  # type: ignore[return-value]

    def representatives(self) -> list[Coord]:
        """All classes of Z^3 / L (rank 3 only, |det| of them)."""
        if self.rank != 3:
            raise ValueError("only a rank-3 lattice has finitely many classes")
        return [tuple(c) for c in product(*(range(self._hnf[i][i]) for i in range(3)))]  # type: ignore[misc]

    # -- geometry -----------------------------------------------------------------------------------
    def collisions(self, circuit: Circuit) -> list[tuple[Coord, Coord]]:
        """Pairs of blocks of one module that would land on the same cell of the tiled world."""
        seen: dict[Coord, Coord] = {}
        out = []
        for c in circuit.non_air_coords():
            first = seen.setdefault(self.canon(c), c)
            if first != c:
                out.append((first, c))
        return out

    def stack_volume(self, circuit: Circuit | None = None, units: int = 1) -> float:
        """Volume per module, see the module docstring. ``units`` = modules per cell (2 for A/B)."""
        if self.rank == 3:
            v = abs(_det(self.basis))
        else:
            if circuit is None:
                raise ValueError("rank < 3 needs the module to measure its cross-section")
            size = circuit.size()
            if self.rank == 0:
                v = size[0] * size[1] * size[2]
            elif self.rank == 1:
                k = dominant_axis(self.basis[0])
                v = abs(self.basis[0][k])
                for i in range(3):
                    if i != k:
                        v *= size[i]
            else:
                n = _cross(*self.basis)
                k = dominant_axis(n)
                v = abs(n[k]) * size[k]
        return v / units if v % units else v // units

    def points_near(self, lo: Coord, hi: Coord) -> list[Coord]:
        """Nonzero lattice points inside the closed box ``lo..hi``."""
        out: list[Coord] = []

        def walk(i: int, base: Coord) -> None:
            if i == self.rank:
                if any(base) and all(lo[a] <= base[a] <= hi[a] for a in range(3)):
                    out.append(base)
                return
            # rows are in echelon form: later rows leave this pivot column alone
            j, row = self._pivots[i], self._hnf[i]
            for q in range(-((base[j] - lo[j]) // row[j]), (hi[j] - base[j]) // row[j] + 1):
                walk(i + 1, tuple(b + q * r for b, r in zip(base, row)))  # type: ignore[arg-type]

        walk(0, (0, 0, 0))
        return sorted(out)


def _hermite(basis: Sequence[Coord]) -> tuple[list[list[int]], list[int], list[list[int]]]:
    """Row echelon form H = U * basis with positive pivots; U is unimodular."""
    h = [list(b) for b in basis]
    n = len(h)
    u = [[int(i == j) for j in range(n)] for i in range(n)]
    pivots: list[int] = []
    r = 0
    for col in range(3):
        while True:
            nz = [i for i in range(r, n) if h[i][col]]
            if not nz:
                break
            p = min(nz, key=lambda i: abs(h[i][col]))
            h[r], h[p], u[r], u[p] = h[p], h[r], u[p], u[r]
            if h[r][col] < 0:
                h[r], u[r] = [-x for x in h[r]], [-x for x in u[r]]
            done = True
            for i in range(r + 1, n):
                q = h[i][col] // h[r][col]
                if q:
                    h[i] = [a - q * b for a, b in zip(h[i], h[r])]
                    u[i] = [a - q * b for a, b in zip(u[i], u[r])]
                done &= h[i][col] == 0
            if done:
                pivots.append(col)
                r += 1
                break
        if r == n:
            break
    return h[:r], pivots, u[:r]


def _cross(a: Coord, b: Coord) -> Coord:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _det(m: Sequence[Coord]) -> int:
    c = _cross(m[0], m[1])
    return c[0] * m[2][0] + c[1] * m[2][1] + c[2] * m[2][2]


def dominant_axis(v: Coord) -> int:
    """Index of the largest component (ties: x before y before z)."""
    return max(range(3), key=lambda i: (abs(v[i]), -i))


def neighbor_offsets(lattice: Lattice, circuit: Circuit, reach: int = INTERACTION_REACH) -> list[Coord]:
    """Lattice translations whose copy has a block within ``reach`` (Chebyshev) of this module.

    With the default reach these are all the copies that can influence the module directly.
    """
    if not circuit.blocks or lattice.rank == 0:
        return []
    size = circuit.size()
    span: Coord = (size[0] - 1 + reach, size[1] - 1 + reach, size[2] - 1 + reach)
    halo = {(x + i, y + j, z + k) for x, y, z in circuit.blocks
            for i in range(-reach, reach + 1) for j in range(-reach, reach + 1) for k in range(-reach, reach + 1)}
    return [g for g in lattice.points_near(_neg(span), span)
            if any(add_coord(c, g) in halo for c in circuit.blocks)]


# ------------------------------------------------------------------------------------------------
# A/B pairs
# ------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ABPair:
    """Two-module cell: ``b`` is the image of ``a``; the pair repeats along ``lattice``."""

    a: Circuit
    b: Circuit
    transform: Transform
    lattice: Lattice

    @property
    def cell(self) -> Circuit:
        return self.a.merge(self.b)

    def ports_b(self, ports: Iterable[PortSpec]) -> list[PortSpec]:
        return self.transform.ports(ports)

    def collisions(self) -> list[tuple[Coord, Coord]]:
        overlap = [(c, c) for c in self.a.non_air_coords() if c in self.b.blocks]
        return overlap or self.lattice.collisions(self.cell)

    def stack_volume(self) -> float:
        both = Circuit(blocks={**self.a.blocks, **self.b.blocks})
        return self.lattice.stack_volume(both, units=2)


def ab_pair(circuit: Circuit, transform: str = "mirror_x", shift: Coord = (1, 0, 0),
            basis: Iterable[Sequence[int]] | None = None) -> ABPair:
    """Build module B from A: reflect or turn A inside its own bounding box, then move it by ``shift``.

    ``transform`` is ``mirror_x``, ``mirror_z``, ``turn`` (180 degrees), ``shift_half`` or ``none`` (these only move).
    Without ``basis`` the pair repeats along the main horizontal axis of ``shift`` (vertically only
    for a purely vertical shift) with twice that step, so the other parts of the shift alternate
    (A low, B high, A low, ...) instead of adding up.
    """
    if transform not in ("mirror_x", "mirror_z", "turn", "shift_half", "none"):
        raise ValueError(f"unknown A/B transform {transform!r}")
    lo, hi = circuit.bounding_box()
    mx, mz = transform in ("mirror_x", "turn"), transform in ("mirror_z", "turn")
    t = Transform(mirror_x=mx, mirror_z=mz, turns=0,
                  shift=(shift[0] + (lo[0] + hi[0] if mx else 0), shift[1], shift[2] + (lo[2] + hi[2] if mz else 0)))
    if basis is None:
        k = dominant_axis((shift[0], 0, shift[2])) if shift[0] or shift[2] else 1
        basis = [tuple(2 * abs(shift[k]) if i == k else 0 for i in range(3))]
    return ABPair(circuit, t.circuit(circuit), t, Lattice(basis))


# ------------------------------------------------------------------------------------------------
# tiled world with ownership
# ------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Instance:
    """One placed copy: ``to_world`` maps module coordinates to world coordinates."""

    tag: str
    circuit: Circuit
    inputs: tuple[PortSpec, ...]
    outputs: tuple[PortSpec, ...]
    offset: Coord


@dataclass
class TiledWorld:
    instances: list[Instance]
    centers: list[str]
    circuit: Circuit
    owner: dict[Coord, tuple[str, Coord]]
    inputs: list[PortSpec]
    outputs: list[PortSpec]


Copies = Lattice | Mapping[str, Coord] | Iterable[Coord]


def _offset_tag(o: Coord) -> str:
    return "0" if not any(o) else ",".join(f"{v:+d}" if v else "0" for v in o)


def tiled_world(module: Circuit | ABPair, inputs: Iterable[PortSpec] = (), outputs: Iterable[PortSpec] = (),
                copies: Copies | None = None, reach: int = 2 * INTERACTION_REACH) -> TiledWorld:
    """Place the module (tag ``"0"``, or ``"0A"``/``"0B"`` for a pair) and its surrounding copies.

    ``copies`` is a lattice (all copies within ``reach`` are placed), or explicit offsets. The
    default reach also places the neighbours' neighbours, because those can shape a neighbour's
    dust. Port ``X`` of copy ``t`` is called ``X@t``. Raises ``PlacementError`` on overlap.
    """
    inputs, outputs = tuple(inputs), tuple(outputs)
    if isinstance(module, ABPair):
        copies = module.lattice if copies is None else copies
        units = [("A", module.a, inputs, outputs),
                 ("B", module.b, tuple(module.ports_b(inputs)), tuple(module.ports_b(outputs)))]
        cell = module.cell if not module.collisions() else Circuit(blocks={**module.a.blocks, **module.b.blocks})
    else:
        units = [("", module, inputs, outputs)]
        cell = module
    if copies is None:
        raise ValueError("give a lattice or a list of copy offsets")
    if isinstance(copies, Lattice):
        named = {_offset_tag(o): o for o in neighbor_offsets(copies, cell, reach)}
    elif isinstance(copies, Mapping):
        named = {t: tuple(o) for t, o in copies.items() if any(o)}
    else:
        named = {_offset_tag(tuple(o)): tuple(o) for o in copies if any(o)}
    instances = [Instance(tag + s, c, i, o, off) for tag, off in {"0": (0, 0, 0), **named}.items()
                 for s, c, i, o in units]
    world = TiledWorld(instances, ["0" + u[0] for u in units], Circuit(name="tiled"), {}, [], [])
    for inst in instances:
        for c, b in inst.circuit.blocks.items():
            p = add_coord(c, inst.offset)
            if p in world.owner:
                raise PlacementError(f"copies {world.owner[p][0]} and {inst.tag} both fill {p}")
            world.owner[p] = (inst.tag, c)
            world.circuit.blocks[p] = b
        for src, dst in ((inst.inputs, world.inputs), (inst.outputs, world.outputs)):
            dst += [p.model_copy(update={"name": f"{p.name}@{inst.tag}", "coord": add_coord(p.coord, inst.offset)})
                    for p in src]
    return world


# ------------------------------------------------------------------------------------------------
# isolation
# ------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Coupling:
    """A part of the checked copy reads a signal that belongs to another copy."""

    copy: str
    reader: Coord | str                  # module coordinate, or output port name
    pin: str                             # rear | side | direct | feed | output
    source_copy: str
    source: Coord | str                  # module coordinate, or input port name

    def __str__(self) -> str:
        return f"{self.reader}.{self.pin} of copy {self.copy} reads {self.source} of copy {self.source_copy}"


@dataclass(frozen=True)
class Difference:
    """The surrounding blocks change what a part of the checked copy reads from its own copy."""

    copy: str
    reader: Coord | str
    pin: str
    alone: tuple
    tiled: tuple

    def __str__(self) -> str:
        return f"{self.reader}.{self.pin} of copy {self.copy}: alone {self.alone}, tiled {self.tiled}"


@dataclass
class IsolationReport:
    couplings: list[Coupling] = field(default_factory=list)
    differences: list[Difference] = field(default_factory=list)
    neighbors: list[Coord] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.couplings and not self.differences


def _pins(net: Netlist) -> dict[tuple[str, Coord | str, str], tuple]:
    """Every input pin of the netlist with its sources as ``(const, {(kind, coord or port)})``."""
    def named(r: Reads) -> tuple[int, frozenset]:
        return r.const, frozenset([("comp", net.comps[i].coord) for i in r.comps]
                                  + [("dust", net.dusts[i].coord) for i in r.dusts]
                                  + [("port", net.ports[i]) for i in r.ports])

    out: dict[tuple[str, Coord | str, str], tuple] = {}
    for c in net.comps:
        out["part", c.coord, "rear"] = named(c.rear)
        out["part", c.coord, "side"] = named(c.side)
        out["part", c.coord, "priority"] = (int(c.faces_diode), frozenset())
    for d in net.dusts:
        out["part", d.coord, "direct"] = named(d.direct)
        out["part", d.coord, "feed"] = (0, frozenset(("dust", net.dusts[u].coord) for u in d.feeds))
    for name, r in net.outputs.items():
        out["port", name, "output"] = named(r)
    return out


def isolation_check(module: Circuit | ABPair, inputs: Iterable[PortSpec] = (), outputs: Iterable[PortSpec] = (),
                    copies: Copies | None = None, shared: Iterable[str] = (),
                    carry_links: Iterable[Mapping[str, str]] = (),
                    physics: PhysicsConfig | None = None) -> IsolationReport:
    """Compare the centre copy inside the tiled world with the same module built alone.

    Declared wiring is not reported: ports named in ``shared`` or flagged ``shared_across_slices``
    (same signal in every copy), and ``carry_links`` ``{"from": out_port, "to": in_port}``, where
    the ``to`` port may read any other copy. A placement problem of the centre copy in the tiled
    world is returned as a difference with pin ``"placement"``.
    """
    ph = physics or load_physics()
    inputs, outputs = tuple(inputs), tuple(outputs)
    shared_names = set(shared) | {p.name for p in inputs if p.shared_across_slices}
    links = [dict(l) for l in carry_links]
    known = {p.name for p in inputs} | {p.name for p in outputs}
    unknown = (shared_names | {n for l in links for n in (l["from"], l["to"])}) - known
    if unknown:
        raise ValueError(f"unknown ports in shared/carry_links: {sorted(unknown)}")

    world = tiled_world(module, inputs, outputs, copies)
    net = compile_netlist(world.circuit, world.inputs, world.outputs, ph)
    tiled = _pins(net)
    by_tag = {i.tag: i for i in world.instances}
    report = IsolationReport(neighbors=sorted({i.offset for i in world.instances if any(i.offset)}))
    broken = {world.owner[c]: msg for c, msg in placement_problems(world.circuit, ph)}

    for tag in world.centers:
        inst = by_tag[tag]
        port_coord = {p.name: p.coord for p in (*inst.inputs, *inst.outputs)}
        open_readers = {port_coord[n] for n in shared_names} | {port_coord[l["to"]] for l in links}
        # a dust-to-dust link is one net: the sending end also sees the receiving end
        back_reads = {(port_coord[l["from"]], port_coord[l["to"]]) for l in links}
        alone = _pins(compile_netlist(inst.circuit, inst.inputs, inst.outputs, ph))
        for (owner, c), msg in broken.items():
            if owner == tag:
                report.differences.append(Difference(tag, c, "placement", ("ok",), (msg,)))
        for (kind, where, pin), (const0, src0) in alone.items():
            w = add_coord(where, inst.offset) if kind == "part" else f"{where}@{tag}"
            const1, src1 = tiled[kind, w, pin]
            own = set()
            for sk, s in src1:
                if sk == "port":
                    name, _, copy = s.rpartition("@")
                    local: Coord | str = name
                    harmless = name in shared_names
                else:
                    copy, local = world.owner[s]
                    harmless = local in {p.coord for p in by_tag[copy].inputs if p.name in shared_names}
                if copy == tag:
                    own.add((sk, local))
                elif not harmless and not (kind == "part" and (where in open_readers or (where, local) in back_reads)):
                    report.couplings.append(Coupling(tag, where, pin, copy, local))
            if const0 != const1 or own != src0:
                report.differences.append(Difference(tag, where, pin, _show(const0, src0), _show(const1, own)))
    return report


def _show(const: int, sources: Iterable[tuple]) -> tuple:
    return ((f"const {const}",) if const else ()) + tuple(f"{k} {s}" for k, s in sorted(sources, key=str))


def cross_couplings(module: Circuit | ABPair, inputs: Iterable[PortSpec] = (), outputs: Iterable[PortSpec] = (),
                    copies: Copies | None = None, shared: Iterable[str] = (),
                    carry_links: Iterable[Mapping[str, str]] = (),
                    physics: PhysicsConfig | None = None) -> list[Coupling]:
    """Signals the centre copy reads from other copies; empty means isolated by construction."""
    return isolation_check(module, inputs, outputs, copies, shared, carry_links, physics).couplings


# ------------------------------------------------------------------------------------------------
# dynamic check
# ------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class CrosstalkFailure:
    seed: int
    step: int
    copy: str
    expected: dict[str, int]
    got: dict[str, int]
    inputs: dict[str, int]


def tiled_simulation_check(module: Circuit | ABPair, inputs: Iterable[PortSpec], outputs: Iterable[PortSpec],
                           copies: Copies | None = None, *, shared: Iterable[str] = (), trials: int = 10,
                           steps: int = 12, settle_gt: int = 40, jitter_gt: int = 6, seed: int = 0,
                           physics: PhysicsConfig | None = None) -> list[CrosstalkFailure]:
    """Look for crosstalk by simulation, for layouts with couplings that may be harmless.

    The same random input sequence of the centre copy is played twice in the tiled world with
    shuffled tick order: once with idle neighbours, once with every neighbour switching its own
    random inputs up to ``jitter_gt`` ticks later. The centre outputs must agree whenever things
    have settled. An empty result is evidence, not proof; ``isolation_check`` gives the proof.
    """
    inputs, outputs = tuple(inputs), tuple(outputs)
    world = tiled_world(module, inputs, outputs, copies)
    shared_names = set(shared) | {p.name for p in inputs if p.shared_across_slices}
    analog = {p.name for p in inputs if p.domain == "analog_15"}
    failures: list[CrosstalkFailure] = []
    for trial in range(trials):
        s = seed + trial
        rng = random.Random(s)
        quiet, busy = (StaticRedstoneSimulator(world.circuit, world.inputs, world.outputs, physics, "random", s + k)
                       for k in (0, 1))
        for sim in (quiet, busy):
            sim.settle({}, settle_gt)

        def level(name: str) -> int:
            return rng.randint(0, 15) if name in analog and rng.random() < 0.7 else rng.choice((0, 15))

        for step in range(steps):
            common = {p.name: level(p.name) for p in inputs if p.name in shared_names}
            now: dict[str, int] = {}
            later: dict[int, dict[str, int]] = {}
            for inst in world.instances:
                for p in inst.inputs:
                    if p.name in common:
                        now[f"{p.name}@{inst.tag}"] = common[p.name]
                    elif inst.tag in world.centers:
                        now[f"{p.name}@{inst.tag}"] = level(p.name)
                    else:
                        later.setdefault(rng.randint(0, jitter_gt), {})[f"{p.name}@{inst.tag}"] = level(p.name)
            for k in range(settle_gt + jitter_gt):
                own = now if k == 0 else {}
                quiet.advance(quiet.state, own)
                busy.advance(busy.state, {**own, **later.get(k, {})})
            want, got = quiet.outputs(), busy.outputs()
            for tag in world.centers:
                e = {p.name: want[f"{p.name}@{tag}"] for p in outputs}
                g = {p.name: got[f"{p.name}@{tag}"] for p in outputs}
                if e != g:
                    failures.append(CrosstalkFailure(s, step, tag, e, g, now))
            if failures and failures[-1].seed == s:
                break
    return failures
