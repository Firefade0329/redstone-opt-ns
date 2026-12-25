"""Static redstone rules: placement, dust connections and the signal netlist.

Which block can read which other block depends only on the block layout, never on time or on the
input values. ``compile_netlist`` therefore resolves the whole 3D neighbourhood logic once and
returns a flat graph. The simulator, the model checker and the Z3 proofs all run on that graph.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field

from ..core.circuit import Circuit
from ..core.spec import PhysicsConfig, PortSpec, load_physics
from ..core.types import (AIR, CARDINAL_6_DIRS, DIODES, DIR_VECTORS, HORIZONTAL_DIRS, TIMED, BlockState,
                          BlockType, Coord, Direction, add_coord, left_dir, offset_coord, opposite_dir,
                          right_dir)

BlockAt = Callable[[Coord], BlockState]


class PlacementError(ValueError):
    """The layout cannot exist in the game (floating dust, torch without host, ...)."""


# ------------------------------------------------------------------------------------------------
# placement
# ------------------------------------------------------------------------------------------------
def placement_problems(circuit: Circuit, physics: PhysicsConfig | None = None,
                       at: BlockAt | None = None) -> list[tuple[Coord, str]]:
    ph = physics or load_physics()
    at = at or circuit.get
    out: list[tuple[Coord, str]] = []
    for c, b in sorted(circuit.blocks.items()):
        t = b.block_type
        below = at(offset_coord(c, Direction.D)).block_type
        if t is BlockType.DUST and below not in ph.dust_support:
            out.append((c, f"DUST cannot stand on {below.name}"))
        elif t in DIODES and below not in ph.diode_support:
            out.append((c, f"{t.name} cannot stand on {below.name}"))
        elif t is BlockType.TORCH:
            host = at(offset_coord(c, opposite_dir(b.direction))).block_type
            if host not in ph.torch_support:
                out.append((c, f"TORCH cannot attach to {host.name}"))
    return out


def validate_placement(circuit: Circuit, physics: PhysicsConfig | None = None) -> None:
    bad = placement_problems(circuit, physics)
    if bad:
        raise PlacementError("; ".join(f"{c}: {m}" for c, m in bad[:8]))


# ------------------------------------------------------------------------------------------------
# dust shape
# ------------------------------------------------------------------------------------------------
def dust_connections(at: BlockAt, v: Coord, physics: PhysicsConfig) -> dict[Direction, str]:
    """``"none"``, ``"side"`` or ``"up"`` for each horizontal direction, before straightening."""
    cond = physics.conductors
    roof_open = at(offset_coord(v, Direction.U)).block_type not in cond
    res: dict[Direction, str] = {}
    for d in HORIZONTAL_DIRS:
        u = offset_coord(v, d)
        n = at(u)
        t = n.block_type
        if roof_open and t in physics.dust_support and at(offset_coord(u, Direction.U)).block_type is BlockType.DUST:
            # a top slab has no full side face, so the wire does not visibly climb it
            res[d] = "side" if t is BlockType.SLAB_TOP else "up"
        elif t in (BlockType.DUST, BlockType.TARGET, BlockType.TORCH, BlockType.RS_BLOCK,
                   BlockType.COMP_CMP, BlockType.COMP_SUB):
            res[d] = "side"
        elif t is BlockType.REPEATER and n.direction in (d, opposite_dir(d)):
            res[d] = "side"
        elif t not in cond and at(offset_coord(u, Direction.D)).block_type is BlockType.DUST:
            res[d] = "side"
        else:
            res[d] = "none"
    return res


def dust_shape(at: BlockAt, v: Coord, physics: PhysicsConfig) -> dict[Direction, str]:
    """Final blockstate of the dust: a single stub becomes a line, an isolated dust a cross
    (or stays a dot when ``dust_dot`` is set)."""
    c = dust_connections(at, v, physics)
    N, S, E, W = Direction.N, Direction.S, Direction.E, Direction.W
    on = {d: c[d] != "none" for d in HORIZONTAL_DIRS}
    if not any(on.values()) and at(v).dust_dot:
        return c
    no_ns, no_ew = not (on[N] or on[S]), not (on[E] or on[W])
    out = dict(c)
    if no_ns:
        for d in (E, W):
            if not on[d]:
                out[d] = "side"
    if no_ew:
        for d in (N, S):
            if not on[d]:
                out[d] = "side"
    return out


def dust_points(at: BlockAt, v: Coord, physics: PhysicsConfig) -> dict[Direction, bool]:
    return {d: s != "none" for d, s in dust_shape(at, v, physics).items()}


def dust_feeds_from(at: BlockAt, v: Coord, physics: PhysicsConfig) -> list[Coord]:
    """Dusts whose level (minus one) can flow into the dust at ``v``."""
    cond = physics.conductors
    roof_open = at(offset_coord(v, Direction.U)).block_type not in cond
    res: list[Coord] = []
    for d in HORIZONTAL_DIRS:
        u = offset_coord(v, d)
        t = at(u).block_type
        if t is BlockType.DUST:
            res.append(u)
        if t in cond:
            hi = offset_coord(u, Direction.U)
            if roof_open and at(hi).block_type is BlockType.DUST:
                res.append(hi)
        else:
            lo = offset_coord(u, Direction.D)
            if at(lo).block_type is BlockType.DUST:
                res.append(lo)
    return res


# ------------------------------------------------------------------------------------------------
# netlist
# ------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Reads:
    """Everything one input sees; its value is the maximum over all entries."""

    const: int = 0
    comps: tuple[int, ...] = ()
    dusts: tuple[int, ...] = ()
    ports: tuple[int, ...] = ()

    def value(self, comp_out: Sequence[int], dust: Sequence[int], port: Sequence[int]) -> int:
        m = self.const
        for i in self.comps:
            if comp_out[i] > m:
                m = comp_out[i]
        for i in self.dusts:
            if dust[i] > m:
                m = dust[i]
        for i in self.ports:
            if port[i] > m:
                m = port[i]
        return m

    def is_empty(self) -> bool:
        return not (self.const or self.comps or self.dusts or self.ports)


@dataclass(frozen=True)
class Component:
    """A torch, repeater or comparator. ``rear`` is the host block for a torch."""

    index: int
    coord: Coord
    kind: BlockType
    direction: Direction
    delay_gt: int
    rear: Reads
    side: Reads
    #: the block in front is a diode that does not point back: ticks run at raised priority
    faces_diode: bool = False


@dataclass(frozen=True)
class DustNode:
    index: int
    coord: Coord
    direct: Reads
    feeds: tuple[int, ...]


@dataclass(frozen=True)
class Netlist:
    comps: tuple[Component, ...]
    dusts: tuple[DustNode, ...]
    ports: tuple[str, ...]
    outputs: dict[str, Reads]
    physics: PhysicsConfig
    comp_at: dict[Coord, int] = field(default_factory=dict, repr=False)
    dust_at: dict[Coord, int] = field(default_factory=dict, repr=False)


class _Acc:
    __slots__ = ("const", "comps", "dusts", "ports")

    def __init__(self) -> None:
        self.const = 0
        self.comps: set[int] = set()
        self.dusts: set[int] = set()
        self.ports: set[int] = set()

    def add(self, o: "_Acc") -> None:
        self.const = max(self.const, o.const)
        self.comps |= o.comps
        self.dusts |= o.dusts
        self.ports |= o.ports

    def freeze(self) -> Reads:
        return Reads(self.const, tuple(sorted(self.comps)), tuple(sorted(self.dusts)), tuple(sorted(self.ports)))


def port_mode(p: PortSpec, b: BlockState, physics: PhysicsConfig) -> str:
    """Resolve ``drive_mode="auto"`` for the block the port sits on."""
    t = b.block_type
    auto = ("direct" if t is BlockType.DUST else "weak" if t in physics.conductors
            else "rear_feed" if t in DIODES else None)
    if auto is None:
        raise PlacementError(f"input port {p.name!r} at {p.coord} sits on {t.name}; "
                             "use dust, a solid/target block, a repeater or a comparator")
    if p.drive_mode == "auto":
        return auto
    legal = {"direct": {"direct"}, "weak": {"weak", "strong"}, "rear_feed": {"rear_feed"}}[auto]
    if p.drive_mode not in legal:
        raise PlacementError(f"input port {p.name!r}: mode {p.drive_mode} does not fit {t.name}")
    return p.drive_mode


def compile_netlist(circuit: Circuit, inputs: Iterable[PortSpec] = (), outputs: Iterable[PortSpec] = (),
                    physics: PhysicsConfig | None = None) -> Netlist:
    ph = physics or load_physics()
    at = circuit.get
    cond = ph.conductors
    coords = sorted(circuit.blocks)
    comp_at = {c: i for i, c in enumerate(c for c in coords if at(c).block_type in TIMED)}
    dust_at = {c: i for i, c in enumerate(c for c in coords if at(c).block_type is BlockType.DUST)}

    port_names: list[str] = []
    port_at: dict[Coord, list[tuple[int, str]]] = {}
    for p in inputs:
        port_at.setdefault(p.coord, []).append((len(port_names), port_mode(p, at(p.coord), ph)))
        port_names.append(p.name)

    points = {c: dust_points(at, c, ph) for c in dust_at}

    def points_at(src: Coord, target: Coord) -> bool:
        """A diode at ``src`` whose output cell is ``target``."""
        b = at(src)
        return b.block_type in DIODES and offset_coord(src, b.direction) == target

    def block_power(c: Coord, with_dust: bool) -> _Acc:
        """Power stored in the conductor at ``c``; ``with_dust=False`` gives the strong part only."""
        a = _Acc()
        below = offset_coord(c, Direction.D)
        if at(below).block_type is BlockType.TORCH:
            a.comps.add(comp_at[below])
        for d in HORIZONTAL_DIRS:
            u = offset_coord(c, d)
            if points_at(u, c):
                a.comps.add(comp_at[u])
            elif with_dust and u in dust_at and points[u][opposite_dir(d)]:
                a.dusts.add(dust_at[u])
        above = offset_coord(c, Direction.U)
        if with_dust and above in dust_at:
            a.dusts.add(dust_at[above])
        for i, mode in port_at.get(c, ()):
            if mode == "strong" or (with_dust and mode == "weak"):
                a.ports.add(i)
        return a

    def cell_output(c: Coord, reader: Coord) -> _Acc:
        """What a diode at ``reader`` sees when its rear cell is ``c``."""
        a = _Acc()
        b = at(c)
        t = b.block_type
        if t in cond:
            a.add(block_power(c, with_dust=True))
        elif t is BlockType.DUST:
            a.dusts.add(dust_at[c])
        elif t is BlockType.RS_BLOCK:
            a.const = 15
        elif t is BlockType.TORCH:
            a.comps.add(comp_at[c])
        elif points_at(c, reader):
            a.comps.add(comp_at[c])
        return a

    comps: list[Component] = []
    for c, i in comp_at.items():
        b = at(c)
        rear, side = _Acc(), _Acc()
        faces = False
        if b.block_type is BlockType.TORCH:
            host = offset_coord(c, opposite_dir(b.direction))
            if at(host).block_type in cond:
                rear.add(block_power(host, with_dust=True))
            delay = ph.torch_delay_gt
        else:
            rear.add(cell_output(offset_coord(c, opposite_dir(b.direction)), c))
            for i_port, mode in port_at.get(c, ()):
                if mode == "rear_feed":
                    rear.ports.add(i_port)
            for d in (left_dir(b.direction), right_dir(b.direction)):
                u = offset_coord(c, d)
                t = at(u).block_type
                if points_at(u, c):
                    side.comps.add(comp_at[u])
                elif b.block_type is not BlockType.REPEATER:
                    if t is BlockType.DUST:
                        side.dusts.add(dust_at[u])
                    elif t is BlockType.RS_BLOCK:
                        side.const = 15
            front = at(offset_coord(c, b.direction))
            faces = front.block_type in DIODES and front.direction != opposite_dir(b.direction)
            delay = (ph.repeater_delay_gt_per_step * b.delay if b.block_type is BlockType.REPEATER
                     else ph.comparator_delay_gt)
        comps.append(Component(i, c, b.block_type, b.direction, delay, rear.freeze(), side.freeze(), faces))

    dusts: list[DustNode] = []
    for c, i in dust_at.items():
        a = _Acc()
        for d in CARDINAL_6_DIRS:
            u = offset_coord(c, d)
            t = at(u).block_type
            if t is BlockType.RS_BLOCK:
                a.const = 15
            elif t is BlockType.TORCH:
                a.comps.add(comp_at[u])
            elif points_at(u, c):
                a.comps.add(comp_at[u])
            elif t in cond:
                a.add(block_power(u, with_dust=False))
        for i_port, mode in port_at.get(c, ()):
            if mode == "direct":
                a.ports.add(i_port)
        dusts.append(DustNode(i, c, a.freeze(), tuple(sorted(dust_at[u] for u in dust_feeds_from(at, c, ph)))))

    outs: dict[str, Reads] = {}
    for p in outputs:
        t = at(p.coord).block_type
        if t in cond:
            outs[p.name] = block_power(p.coord, with_dust=True).freeze()
        elif t is BlockType.DUST:
            outs[p.name] = Reads(dusts=(dust_at[p.coord],))
        elif t in TIMED:
            outs[p.name] = Reads(comps=(comp_at[p.coord],))
        elif t is BlockType.RS_BLOCK:
            outs[p.name] = Reads(const=15)
        else:
            raise PlacementError(f"output port {p.name!r} at {p.coord} sits on {t.name}")
    return Netlist(tuple(comps), tuple(dusts), tuple(port_names), outs, ph, comp_at, dust_at)
