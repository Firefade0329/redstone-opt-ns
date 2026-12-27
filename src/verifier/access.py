"""Can every port of a slice still be wired up when the stack is complete?

A port may sit on a cell that the next slice walls in: the module then works on its own and in every simulation, but
nobody can connect it. ``port_access`` looks for real wires. Each port gets a lead, a repeater or comparator at the
port and dust behind it until it leaves the common outline of the stack, and the same leads are added to every copy.
They count only if all parts of a slice still read exactly what they read without them, and if every lead carries
nothing but its own signal, in an endless stack and in all short ones. A result is therefore a construction; "no lead found" is no proof, because only dust
next to nothing else is tried.

``backflow`` looks at an input from the other side: does the wire there carry anything but the input itself? Then the
circuit that drives it gets that signal too, unless a repeater or comparator stands in between.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field

from ..core.circuit import Circuit
from ..core.spec import PhysicsConfig, PortSpec, load_physics
from ..core.types import DIODES, HORIZONTAL_DIRS, BlockState, BlockType, Coord, Direction, block, offset_coord, \
    opposite_dir
from ..export.testbench import _part_pins, _pin
from ..lattice.stacking import Stacking, axis, copy_at
from ..lattice.symmetry import Transform
from ..physics.rules import PlacementError, compile_netlist, placement_problems
from .ends import short_stacks

_DOWN = Direction.D
_MAX_CHECKS = 3000


@dataclass(frozen=True)
class Lead:
    """Blocks that connect one port with the outside."""

    port: str
    #: the repeater or comparator at the port
    tap: Coord
    blocks: Mapping[Coord, BlockState]
    #: dust from the tap outwards; empty if the tap already stands outside
    wire: tuple[Coord, ...] = ()
    #: dust between the tap and a block that takes weak power
    bridge: Coord | None = None


@dataclass
class Access:
    leads: dict[str, Lead] = field(default_factory=dict)
    #: ports without a lead, or all of them if the leads get into each other's way
    blocked: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.blocked


class _Stack:
    def __init__(self, module: Circuit, inputs: Sequence[PortSpec], outputs: Sequence[PortSpec], dims: Coord,
                 tiling: Stacking, linked: Iterable[str], ph: PhysicsConfig,
                 ends: tuple[int, int] | None = None) -> None:
        self.module, self.inputs, self.outputs, self.ph = module, list(inputs), list(outputs), ph
        self.linked, self.checks = set(linked), 0
        self.axis = None if tiling["kind"] == "none" else axis(tiling)
        far = 0 if self.axis is None else max(2, (dims[self.axis] + 5) // tiling["pitch"] + 1)
        before, after = ends or (far, far)
        self.at: dict[int, Transform] = {k: copy_at(dims, tiling, k) for k in range(-before, after + 1)}
        self.world = self._built(module.blocks)
        pair = [g.coord(c) for k, g in self.at.items() if k in (0, 1) for c in module.blocks]
        self.lo, self.hi = ([f(c[i] for c in pair) for i in range(3)] for f in (min, max))
        base = compile_netlist(Circuit(name="stack", blocks=self.world), *self._ports(()), ph)
        self.pins = self._own(_part_pins(base, {}))
        self.reads = {p.name: _pin(base, base.outputs[f"{p.name}@0"], {}, {}) for p in self.outputs}

    def _built(self, blocks: Mapping[Coord, BlockState]) -> dict[Coord, BlockState]:
        out: dict[Coord, BlockState] = {}
        for g in self.at.values():
            for c, b in blocks.items():
                p = g.coord(c)
                if p in out:
                    raise PlacementError(f"two copies fill {p}")
                out[p] = g.block(b)
        return out

    def _ports(self, driven: Iterable[str]) -> tuple[list[PortSpec], list[PortSpec]]:
        name = lambda p, k, g: p.model_copy(update={"name": f"{p.name}@{k}", "coord": g.coord(p.coord)})  # noqa: E731
        return tuple([name(p, k, g) for k, g in self.at.items() for p in ps if p.name not in driven]  # type: ignore
                     for ps in (self.inputs, self.outputs))

    def _own(self, pins: Mapping[tuple, tuple]) -> dict[tuple, tuple]:
        return {k: v for k, v in pins.items() if k[0] in self.module.blocks}

    def outside(self, c: Coord) -> bool:
        """Beyond the outline of the stack, seen along its axis."""
        return any(i != self.axis and not self.lo[i] <= c[i] <= self.hi[i] for i in range(3))

    # -- leads --------------------------------------------------------------------------------------------
    def leads(self, p: PortSpec, is_input: bool) -> Iterator[Lead]:
        """Short ones first: a diode right at the port, or behind a block that passes the signal on. The block helps
        where dust would turn towards the diode and let go of what it points at."""
        found = []
        kind = "COMP_CMP" if p.domain == "analog_15" else "REPEATER"
        for host, d in self._seats(p, is_input):
            part: dict[Coord, BlockState] = {}
            near = p.coord if host is None else host
            tap, bridge = offset_coord(near, d), None
            if host is not None and host not in self.world:
                if self.module.get(p.coord).block_type in self.ph.conductors:
                    part[host], bridge = block("DUST"), host
                    if not self._floor(part, host):
                        continue
                else:
                    part[host] = block("SOLID")
            part[tap] = block(kind, opposite_dir(d) if is_input else d)
            if tap in self.world or not self._floor(part, tap):
                continue
            if self.outside(tap):
                found.append(Lead(p.name, tap, part, bridge=bridge))
            elif way := self._way(offset_coord(tap, d), {tap, near, p.coord}):
                for c in way:
                    part[c] = block("DUST")
                if all(self._floor(part, c) for c in way):
                    found.append(Lead(p.name, tap, part, tuple(way), bridge))
        yield from sorted(found, key=lambda x: (len(x.wire), len(x.blocks)))

    def _seats(self, p: PortSpec, is_input: bool) -> Iterator[tuple[Coord | None, Direction]]:
        """``(block between port and diode or None, side of it on which the diode stands)``."""
        b = self.module.get(p.coord)
        if b.block_type in DIODES:
            direct = through = [opposite_dir(b.direction) if is_input else b.direction]
        elif b.block_type is BlockType.TORCH:
            direct, through = [d for d in HORIZONTAL_DIRS if d is not opposite_dir(b.direction)], [Direction.U]
        elif b.block_type is BlockType.DUST:
            direct, through = list(HORIZONTAL_DIRS), list(Direction) if is_input else [*HORIZONTAL_DIRS, _DOWN]
        else:
            # a block: a diode powers it strongly, dust that a diode feeds from behind does so weakly
            direct, through = list(HORIZONTAL_DIRS), []
            for d in HORIZONTAL_DIRS:
                if offset_coord(p.coord, d) not in self.world:
                    yield offset_coord(p.coord, d), d
        for d in direct:
            yield None, d
        for t in through:
            host = offset_coord(p.coord, t)
            if host in self.world and self.world[host].block_type not in self.ph.conductors:
                continue
            for d in HORIZONTAL_DIRS:
                if offset_coord(host, d) != p.coord:
                    yield host, d

    def _floor(self, blocks: dict[Coord, BlockState], c: Coord) -> bool:
        below = offset_coord(c, _DOWN)
        b = blocks.get(below) or self.world.get(below)
        if b is None:
            blocks[below] = block("GLASS")
            return True
        return b.block_type in self.ph.dust_support

    def _way(self, start: Coord, near: set[Coord]) -> list[Coord] | None:
        """Shortest run of dust from ``start`` to the outside that touches no other wire or part."""
        def free(c: Coord) -> bool:
            below = offset_coord(c, _DOWN)
            if c in self.world or below in self.world and self.world[below].block_type not in self.ph.dust_support:
                return False
            around = [(c[0] + x, c[1] + y, c[2] + z) for x, y, z in
                      ((1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1), (0, 1, 0))]
            around += [(x, y + dy, z) for x, y, z in around[:4] for dy in (1, -1)]
            return not any(q not in near and self.world[q].block_type not in (*self.ph.conductors, BlockType.GLASS,
                                                                              BlockType.SLAB_TOP)
                           for q in around if q in self.world)

        if not free(start):
            return None
        before: dict[Coord, Coord | None] = {start: None}
        queue = deque([start])
        while queue:
            c = queue.popleft()
            if self.outside(c):
                way = [c]
                while (c := before[c]) is not None:  # type: ignore[assignment]
                    way.append(c)
                return way[::-1]
            for d in HORIZONTAL_DIRS:
                x, y, z = offset_coord(c, d)
                for q in ((x, y, z), (x, y + 1, z), (x, y - 1, z)):
                    if q not in before and free(q):
                        before[q] = c
                        queue.append(q)
        return None

    # -- check --------------------------------------------------------------------------------------------
    def holds(self, leads: Sequence[Lead]) -> bool:
        self.checks += 1
        extra: dict[Coord, BlockState] = {}
        for x in leads:
            for c, b in x.blocks.items():
                if extra.get(c, b) != b:
                    return False
                extra[c] = b
        try:
            world = Circuit(name="wired", blocks={**self.world, **self._built(extra)})
        except PlacementError:
            return False
        if len(world.blocks) < len(self.world) + len(extra) * len(self.at):
            return False
        near = [c for c, _ in placement_problems(world, self.ph)]
        if any(c in self.module.blocks or c in extra for c in near):
            return False
        inputs = {p.name for p in self.inputs}
        driven = [x for x in leads if x.port in inputs]
        # a repeater that feeds a port is read exactly where the port itself was
        carriers = {g.coord(x.tap): f"{x.port}@{k}" for k, g in self.at.items() for x in driven}
        net = compile_netlist(world, *self._ports({x.port for x in driven}), self.ph)
        pins, nothing = _part_pins(net, carriers), (0, frozenset())
        over = {("dust", g.coord(x.bridge)): ("port", f"{x.port}@{k}")
                for k, g in self.at.items() for x in driven if x.bridge}
        for x in driven:
            fed = (0, frozenset({("port", f"{x.port}@0")}))
            if x.bridge and (pins[x.bridge, "feed"], pins[x.bridge, "direct"]) != (nothing, fed):
                return False
        if any((pins[k][0], frozenset(over.get(s, s) for s in pins[k][1])) != v for k, v in self.pins.items()):
            return False
        for x in leads:
            tap = _part_pins(net, {}) if x in driven else pins
            if tap[x.tap, "side"] != nothing:
                return False
            ends = {("comp", x.tap)}
            if x in driven:
                if any(kind == "comp" for kind, _ in tap[x.tap, "rear"][1]):
                    return False
                if {c for _, c in tap[x.tap, "rear"][1]} - {("dust", x.wire[0])[1] if x.wire else None}:
                    return False
                ends = set()
            elif pins[x.tap, "rear"] != self.reads[x.port]:
                return False
            for i, c in enumerate(x.wire):
                line = {("dust", x.wire[j]) for j in (i - 1, i + 1) if 0 <= j < len(x.wire)}
                if tap[c, "feed"][1] != line or tap[c, "direct"] != ((0, frozenset(ends)) if not i else nothing):
                    return False
        return True


def backflow(module: Circuit, inputs: Iterable[PortSpec], outputs: Iterable[PortSpec] = (),
             physics: PhysicsConfig | None = None) -> dict[str, list[tuple]]:
    """For every input whose wire also carries something else: ``(kind, source, dust steps on the way)``."""
    inputs = tuple(inputs)
    net = compile_netlist(module, inputs, tuple(outputs), physics or load_physics())
    pins, found = _part_pins(net, {}), {}
    for p in inputs:
        if module.get(p.coord).block_type is not BlockType.DUST:
            continue                                    # diodes give nothing back; for blocks see ``holds``
        steps, queue, others = {p.coord: 0}, deque([p.coord]), []
        while queue:
            c = queue.popleft()
            const, sources = pins[c, "direct"]
            others += [("constant", const, steps[c])] * bool(const)
            others += [(*s, steps[c]) for s in sorted(sources, key=str) if s != ("port", p.name)]
            for _, u in pins[c, "feed"][1]:
                if u not in steps:
                    steps[u] = steps[c] + 1
                    queue.append(u)
        if others:
            found[p.name] = others
    return found


def port_access(module: Circuit, inputs: Iterable[PortSpec], outputs: Iterable[PortSpec], dims: Coord,
                tiling: Stacking, linked: Iterable[str] = (), physics: PhysicsConfig | None = None) -> Access:
    """Leads for all ports of a slice inside a stack of any height. ``linked`` names ports that the neighbouring
    slices drive or read, which need no way out."""
    ph = physics or load_physics()
    s = _Stack(module, tuple(inputs), tuple(outputs), dims, tiling, linked, ph)
    jobs = [(p, True) for p in s.inputs if p.name not in s.linked] + \
        [(p, False) for p in s.outputs if p.name not in s.linked]
    options = {p.name: [x for x in s.leads(p, i) if s.holds([x])] for p, i in jobs}
    if blocked := [n for n, x in options.items() if not x]:
        return Access({n: x[0] for n, x in options.items() if x}, blocked)
    names = sorted(options, key=lambda n: len(options[n]))
    short: list[_Stack] = []

    def at_the_ends(chosen: list[Lead]) -> bool:
        if tiling["kind"] == "none":
            return True
        if not short:
            short.extend(_Stack(module, s.inputs, s.outputs, dims, tiling, linked, ph, e)
                         for e in list(short_stacks(dims, tiling))[1:])
        s.checks += len(short)
        return all(x.holds(chosen) for x in short)

    def choose(i: int, chosen: list[Lead]) -> list[Lead] | None:
        if i == len(names):
            return chosen if at_the_ends(chosen) else None
        for x in options[names[i]]:
            if s.checks > _MAX_CHECKS:
                return None
            if s.holds([*chosen, x]) and (got := choose(i + 1, [*chosen, x])) is not None:
                return got
        return None

    got = choose(0, [])
    return Access({x.port: x for x in got}) if got is not None else Access({}, names)


__all__ = ["Access", "Lead", "backflow", "port_access"]
