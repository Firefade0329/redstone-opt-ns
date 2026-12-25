"""Levers, lamps and labels around a module, so that a pasted build can be tried by hand.

Every attachment is first added in the project's own vocabulary (a lever acts like a torch that
also strongly powers its host, a lamp or barrel like a solid block) and the module is compiled
again. It is kept only if all parts of the module still read exactly the same sources, with the
input port replaced by the attachment. Otherwise the next position is tried.
"""
from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field

from litemapy import BlockState as McBlock
from nbtlib.tag import Compound

from ..core.circuit import Circuit
from ..core.spec import PhysicsConfig, PortSpec, load_physics
from ..core.types import (CARDINAL_6_DIRS, DIODES, HORIZONTAL_DIRS, TIMED, BlockState, BlockType, Coord, Direction,
                          block, offset_coord, opposite_dir)
from ..physics.rules import Netlist, PlacementError, Reads, compile_netlist, placement_problems, port_mode

BENCH_SOLID = "minecraft:light_blue_concrete"
_NAME = {Direction.N: "north", Direction.S: "south", Direction.E: "east", Direction.W: "west"}
_UP, _DOWN = Direction.U, Direction.D
_SOLID = block("SOLID")
_MAX_TRIES = 20000

Source = tuple[str, "Coord | str"]
Pin = tuple[int, frozenset]


class TestbenchError(ValueError):
    """No way was found to attach a lever or lamp without changing the module."""

    __test__ = False                       # not a pytest class


@dataclass(frozen=True)
class _Part:
    """One attachment for one port."""

    port: str
    blocks: dict[Coord, BlockState]
    #: what the player sees where it differs from the model block: lever | lamp | barrel | solid
    looks: dict[Coord, str]
    anchor: Coord
    note: str
    #: input only: the model port that replaces the module's port, and cells that now carry it
    drive: PortSpec | None = None
    carriers: frozenset[Coord] = frozenset()
    #: output only: cells of the display chain after the first one
    chain: tuple[Coord, ...] = ()
    lamps: tuple[Coord, ...] = ()


@dataclass
class Testbench:
    __test__ = False

    module: Circuit
    model: Circuit
    parts: list[_Part]
    inputs: dict[str, int]
    physics: PhysicsConfig
    notes: list[str] = field(default_factory=list)

    def levels(self, module_levels: Mapping[Coord, int]) -> dict[Coord, int]:
        """Resting level of the added dust, repeaters and comparators."""
        out: dict[Coord, int] = {}
        for p in self.parts:
            for c in p.carriers:
                out[c] = self.inputs[p.port]
        net = compile_netlist(self.model, (), (), self.physics)
        known = {**module_levels, **out}

        def value(r: Reads) -> int:
            return max([r.const, *(known.get(net.comps[i].coord, 0) for i in r.comps),
                        *(known.get(net.dusts[i].coord, 0) for i in r.dusts)])

        for p in self.parts:
            for c in p.chain:
                if c in net.comp_at:
                    v = value(net.comps[net.comp_at[c]].rear)
                    v = 15 if v and self.model.get(c).block_type is BlockType.REPEATER else v
                else:
                    d = net.dusts[net.dust_at[c]]
                    v = max(value(d.direct), *(known.get(net.dusts[u].coord, 0) - 1 for u in d.feeds), 0)
                known[c] = out[c] = v
        return out

    def lamps(self, levels: Mapping[Coord, int]) -> dict[Coord, bool]:
        """Which lamps are lit at these levels and the resting inputs."""
        ports = [p.drive for p in self.parts if p.drive]
        known: dict[Coord | str, int] = {**levels, **self.inputs}
        out = {}
        for lamp in (c for p in self.parts for c in p.lamps):
            const, src = _lamp_reads(self.model, ports, lamp, self.physics, {})
            out[lamp] = const > 0 or any(known.get(x, 0) > 0 for _, x in src)
        return out

    def game_blocks(self, levels: Mapping[Coord, int], data_version: int) -> tuple[dict[Coord, McBlock], dict[Coord, Compound]]:
        from .litematic_io import barrel_data, sign_data
        blocks: dict[Coord, McBlock] = {}
        data: dict[Coord, Compound] = {}
        lit = self.lamps(levels)
        for p in self.parts:
            for c, look in p.looks.items():
                if look == "lever":
                    d = self.model.get(c).direction
                    blocks[c] = McBlock("minecraft:lever", face="floor" if d is _UP else "wall",
                                        facing="north" if d is _UP else _NAME[d],
                                        powered="true" if self.inputs[p.port] else "false")
                elif look == "lamp":
                    blocks[c] = McBlock("minecraft:redstone_lamp", lit="true" if lit[c] else "false")
                elif look == "barrel":
                    blocks[c] = McBlock("minecraft:barrel", facing="up", open="false")
                    data[c] = barrel_data(self.inputs[p.port], f"{p.port}: 2 full stacks = +1 level, all full = 15",
                                          data_version)
                else:
                    blocks[c] = McBlock(BENCH_SOLID)
        for p in self.parts:                                     # labels: never conduct, never emit
            spot = self._sign_spot(p.anchor, blocks)
            if spot:
                c, d = spot
                if d is _UP:
                    blocks[c] = McBlock("minecraft:oak_sign", rotation="8", waterlogged="false")
                else:
                    blocks[c] = McBlock("minecraft:oak_wall_sign", facing=_NAME[d], waterlogged="false")
                data[c] = sign_data(["", p.port, "input" if p.drive else "output"])
        return blocks, data

    def _sign_spot(self, anchor: Coord, taken: Mapping[Coord, McBlock]) -> tuple[Coord, Direction] | None:
        for d in (_UP, *HORIZONTAL_DIRS):
            c = offset_coord(anchor, d)
            if c not in taken and c not in self.model.blocks:
                return c, d
        return None


# ------------------------------------------------------------------------------------------------
# reads in terms of coordinates
# ------------------------------------------------------------------------------------------------
def _pin(net: Netlist, r: Reads, carriers: Mapping[Coord, str], renamed: Mapping[str, str]) -> Pin:
    def comp(kind: str, c: Coord) -> Source:
        return ("port", carriers[c]) if c in carriers else (kind, c)

    return r.const, frozenset([comp("comp", net.comps[i].coord) for i in r.comps]
                              + [comp("dust", net.dusts[i].coord) for i in r.dusts]
                              + [("port", renamed.get(net.ports[i], net.ports[i])) for i in r.ports])


def _part_pins(net: Netlist, carriers: Mapping[Coord, str]) -> dict[tuple, Pin]:
    out: dict[tuple, Pin] = {}
    for c in net.comps:
        out[c.coord, "rear"] = _pin(net, c.rear, carriers, {})
        out[c.coord, "side"] = _pin(net, c.side, carriers, {})
        out[c.coord, "priority"] = (int(c.faces_diode), frozenset())
    for d in net.dusts:
        out[d.coord, "direct"] = _pin(net, d.direct, carriers, {})
        # a neighbouring dust loses one level on the way, so it never stands in for a port
        out[d.coord, "feed"] = (0, frozenset(("dust", net.dusts[u].coord) for u in d.feeds))
    return out


def _lamp_reads(model: Circuit, ports: Sequence[PortSpec], lamp: Coord, ph: PhysicsConfig,
                carriers: Mapping[Coord, str]) -> Pin:
    """Everything that lights a lamp: power into the lamp block and from its six neighbours."""
    cells = {"in": lamp}
    const, src = 0, set()
    for d in CARDINAL_6_DIRS:
        n = offset_coord(lamp, d)
        b = model.get(n)
        if b.block_type in ph.conductors:
            cells[d.value] = n
        elif b.block_type is BlockType.RS_BLOCK:
            const = 15
        elif b.block_type is BlockType.TORCH and b.direction is not d:
            src.add(("port", carriers[n]) if n in carriers else ("comp", n))
    net = compile_netlist(model, ports, [PortSpec(name=k, coord=c) for k, c in cells.items()], ph)
    for r in net.outputs.values():
        c1, s1 = _pin(net, r, carriers, {})
        const, src = max(const, c1), src | s1
    return const, frozenset(src)


# ------------------------------------------------------------------------------------------------
# search
# ------------------------------------------------------------------------------------------------
class _Builder:
    def __init__(self, module: Circuit, inputs: Sequence[PortSpec], outputs: Sequence[PortSpec],
                 resting: Mapping[str, int], ph: PhysicsConfig) -> None:
        self.module, self.inputs, self.outputs, self.ph = module, inputs, outputs, ph
        self.resting = {p.name: int(resting.get(p.name, 0)) for p in inputs}
        base = compile_netlist(module, inputs, outputs, ph)
        self.base_pins = _part_pins(base, {})
        self.base_out = {n: _pin(base, r, {}, {}) for n, r in base.outputs.items()}
        self.lo, self.hi = module.bounding_box()
        self.tries = 0

    # -- helpers ----------------------------------------------------------------------------------
    def _inside(self, c: Coord) -> bool:
        return all(self.lo[i] <= c[i] <= self.hi[i] for i in range(3))

    def _floor(self, model: Circuit, new: dict[Coord, BlockState], looks: dict[Coord, str], c: Coord) -> bool:
        """Make sure ``c`` stands on something that also carries a lever."""
        below = offset_coord(c, _DOWN)
        t = (new.get(below) or model.get(below)).block_type
        if t is BlockType.AIR:
            new[below], looks[below] = _SOLID, "solid"
            return True
        return t in self.ph.torch_support

    def _lever(self, model: Circuit, name: str, cell: Coord, d: Direction, new: dict[Coord, BlockState],
               looks: dict[Coord, str], carriers: Iterable[Coord], how: str) -> _Part | None:
        if cell in model.blocks or cell in new:
            return None
        host = offset_coord(cell, opposite_dir(d))
        if d is _UP and not self._floor(model, new, looks, cell):
            return None
        if (new.get(host) or model.get(host)).block_type not in self.ph.torch_support:
            return None
        return _Part(name, {**new, cell: block("TORCH", d)}, {**looks, cell: "lever"}, host,
                     f"{name}: lever at {cell}{how}",
                     PortSpec(name=name, coord=host, drive_mode="strong"), frozenset({cell, *carriers}))

    # -- inputs -----------------------------------------------------------------------------------
    def _input_parts(self, model: Circuit, p: PortSpec) -> Iterator[_Part]:
        c = p.coord
        b = model.get(c)
        mode = port_mode(p, b, self.ph)
        rest = self.resting[p.name]
        back = offset_coord(c, opposite_dir(b.direction)) if b.block_type in DIODES else None
        if p.domain == "analog_15" or rest not in (0, 15):
            yield from self._barrels(model, p, back)
        if rest not in (0, 15):
            return
        suffix = " (0 or 15 only)" if p.domain == "analog_15" else ""
        host = c if mode in ("weak", "strong") else back if back else offset_coord(c, _DOWN)
        for d in (_UP, *HORIZONTAL_DIRS):                          # on a block that is already there
            yield from self._maybe(self._lever(model, p.name, offset_coord(host, d), d, {}, {}, (), suffix))
        # a new block behind the diode, or next to or above the dust
        for q in ([back] if back else [offset_coord(c, e) for e in (*HORIZONTAL_DIRS, _UP)] if mode == "direct" else []):
            for d in (_UP, *HORIZONTAL_DIRS) if q not in model.blocks else ():
                yield from self._maybe(self._lever(model, p.name, offset_coord(q, d), d, {q: _SOLID}, {q: "solid"}, (),
                                                   suffix))
        starts = [(back, opposite_dir(b.direction))] if back else [(offset_coord(c, e), e) for e in HORIZONTAL_DIRS]
        for q, e in starts:
            if mode != "weak":
                yield from self._maybe(self._lever(model, p.name, q, _UP, {}, {}, (), suffix))
            for link in ("dust", "repeater"):                      # lever one cell further out
                if q in model.blocks or (link == "dust" and mode == "direct"):
                    continue
                part = block("DUST") if link == "dust" else block("REPEATER", opposite_dir(e))
                new, looks = {q: part}, {}
                if self._floor(model, new, looks, q):
                    how = suffix if link == "dust" else f" through a repeater{suffix}"
                    yield from self._maybe(self._lever(model, p.name, offset_coord(q, e), _UP, new, looks, (q,), how))

    def _barrels(self, model: Circuit, p: PortSpec, back: Coord | None) -> Iterator[_Part]:
        b = model.get(p.coord)
        starts = [(back, opposite_dir(b.direction))] if back else [(offset_coord(p.coord, e), e) for e in HORIZONTAL_DIRS]
        for q, e in starts:
            far = offset_coord(q, e)
            if q in model.blocks or far in model.blocks:
                continue
            new, looks = {q: block("COMP_CMP", opposite_dir(e)), far: _SOLID}, {far: "barrel"}
            if self._floor(model, new, looks, q):
                yield _Part(p.name, new, looks, far, f"{p.name}: barrel at {far}, level set by how full it is "
                            "(two full stacks = one level, completely full = 15)",
                            PortSpec(name=p.name, coord=q, drive_mode="rear_feed"), frozenset({q}))

    @staticmethod
    def _maybe(x: _Part | None) -> Iterator[_Part]:
        if x is not None:
            yield x

    # -- outputs ----------------------------------------------------------------------------------
    def _output_parts(self, model: Circuit, p: PortSpec) -> Iterator[_Part]:
        c = p.coord
        b = model.get(c)
        t = b.block_type
        taps = [c]
        if t is BlockType.DUST and model.get(offset_coord(c, _DOWN)).block_type in self.ph.conductors:
            taps.append(offset_coord(c, _DOWN))
        if p.domain == "analog_15":
            if t in DIODES:
                yield from self._bar(model, p, offset_coord(c, b.direction), b.direction, None)
            else:
                for tap in taps:
                    for e in HORIZONTAL_DIRS:
                        yield from self._bar(model, p, offset_coord(tap, e, 2), e, offset_coord(tap, e))
        for tap in taps:                                           # lamp right next to the output
            for d in ((b.direction,) if t in DIODES else (_UP, *HORIZONTAL_DIRS, _DOWN)):
                lamp = offset_coord(tap, d)
                if lamp not in model.blocks:
                    yield _Part(p.name, {lamp: _SOLID}, {lamp: "lamp"}, lamp, f"{p.name}: lamp at {lamp}", lamps=(lamp,))
        if t in DIODES:
            return
        for tap in taps:                                           # behind a repeater
            for e in HORIZONTAL_DIRS:
                q, lamp = offset_coord(tap, e), offset_coord(tap, e, 2)
                if q in model.blocks or lamp in model.blocks:
                    continue
                new, looks = {q: block("REPEATER", e), lamp: _SOLID}, {lamp: "lamp"}
                if self._floor(model, new, looks, q):
                    yield _Part(p.name, new, looks, lamp, f"{p.name}: lamp at {lamp} through a repeater",
                                chain=(q,), lamps=(lamp,))

    def _bar(self, model: Circuit, p: PortSpec, first: Coord, e: Direction, comp: Coord | None) -> Iterator[_Part]:
        """Dust line on top of lamps. Lamp ``j`` is lit by the dust above it or by its powered
        neighbour one step earlier, so exactly ``level`` of the 15 lamps are lit."""
        dust = [offset_coord(first, e, j) for j in range(15)]
        lamps = [offset_coord(offset_coord(first, e, j), _DOWN) for j in range(1, 16)]
        new: dict[Coord, BlockState] = {}
        looks: dict[Coord, str] = {}
        if any(c in model.blocks for c in (*dust, *lamps, *((comp,) if comp else ()))):
            return
        if comp:
            new[comp] = block("COMP_CMP", e)
            if not self._floor(model, new, looks, comp):
                return
        new.update({c: block("DUST") for c in dust})
        if not self._floor(model, new, looks, first):
            return
        new.update({c: _SOLID for c in lamps})
        looks.update({c: "lamp" for c in lamps})
        yield _Part(p.name, new, looks, lamps[-1], f"{p.name}: 15 lamps from {lamps[0]} to {lamps[-1]}, "
                    "the number lit is the level", chain=((comp,) if comp else ()) + tuple(dust), lamps=tuple(lamps))

    # -- check ------------------------------------------------------------------------------------
    def check(self, parts: Sequence[_Part]) -> Circuit | None:
        self.tries += 1
        if self.tries > _MAX_TRIES:
            raise TestbenchError(f"{self.module.name}: gave up attaching a test bench after {_MAX_TRIES} layouts")
        model = Circuit(name=self.module.name, blocks=dict(self.module.blocks), metadata=dict(self.module.metadata))
        for p in parts:
            for c, b in p.blocks.items():
                if c in model.blocks:
                    return None
                model.blocks[c] = b
        # validity must not depend on the module, which may lean on tiled neighbours
        if any(c not in self.module.blocks for c, _ in placement_problems(model, self.ph)):
            return None
        done = {p.port for p in parts}
        ports = [p.drive for p in parts if p.drive] + [p for p in self.inputs if p.name not in done]
        try:
            net = compile_netlist(model, ports, self.outputs, self.ph)
        except PlacementError:
            return None
        carriers = {c: p.port for p in parts for c in p.carriers}
        pins = _part_pins(net, carriers)
        if any(pins[k] != v for k, v in self.base_pins.items()):
            return None
        if any(_pin(net, r, carriers, {}) != self.base_out[n] for n, r in net.outputs.items()):
            return None
        for p in parts:
            port_only = (0, frozenset({("port", p.port)}))
            for c in p.carriers:
                kind = model.get(c).block_type
                if kind is BlockType.DUST:
                    if pins[c, "direct"] != port_only or pins[c, "feed"][1]:
                        return None
                elif kind is not BlockType.TORCH:
                    # a comparator reads the barrel's contents, whatever power the barrel holds
                    if kind is BlockType.REPEATER and pins[c, "rear"] != port_only:
                        return None
                    if pins[c, "side"] != (0, frozenset()):
                        return None
            if p.drive is None and not self._display_ok(model, ports, p, pins, carriers):
                return None
        return model

    def _display_ok(self, model: Circuit, ports: Sequence[PortSpec], p: _Part, pins: Mapping, carriers: Mapping) -> bool:
        want = self.base_out[p.port]
        chain = set(p.chain)
        previous: Coord | None = None
        for k, c in enumerate(p.chain):
            if model.get(c).block_type in TIMED:
                if pins[c, "rear"] != want or pins[c, "side"] != (0, frozenset()):
                    return False
                want = (0, frozenset({("comp", c)}))
            else:
                line = {("dust", x) for x in (previous, p.chain[k + 1] if k + 1 < len(p.chain) else None) if x}
                if pins[c, "feed"][1] != line or pins[c, "direct"] != (want if previous is None else (0, frozenset())):
                    return False
                previous = c
        for lamp in p.lamps:
            const, src = _lamp_reads(model, ports, lamp, self.ph, carriers)
            if previous is None and (const, src) != want:
                return False
            if previous is not None and (const or not src <= {("dust", c) for c in chain}):
                return False
        return True

    # -- search -----------------------------------------------------------------------------------
    def solve(self) -> tuple[Circuit, list[_Part]]:
        def parts_for(model: Circuit, port: PortSpec, is_input: bool) -> Iterator[_Part]:
            return (self._input_parts if is_input else self._output_parts)(model, port)

        jobs = [(p, True) for p in self.inputs] + [(p, False) for p in self.outputs]
        # ports with the fewest spots first, otherwise a crowded one is found out about again and again
        spots = {p.name: sum(self.check([x]) is not None for x in parts_for(self.module, p, i)) for p, i in jobs}
        jobs.sort(key=lambda job: spots[job[0].name])
        deepest = 0

        def place(i: int, parts: list[_Part], model: Circuit) -> tuple[Circuit, list[_Part]] | None:
            nonlocal deepest
            deepest = max(deepest, i)
            if i == len(jobs):
                return model, parts
            port, is_input = jobs[i]
            options = list(parts_for(model, port, is_input))
            # keep levers and lamps out of the module where possible; the sort is stable
            options.sort(key=lambda x: self._inside(x.lamps[0] if x.lamps else next(
                (c for c, k in x.looks.items() if k in ("lever", "barrel")), x.anchor)))
            if port.domain == "analog_15":
                options.sort(key=lambda x: len(x.lamps) == 1 or "0 or 15 only" in x.note)
            for opt in options:
                nxt = self.check([*parts, opt])
                if nxt is not None:
                    got = place(i + 1, [*parts, opt], nxt)
                    if got:
                        return got
            return None

        got = place(0, [], self.module)
        if got is None:
            port, is_input = jobs[deepest]
            raise TestbenchError(f"{self.module.name}: no free spot for a {'lever' if is_input else 'lamp'} on port "
                                 f"{port.name!r} at {port.coord} that leaves the module unchanged; "
                                 "export without testbench or move the port to the edge")
        return got


def build_testbench(module: Circuit, inputs: Iterable[PortSpec], outputs: Iterable[PortSpec],
                    resting: Mapping[str, int] | None = None, physics: PhysicsConfig | None = None) -> Testbench:
    """Find levers for all inputs and lamps for all outputs.

    Binary inputs get a lever. Analog inputs get a barrel read by a comparator (level = how full it
    is), or a lever if there is no room. Binary outputs get one lamp, analog outputs a row of 15
    lamps of which ``level`` are lit. Raises ``TestbenchError`` when a port cannot be reached.
    """
    ph = physics or load_physics()
    inputs, outputs = tuple(inputs), tuple(outputs)
    b = _Builder(module, inputs, outputs, resting or {}, ph)
    model, parts = b.solve()
    return Testbench(module, model, parts, b.resting, ph, [p.note for p in parts])
