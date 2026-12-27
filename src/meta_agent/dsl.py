"""Text language for topology sketches: a network of timed parts in which anything may be left open.

A sketch says *what reads what*, never where blocks go. ``HOLE`` (or ``?``) marks what the search has to fill
in; everything else is kept as written. Coordinates only appear in the optional geometry section, which limits
the box, the stacking, the cells of the ports and single fixed blocks.

::

    sketch t_flip_flop
    in CLK
    out Q
    hold = repeater1(inv-1) locked by gate      # keeps its output while the diode "gate" is on
    inv  = not(hold)
    gate = HOLE(CLK | HOLE)                     # any part, reads CLK and possibly more
    slow = repeater?(HOLE)                      # repeater, delay and source open
    more = HOLE                                 # anything at all
    Q = inv
    free 1                                      # one more part without a name
    box 3 4 6
    stack shift 3 0 0
    port CLK at z0 z1

A tower is written ``stack KIND PITCH DX DZ up``.

Parts: ``not(R)`` torch, ``repeaterN(R)`` with optional ``locked by R``, ``(R) - (R)`` subtracting comparator,
``(R) if >= (R)`` comparing one, ``HOLE(R)`` or ``HOLE(R)(R)`` any kind with these rear and side reads.
``R`` is an OR of names, each with the dust steps lost on the way (``CLK-2``; ``CLK~`` leaves them open), and
constant levels 1..15.
"""
from __future__ import annotations

import random
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from ..core.circuit import Circuit
from ..core.spec import PortSpec, load_physics
from ..core.types import BlockState, BlockType, Coord, Direction, block
from ..lattice.stacking import KINDS as TILINGS
from ..physics.rules import Component, DustNode, Netlist as FlatNetlist, Reads
from ..physics.simulator import StaticRedstoneSimulator
from ..solver.anneal import Run
from ..solver.place_route import KINDS, Netlist, search_netlists
from ..verifier.explicit import flatten

FACES = ("x0", "x1", "y0", "y1", "z0", "z1")
ANY_KIND = frozenset(KINDS)
_NAME = r"[A-Za-z_][A-Za-z0-9_]*"


class SketchError(ValueError):
    def __init__(self, line: int, text: str, why: str) -> None:
        super().__init__(f"line {line}: {why}" + (f"\n    {text.strip()}" if text.strip() else ""))
        self.line, self.why = line, why


@dataclass
class Pins:
    """What one input reads; a loss of ``None`` is open."""

    reads: dict[str, int | None] = field(default_factory=dict)
    open: bool = False
    const: int = 0

    @property
    def complete(self) -> bool:
        return not self.open and None not in self.reads.values()

    def __str__(self) -> str:
        words = [n + ("~" if x is None else f"-{x}" if x else "") for n, x in self.reads.items()]
        return " | ".join(words + [str(self.const)] * (self.const > 0) + ["HOLE"] * self.open) or "0"


@dataclass
class Part:
    name: str
    kinds: frozenset[str] = ANY_KIND
    delay: int | None = 1
    rear: Pins = field(default_factory=Pins)
    side: Pins = field(default_factory=Pins)

    @property
    def complete(self) -> bool:
        return len(self.kinds) == 1 and self.delay is not None and self.rear.complete and self.side.complete

    def __str__(self) -> str:
        if len(self.kinds) > 1:
            if self.rear == self.side == Pins(open=True):
                return "HOLE"
            return f"HOLE({self.rear})" + (f"({self.side})" if self.side != Pins(open=True) else "")
        kind = next(iter(self.kinds))
        if kind == "TORCH":
            return f"not({self.rear})"
        if kind == "REPEATER":
            lock = f" locked by {self.side}" if self.side != Pins() else ""
            return f"repeater{'?' if self.delay is None else self.delay}({self.rear}){lock}"
        return f"({self.rear}) {'-' if kind == 'COMP_SUB' else 'if >='} ({self.side})"


@dataclass
class Sketch:
    name: str
    inputs: list[str]
    outputs: list[str]
    parts: list[Part] = field(default_factory=list)
    outs: dict[str, Pins] = field(default_factory=dict)
    free: int = 0
    box: Coord | None = None
    tiling: dict[str, Any] | None = None
    ports: dict[str, list[str | Coord]] = field(default_factory=dict)
    links: list[tuple[str, str]] = field(default_factory=list)
    fixed: dict[Coord, BlockState] = field(default_factory=dict)

    # -- text ---------------------------------------------------------------------------------------------
    def __str__(self) -> str:
        cell = lambda c: "({},{},{})".format(*c)  # noqa: E731
        out = [f"sketch {self.name}", f"in {' '.join(self.inputs)}", f"out {' '.join(self.outputs)}"]
        out += [f"{p.name} = {p}" for p in self.parts]
        out += [f"{q} = {self.outs[q]}" for q in self.outputs if q in self.outs]
        if self.free:
            out.append(f"free {self.free}")
        if self.box:
            out.append("box {} {} {}".format(*self.box))
        if self.tiling:
            t, up = self.tiling, self.tiling.get("axis") == "y"
            out.append(f"stack {t['kind']} {t['pitch']} {t.get('dx' if up else 'dy', 0)} {t.get('dz', 0)}" + " up" * up)
        out += [f"port {n} at " + " ".join(c if isinstance(c, str) else cell(c) for c in at)
                for n, at in self.ports.items()]
        out += [f"link {a} -> {b}" for a, b in self.links]
        for c, b in self.fixed.items():
            tail = f" {b.direction.value}" if b.block_type in (BlockType.TORCH, BlockType.REPEATER, BlockType.COMP_CMP,
                                                              BlockType.COMP_SUB) else ""
            out.append(f"fix {cell(c)} {b.block_type.name}{tail}" + (f" {b.delay}" if b.delay > 1 else ""))
        return "\n".join(out) + "\n"

    # -- meaning ------------------------------------------------------------------------------------------
    @property
    def complete(self) -> bool:
        """Nothing is left for the netlist search to decide."""
        return (not self.free and all(p.complete for p in self.parts)
                and all(q in self.outs and self.outs[q].complete for q in self.outputs))

    def _source(self, name: str, parts: int) -> int:
        names = [p.name for p in self.parts]
        return names.index(name) if name in names else parts + self.inputs.index(name)

    def netlist(self) -> Netlist:
        if not self.complete:
            raise ValueError(f"sketch {self.name} still has holes")
        n = len(self.parts)
        reads = lambda p: [[self._source(s, n), x] for s, x in p.reads.items()]  # noqa: E731
        return Netlist([[next(iter(p.kinds)), p.delay, reads(p.rear), p.rear.const, reads(p.side), p.side.const]
                        for p in self.parts], [reads(self.outs[q]) for q in self.outputs],
                       inputs=tuple(self.inputs), outputs=tuple(self.outputs))

    @classmethod
    def from_netlist(cls, n: Netlist, name: str = "netlist") -> "Sketch":
        k = len(n.parts)
        src = lambda s: f"p{s}" if s < k else n.inputs[s - k]  # noqa: E731
        pins = lambda e, c=0: Pins({src(s): x for s, x in e}, const=c)  # noqa: E731
        parts = [Part(f"p{i}", frozenset([kind]), delay, pins(rear, rc), pins(side, sc))
                 for i, (kind, delay, rear, rc, side, sc) in enumerate(n.parts)]
        return cls(name, list(n.inputs), list(n.outputs), parts, {q: pins(e) for q, e in zip(n.outputs, n.outs)})

    def mask(self) -> dict[str, Any]:
        """Options that make the netlist search fill in the holes only."""
        n = len(self.parts) + self.free

        def pin(p: Pins, constant: bool = True) -> dict[str, Any]:
            return {"must": [[self._source(s, n), 255 if x is None else x] for s, x in p.reads.items()],
                    "open": p.open, "cons": None if p.open and not p.const else p.const}

        return {"mask": [{"kinds": [k in p.kinds for k in KINDS], "delay": p.delay or 0, "rear": pin(p.rear),
                          "side": pin(p.side)} for p in self.parts],
                "mask_out": [pin(self.outs.get(q, Pins(open=True))) for q in self.outputs]}

    def port_cells(self, name: str, box: Coord, as_input: bool) -> list[Coord] | None:
        """Cells named in the geometry section; an input sits on dust, which needs a floor."""
        if name not in self.ports:
            return None
        cells = set()
        for at in self.ports[name]:
            if isinstance(at, str):
                axis, k = "xyz".index(at[0]), 0 if at[1] == "0" else box["xyz".index(at[0])] - 1
                cells |= {(x, y, z) for x in range(box[0]) for y in range(box[1]) for z in range(box[2])
                          if (x, y, z)[axis] == k}
            else:
                cells.add(at)
        return sorted(c for c in cells if all(0 <= a < b for a, b in zip(c, box)) and (c[1] > 0 or not as_input))


# ------------------------------------------------------------------------------------------------
# parser
# ------------------------------------------------------------------------------------------------
def _pins(text: str, fail) -> Pins:
    p = Pins()
    for word in (w.strip() for w in text.split("|")):
        if word in ("HOLE", "?"):
            p.open = True
        elif re.fullmatch(r"\d+", word):
            if int(word) > 15:
                raise fail(f"constant level {word} is above 15")
            p.const = max(p.const, int(word))
        elif m := re.fullmatch(rf"({_NAME})(?:-(\d+)|(~))?", word):
            if m[1] in p.reads:
                raise fail(f"{m[1]} is read twice by the same input")
            if m[2] and int(m[2]) > 14:
                raise fail(f"{word}: a signal is gone after 15 steps")
            p.reads[m[1]] = None if m[3] else int(m[2] or 0)
        else:
            raise fail(f"cannot read {word!r}; expected NAME, NAME-loss, NAME~, a level or HOLE" if word
                       else "empty term in an OR")
    return p


def _part(name: str, text: str, fail) -> Part:
    inner = r"\(([^()]*)\)"
    if text in ("HOLE", "?"):
        return Part(name, ANY_KIND, None, Pins(open=True), Pins(open=True))
    if m := re.fullmatch(rf"not\s*{inner}", text):
        return Part(name, frozenset(["TORCH"]), 1, _pins(m[1], fail))
    if m := re.fullmatch(rf"repeater([1-4?])\s*{inner}(?:\s*locked\s+by\s+(.+))?", text):
        part = Part(name, frozenset(["REPEATER"]), None if m[1] == "?" else int(m[1]), _pins(m[2], fail),
                    _pins(m[3], fail) if m[3] else Pins())
        if part.side.const or any(part.side.reads.values()):
            raise fail("a lock is a repeater or comparator pointing straight at the side: no constants, no loss")
        return part
    if m := re.fullmatch(rf"{inner}\s*(-|if\s*>=)\s*{inner}", text):
        kind = "COMP_SUB" if m[2] == "-" else "COMP_CMP"
        return Part(name, frozenset([kind]), 1, _pins(m[1], fail), _pins(m[3], fail))
    if m := re.fullmatch(rf"(?:HOLE|\?)\s*{inner}\s*(?:{inner})?", text):
        return Part(name, ANY_KIND, None, _pins(m[1], fail), Pins(open=True) if m[2] is None else _pins(m[2], fail))
    raise fail("expected not(..), repeaterN(..) [locked by ..], (..) - (..), (..) if >= (..) or HOLE")


def parse(text: str) -> Sketch:
    """Raises ``SketchError`` with the line number of the first problem."""
    s = Sketch("sketch", [], [])
    where: dict[str, tuple[int, str]] = {}
    known = lambda: {*s.inputs, *s.outputs, *(p.name for p in s.parts)}  # noqa: E731
    for no, raw in enumerate(text.splitlines(), 1):
        line = raw.split("#")[0].strip()
        if not line:
            continue
        fail = lambda why, no=no, raw=raw: SketchError(no, raw, why)  # noqa: E731
        if m := re.fullmatch(rf"({_NAME})\s*=\s*(.+)", line):
            name, body = m[1], m[2].strip()
            if name in where or name in s.inputs:
                raise fail(f"{name} is defined twice" if name in where else f"{name} is an input")
            if name in ("HOLE", "sketch", "in", "out"):
                raise fail(f"{name} is a reserved word")
            where[name] = (no, raw)
            if name in s.outputs:
                s.outs[name] = _pins(body, fail)
                if s.outs[name].const:
                    raise fail("an output cannot be a constant")
            else:
                s.parts.append(_part(name, body, fail))
            continue
        word, _, rest = line.partition(" ")
        rest = rest.strip()
        numbers = re.fullmatch(r"-?\d+(?:\s+-?\d+)*", rest) and [int(x) for x in rest.split()]
        if word == "sketch" and re.fullmatch(r"\S+", rest):
            s.name = rest
        elif word in ("in", "out") and rest:
            group = s.inputs if word == "in" else s.outputs
            for n in rest.replace(",", " ").split():
                if not re.fullmatch(_NAME, n) or n in known():
                    raise fail(f"bad or repeated port name {n!r}")
                group.append(n)
        elif word == "free" and numbers and len(numbers) == 1 and 0 <= numbers[0] <= 12:
            s.free = numbers[0]
        elif word == "box" and numbers and len(numbers) == 3 and min(numbers) > 0:
            s.box = tuple(numbers)  # type: ignore[assignment]
        elif word == "stack":
            m = re.fullmatch(rf"({'|'.join(TILINGS)})\s+(\d+)\s+(-?\d+)\s+(-?\d+)(\s+up)?", rest)
            if not m or int(m[2]) < 1:
                raise fail(f"expected: stack {'|'.join(TILINGS)} PITCH DY DZ, or for a tower PITCH DX DZ up")
            s.tiling = dict(kind=m[1], pitch=int(m[2]), dz=int(m[4]), **({"axis": "y", "dx": int(m[3])} if m[5] else
                                                                          {"dy": int(m[3])}))
        elif word == "port" and (m := re.fullmatch(rf"({_NAME})\s+at\s+(.+)", rest)):
            at: list[str | Coord] = []
            for t in re.findall(r"\([^()]*\)|\S+", m[2]):
                if t in FACES:
                    at.append(t)
                elif c := re.fullmatch(r"\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)", t):
                    at.append((int(c[1]), int(c[2]), int(c[3])))
                else:
                    raise fail(f"{t!r} is neither a face ({', '.join(FACES)}) nor a cell (x,y,z)")
            s.ports[m[1]] = at
            where[f"port {m[1]}"] = (no, raw)
        elif word == "link" and (m := re.fullmatch(rf"({_NAME})\s*->\s*({_NAME})", rest)):
            s.links.append((m[1], m[2]))
            where[f"link {m[1]}"] = (no, raw)
        elif word == "fix":
            m = re.fullmatch(r"\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)\s+(\w+)(?:\s+([NSEWU]))?(?:\s+(\d))?", rest)
            if not m or m[4] not in BlockType.__members__:
                raise fail("expected: fix (x,y,z) BLOCK [DIRECTION] [DELAY]")
            try:
                s.fixed[(int(m[1]), int(m[2]), int(m[3]))] = block(m[4], Direction(m[5] or "U"), int(m[6] or 1))
            except ValueError as e:
                raise fail(str(e).split("Value error, ")[-1].split(" [type=")[0]) from None
        else:
            raise fail(f"unknown or malformed statement {word!r}")
    _check(s, where)
    return s


def _check(s: Sketch, where: Mapping[str, tuple[int, str]]) -> None:
    at = lambda key: where.get(key, (0, ""))  # noqa: E731
    if not s.outputs:
        raise SketchError(0, "", "no outputs declared (out NAME ...)")
    kinds = {p.name: p.kinds for p in s.parts}
    for name, pins in [(p.name, q) for p in s.parts for q in (p.rear, p.side)] + list(s.outs.items()):
        for r in pins.reads:
            if r in s.outputs:
                raise SketchError(*at(name), f"{r} is an output; read the part that drives it")
            if r not in kinds and r not in s.inputs:
                raise SketchError(*at(name), f"{r} is not defined")
    for p in s.parts:
        if p.kinds == {"REPEATER"}:
            for r in p.side.reads:
                if r in s.inputs or kinds[r] == {"TORCH"}:
                    raise SketchError(*at(p.name), f"{r} cannot lock a repeater: only repeaters and comparators can")
    for n in s.ports:
        if n not in s.inputs and n not in s.outputs:
            raise SketchError(*at(f"port {n}"), f"{n} is not a port")
    for a, b in s.links:
        if a not in s.outputs or b not in s.inputs:
            raise SketchError(*at(f"link {a}"), "a link goes from an output to an input of the next copy")
    if s.box:
        for c in s.fixed:
            if not all(0 <= a < b for a, b in zip(c, s.box)):
                raise SketchError(0, "", f"fixed block at {c} lies outside the box")


# ------------------------------------------------------------------------------------------------
# running a netlist without geometry
# ------------------------------------------------------------------------------------------------
def flat_netlist(n: Netlist) -> FlatNetlist:
    """The netlist in the simulator's own form. A read with loss ``k`` becomes a chain of ``k + 1`` dusts."""
    count = len(n.parts)
    dusts: list[DustNode] = []

    def reads(e: Sequence[Sequence[int]], const: int = 0, lock: bool = False) -> Reads:
        comps, ports, ds = [], [], []
        for s, loss in e:
            if loss == 0 or lock:
                (comps if s < count else ports).append(s if s < count else s - count)
                continue
            for k in range(loss + 1):
                i = len(dusts)
                src = Reads(comps=(s,)) if s < count else Reads(ports=(s - count,))
                dusts.append(DustNode(i, (1000 + i, 0, 0), src if k == 0 else Reads(), () if k == 0 else (i - 1,)))
            ds.append(len(dusts) - 1)
        return Reads(const, tuple(comps), tuple(ds), tuple(ports))

    # a part that points straight at a repeater or comparator has a higher tick priority; one that locks always does
    front = {s for kind, _, _, _, side, _ in n.parts if kind == "REPEATER" for s, _ in side}
    front |= {i for i, x in enumerate(n.faces) if x}
    comps = tuple(Component(i, (i, 0, 0), BlockType[kind], Direction.E, 2 * delay if kind == "REPEATER" else 2,
                            reads(rear, rc), reads(side, sc, kind == "REPEATER"), i in front)
                  for i, (kind, delay, rear, rc, side, sc) in enumerate(n.parts))
    outs = {q: reads(e) for q, e in zip(n.outputs, n.outs)}
    return FlatNetlist(comps, tuple(dusts), tuple(n.inputs), outs, load_physics())


def network_of(circuit: Circuit, inputs: Sequence[PortSpec], outputs: Sequence[PortSpec]) -> Netlist:
    """The network that a layout realises. Outputs may not touch a redstone block."""
    net = StaticRedstoneSimulator(circuit, inputs, outputs).net
    flat, n = flatten(net), len(net.comps)
    if any(r.const for r in flat.outputs.values()):
        raise ValueError("an output that a redstone block powers has no place in a network")
    reads = lambda r: [[i, k] for i, k in r.comps] + [[n + i, k] for i, k in r.ports]  # noqa: E731
    parts = [[c.kind.name, c.delay_gt // 2, reads(a), a.const, reads(b), b.const]
             for c, a, b in zip(net.comps, flat.rear, flat.side)]
    return Netlist(parts, [reads(r) for r in flat.outputs.values()], inputs=tuple(net.ports),
                   outputs=tuple(flat.outputs))


def netlist_simulator(n: Netlist, order: str = "fifo", seed: int = 0) -> StaticRedstoneSimulator:
    return StaticRedstoneSimulator.from_netlist(flat_netlist(n), order, seed)


def mismatches(sim: StaticRedstoneSimulator, runs: Sequence[Run], modes: Mapping[str, str]
               ) -> list[tuple[int, str]]:
    """(segment, text) where the outputs differ from what the runs expect ("bool" on/off, "level" exact, "toggle" flips only)."""
    bad = []
    for r in runs:
        sim.reset(dict(r.init))
        for _ in range(r.settle_gt):
            sim.step(dict(r.init))
        prev, last = sim.outputs(), dict.fromkeys(modes, 0)
        for k, seg in enumerate(r.segments):
            for _ in range(seg.gt):
                sim.step(dict(seg.levels))
            got = sim.outputs()
            for q, want in seg.expect.items():
                if modes[q] == "toggle":
                    ok = ((got[q] > 0) != (prev[q] > 0)) == ((want > 0) != (last[q] > 0))
                    last[q], prev[q] = want, got[q]
                else:
                    ok = got[q] == want if modes[q] == "level" else (got[q] > 0) == (want > 0)
                if not ok:
                    bad.append((k, f"after {dict(seg.levels)} for {seg.gt} gt, {q} is {got[q]} and not {want}"))
    return bad


def behaves(n: Netlist, runs: Sequence[Run], modes: Mapping[str, str], seeds: int = 3) -> bool:
    """The netlist passes all runs in the default order and in ``seeds`` random update orders."""
    return all(not mismatches(netlist_simulator(n, "random" if k else "fifo", k), runs, modes)
               for k in range(seeds + 1))


def fill(sketch: Sketch, runs: Sequence[Run], modes: Mapping[str, str], **options: Any) -> list[Netlist]:
    """Netlists that complete the sketch and pass ``runs``, simplest first. A sketch without holes is only tested."""
    if sketch.complete:
        n = sketch.netlist()
        return [n] if behaves(n, runs, modes) else []
    return search_netlists(len(sketch.parts) + sketch.free, sketch.inputs, {q: modes[q] for q in sketch.outputs}, runs,
                           **{**sketch.mask(), **options})


def random_sketch(rng: random.Random, netlist: Netlist, holes: int = 2) -> Sketch:
    """Punch holes into a known netlist: the starting point for variations on a design."""
    s = Sketch.from_netlist(netlist, "variation")
    for p in rng.sample(s.parts, min(holes, len(s.parts))):
        p.kinds, p.delay, p.rear, p.side = ANY_KIND, None, Pins(open=True), Pins(open=True)
    return s
