"""Place networks that are too large for one exact search: grow the layout window by window.

The parts start scattered in the box without any wiring. Each step frees a few dozen cells, usually around both
ends of a connection that is still missing or along a path between them, and lets ``cpsat_route`` find the best
content for them while everything else stays. "Best" is as many connections as possible, then as few blocks as
possible, so finished wiring keeps shrinking and makes room. A connection that stays missing gets more and more
valuable, until others are given up for it and have to find another way. When nothing helps any longer, much larger
pieces are filled anew. Nothing unwanted ever appears on the way: a layout without missing connections realises the
network exactly.
"""
from __future__ import annotations

import random
import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import product
from typing import Any

from ..core.types import AIR, HORIZONTAL_DIRS, BlockState, BlockType, Coord, block, offset_coord
from .anneal import Found, InPort, OutPort
from .cpsat_physics import palette_states
from .cpsat_route import KIND, WIRES, Order, Stack, route
from .place_route import Netlist


@dataclass
class _State:
    layout: Found
    wiring: int
    missing: list[tuple[Any, ...]]
    cells: dict[int, Coord]
    #: the dust that carries each source
    nets: dict[int, list[Coord]]


@dataclass
class LayoutGrower:
    net: Netlist
    dims: Coord
    inputs: Sequence[InPort]
    outputs: Sequence[OutPort]
    tiling: Mapping[str, Any]
    link: tuple[str, str] | None = None
    exact: bool = False
    seed: int = 0
    name: str = "grown"
    #: seconds for one window, and how long to wait for a better one after a success
    step_time: float = 5.0
    patience: float = 2.0
    #: with so few missing connections it pays to ask first whether the window can hold one more at all
    seek: int = 5
    #: blocks of wiring that a layout may have more than the best one while others are tried
    spare: int = 8
    #: most cells that are filled anew at once, one of these at random: large windows find more, small ones are quick
    windows: Sequence[int] = (50, 80, 110)
    #: but never more than this part of the box
    share: float = .6
    #: blocks that a connection may cost, and how much more with every window in which it stays missing
    worth: float = 20
    raises: float = 1
    #: windows without a new best layout until the windows get more time, and until everything starts anew
    stuck: int = 25
    give_up: int = 200
    log: Callable[[str], None] | None = None
    #: further rules for the losses at comparator pins, see ``cpsat_route``
    orders: Sequence[Order] = ()
    steps: int = field(default=0, init=False)
    #: connections that the best layout so far lacks; -1 before there is any
    missing: int = field(default=-1, init=False)

    def __post_init__(self) -> None:
        if self.link:
            # copies only meet at their faces; a linked inlet that wanders off would have to be brought back
            face = [v for v in product(*map(range, self.dims)) if self._beyond(v)]
            self.inputs = [replace(p, cells=[v for v in face if p.cells is None or v in p.cells])
                           if p.name == self.link[1] else p for p in self.inputs]

    def run(self, seconds: float) -> Found | None:
        """A complete layout, or ``None`` when the time is up."""
        t0, rng = time.monotonic(), random.Random(self.seed)
        cells = list(product(*map(range, self.dims)))
        while time.monotonic() < t0 + seconds:
            if found := self._attempt(rng, cells, t0, t0 + seconds):
                return found
        return None

    def refit(self, guess: Found, free: set[Coord], seconds: float) -> Found | None:
        """The same from a layout that was pushed into this box: only the cells in ``free`` are filled anew at
        first, and whatever breaks there is repaired window by window."""
        t0, rng = time.monotonic(), random.Random(self.seed)
        cells = list(product(*map(range, self.dims)))
        ports = {p.name: p.coord for p in (*guess.inputs, *guess.outputs)}
        dom = {v: self._states() if v in free else [guess.circuit.get(v)] for v in cells}
        near = [replace(p, cells=[v for v in (cells if p.cells is None else p.cells)
                                  if v in free or v == ports[p.name]]) for p in (*self.inputs, *self.outputs)]
        if any(not p.cells for p in near):
            return None
        k = len(self.inputs)
        cur = self._solve(near[:k], near[k:], dom, [None] * len(self.net.parts), rng, 2 * self.step_time)
        return cur and self._improve(cur, rng, cells, t0, t0 + seconds)

    def _attempt(self, rng: random.Random, cells: Sequence[Coord], t0: float, end: float) -> Found | None:
        cur = self._start(rng, cells, end)
        return cur and self._improve(cur, rng, cells, t0, end)

    def _improve(self, cur: _State, rng: random.Random, cells: Sequence[Coord], t0: float, end: float) -> Found | None:
        best, gain = (len(cur.missing), cur.wiring), self.steps
        worth: dict[tuple[Any, ...], float] = defaultdict(lambda: self.worth)
        cost = lambda s: s.wiring + sum(worth[c] for c in s.missing)  # noqa: E731
        self._tell(t0, cur)
        while cur.missing and time.monotonic() < end and self.steps - gain < self.give_up:
            self.steps += 1
            # with little left to do, wander among equally good layouts most of the time
            late = len(cur.missing) <= self.seek
            room = best[1] + self.spare if late and rng.random() < .75 else None
            new = self._window(cur, rng, cells, worth, self.steps - gain > self.stuck, room)
            if new and (cost(new) <= cost(cur) or room and cost(new) - new.wiring <= cost(cur) - cur.wiring):
                cur = new
                if (now := (len(cur.missing), cur.wiring)) < best:
                    if now[0] < best[0]:
                        self._tell(t0, cur)
                    best, gain = now, self.steps
            for c in cur.missing:
                worth[c] += self.raises
        return None if cur.missing else cur.layout

    def _tell(self, t0: float, s: _State) -> None:
        self.missing = len(s.missing) if self.missing < 0 else min(self.missing, len(s.missing))
        if self.log:
            self.log(f"{time.monotonic() - t0:.0f} s, window {self.steps}: {len(s.missing)} connections missing")

    def _start(self, rng: random.Random, cells: Sequence[Coord], end: float) -> _State | None:
        """Parts and ports far apart from each other, on single blocks."""
        while time.monotonic() < end:
            taken: list[Coord] = []

            def pick(spots: Sequence[Coord]) -> Coord | None:
                far = [v for v in spots if v[1] and all(sum(abs(x - y) for x, y in zip(v, q)) >= 3 for q in taken)]
                taken.append(rng.choice(far) if far else (-9, -9, -9))
                return taken[-1] if far else None

            ports = {p.name: pick(cells if p.cells is None else p.cells) for p in self.inputs}
            parts = [pick(cells) for _ in self.net.parts]
            if None in ports.values() or None in parts:
                continue
            dom: dict[Coord, list[BlockState]] = {v: [AIR, block(BlockType.SOLID)] for v in cells}
            for v in ports.values():
                dom[v] = [block(BlockType.DUST)]
            for (kind, delay, *_), v in zip(self.net.parts, parts):
                dom[v] = [s for s in palette_states([f"REPEATER:{delay}" if kind == "REPEATER" else kind])
                          if s.block_type is KIND[kind]]
            ins = [replace(p, cells=[ports[p.name]]) for p in self.inputs]
            if s := self._solve(ins, self.outputs, dom, parts, rng, self.step_time):
                return s
        return None

    def _window(self, cur: _State, rng: random.Random, cells: Sequence[Coord],
                worth: Mapping[tuple[Any, ...], float], stuck: bool, room: int | None = None
                ) -> _State | None:
        """Fill some cells anew, twice as many with far more time when small steps do not help any longer."""
        n, layout = len(self.net.parts), cur.layout
        ports = {p.name: p.coord for p in (*layout.inputs, *layout.outputs)}
        ends = self._gap(cur, ports, rng) if rng.random() < .65 else [rng.choice(cells)]
        rng.shuffle(ends)
        most = min(rng.choice(self.windows) * (1 + stuck), int((self.share + .2 * stuck) * len(cells)))
        free = self._corridor(*ends, rng, cells, most) if len(ends) == 2 and rng.random() < .55 else \
            self._boxes(ends, rng, cells, most)
        states = self._states()
        dom = {v: states if v in free else [layout.circuit.get(v)] for v in cells}

        def movable(p: InPort | OutPort) -> InPort | OutPort:
            if self.link and p.name == self.link[0]:
                return p
            return replace(p, cells=[v for v in (cells if p.cells is None else p.cells)
                                     if v in free or v == ports[p.name]])

        keep = [None if cur.cells[i] in free else cur.cells[i] for i in range(n)]
        return self._solve([movable(p) for p in self.inputs], [movable(p) for p in self.outputs], dom, keep, rng,
                           self.step_time * (8 if stuck else 1), cur, worth, room, self.patience * (10 if stuck else 1))

    def _gap(self, cur: _State, ports: Mapping[str, Coord], rng: random.Random) -> list[Coord]:
        """Both ends of a missing connection: where it has to go, and the closest place that has the signal."""
        n = len(self.net.parts)
        reader, *_, signal = rng.choice(cur.missing)
        signals = [signal]
        if reader == "link":
            # it leaves this copy next to the inlet of the following one
            signals = [s for s, _ in self.net.outs[list(self.net.outputs).index(self.link[0])]]  # type: ignore[index]
            inlet = ports[self.link[1]]                                                         # type: ignore[index]
            doors = [v for v in cur.nets[signal] if self._beyond(v)]     # the inlet could move along its own wire
            goal = rng.choice(self._beyond(rng.choice(doors) if doors and rng.random() < .3 else inlet))
        else:
            goal = ports[reader] if isinstance(reader, str) else cur.cells[reader]
        have = [v for s in signals for v in (cur.cells[s] if s < n else ports[self.net.inputs[s - n]], *cur.nets[s])]
        gap = lambda v: sum(abs(x - y) for x, y in zip(v, goal))  # noqa: E731
        return [min(have, key=gap) if rng.random() < .7 else rng.choice(have), goal]

    def _beyond(self, v: Coord) -> list[Coord]:
        """The cells of this copy that lie next to ``v`` of a neighbouring one."""
        stack = Stack(self.dims, self.tiling)
        return [q[0] for d in HORIZONTAL_DIRS if (q := stack.locate(offset_coord(v, d))) and q[1]]

    def _states(self) -> list[BlockState]:
        kinds = sorted({f"REPEATER:{p[1]}" if p[0] == "REPEATER" else p[0] for p in self.net.parts})
        return [AIR, *palette_states([*WIRES, *kinds])]

    def _corridor(self, a: Coord, b: Coord, rng: random.Random, cells: Sequence[Coord], most: int
                  ) -> set[Coord]:
        """Everything next to a random staircase from one cell to the other."""
        c, path = list(a), [a]
        while tuple(c) != b:
            i = rng.choice([i for i in range(3) if c[i] != b[i]])
            c[i] += 1 if b[i] > c[i] else -1
            path.append(tuple(c))  # type: ignore[arg-type]
        wide = {v for v in cells if any(max(abs(x - y) for x, y in zip(v, q)) <= 1 for q in path)}
        return wide if len(wide) <= most else {
            v for v in wide if any(sum(abs(x - y) for x, y in zip(v, q)) <= 1 for q in path)}

    def _boxes(self, centres: Sequence[Coord], rng: random.Random, cells: Sequence[Coord], most: int
               ) -> set[Coord]:
        free: set[Coord] = set()
        for c in centres:
            size = rng.choice((2, 3, 3, 3, 4, 4))
            low = [max(0, min(x - rng.randrange(size), m - size)) for x, m in zip(c, self.dims)]
            some = {v for v in cells if all(a <= x < a + size for x, a in zip(v, low))}
            if len(free | some) <= most:
                free |= some
        return free

    def _solve(self, ins: Sequence[InPort], outs: Sequence[OutPort], dom: Mapping[Coord, list[BlockState]],
               near: Sequence[Coord | None], rng: random.Random, seconds: float, start: _State | None = None,
               worth: Mapping[tuple[Any, ...], float] | None = None, room: int | None = None,
               patience: float | None = None) -> _State | None:
        late = start is not None and len(start.missing) <= self.seek
        _, found, stats = route(self.net, self.dims, ins, outs, self.tiling, link=self.link, exact=self.exact,
                                orders=self.orders, partial=True, domains=dom, near=near, radius=0, hint=start and start.layout,
                                hint_cells=start and start.cells, worth=worth, seek=.6 * seconds if late else 0,
                                room=room, time_limit=seconds, patience=(patience or self.patience) / (1 + 2 * late),
                                seed=rng.randrange(10 ** 6), name=self.name)
        return _State(found, stats["wiring"], stats["missing"], stats["cells"], stats["nets"]) if found else None
