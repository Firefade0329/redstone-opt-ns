"""Place networks that are too large for one exact search: grow the layout window by window.

The parts start scattered in the box without any wiring. Each step frees a few dozen cells, usually around both
ends of a connection that is still missing or along a path between them, and lets ``cpsat_route`` find the best
content for them while everything else stays. "Best" is as many connections as possible, then as few blocks as
possible, so finished wiring keeps shrinking and makes room. Nothing unwanted ever appears on the way: a layout
without missing connections realises the network exactly.
"""
from __future__ import annotations

import random
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import product
from typing import Any

from ..core.types import AIR, BlockState, BlockType, Coord, block
from .anneal import Found, InPort, OutPort
from .cpsat_physics import palette_states
from .cpsat_route import KIND, WIRES, route
from .place_route import Netlist


@dataclass
class _State:
    layout: Found
    cost: float
    missing: list[tuple[Any, ...]]
    cells: dict[int, Coord]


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
    #: windows without progress until steps back are allowed, until the best layout so far is taken up again, and
    #: until everything starts anew
    stuck: int = 12
    restart: int = 40
    give_up: int = 130
    log: Callable[[str], None] | None = None
    steps: int = field(default=0, init=False)
    #: connections that the best layout so far lacks; -1 before there is any
    missing: int = field(default=-1, init=False)

    def run(self, seconds: float) -> Found | None:
        """A complete layout, or ``None`` when the time is up."""
        t0, rng = time.monotonic(), random.Random(self.seed)
        cells = list(product(*map(range, self.dims)))
        while time.monotonic() < t0 + seconds:
            if found := self._attempt(rng, cells, t0, t0 + seconds):
                return found
        return None

    def _attempt(self, rng: random.Random, cells: Sequence[Coord], t0: float, end: float) -> Found | None:
        best = cur = self._start(rng, cells, end)
        if cur is None or best is None:
            return None
        self._tell(t0, cur)
        gain = retry = self.steps  # the last new best layout, and the last return to it
        while cur.missing and time.monotonic() < end and self.steps - gain < self.give_up:
            self.steps += 1
            idle = self.steps - max(gain, retry)
            back = idle > self.stuck and rng.random() < .5
            new = self._window(cur, rng, cells, back, 2 if idle > 2 * self.stuck else 1)
            if new and (new.cost <= cur.cost or back and new.cost <= best.cost + 28):
                cur = new
                if cur.cost < best.cost:
                    if len(cur.missing) < len(best.missing):
                        self._tell(t0, cur)
                    best, gain = cur, self.steps
            elif idle > self.restart:
                cur, retry = best, self.steps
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

            ports = {p.name: pick(p.cells if p.cells is not None else cells) for p in self.inputs}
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

    def _window(self, cur: _State, rng: random.Random, cells: Sequence[Coord], back: bool, more: float
                ) -> _State | None:
        """Fill some cells anew. With ``back`` one part inside has to leave its cell, whatever that costs."""
        n, layout = len(self.net.parts), cur.layout
        ports = {p.name: p.coord for p in (*layout.inputs, *layout.outputs)}

        def where(x: int | str) -> Coord:
            """The cell of a part or port in the notation of ``missing``."""
            if x == "link":
                x = self.net.outs[list(self.net.outputs).index(self.link[0])][0][0]  # type: ignore[index]
            if isinstance(x, str):
                return ports[x]
            return cur.cells[x] if x < n else ports[self.net.inputs[x - n]]

        gap = rng.choice(cur.missing)
        ends = [where(gap[0]), where(gap[-1])] if rng.random() < .65 else [rng.choice(cells)]
        rng.shuffle(ends)
        free = self._corridor(*ends, rng, cells) if len(ends) == 2 and rng.random() < .55 else \
            self._boxes(ends, rng, cells)
        same = lambda v: [layout.circuit.get(v)]  # noqa: E731
        states = [AIR, *palette_states([*WIRES, *sorted({f"REPEATER:{p[1]}" if p[0] == "REPEATER" else p[0]
                                                         for p in self.net.parts})])]
        dom = {v: states if v in free else same(v) for v in cells}
        if back:
            inside = [v for v in cur.cells.values() if v in free]
            if not inside:
                return None
            v = rng.choice(inside)
            dom[v] = [s for s in states if s.block_type is not layout.circuit.get(v).block_type]

        def movable(p: InPort | OutPort) -> InPort | OutPort:
            if self.link and p.name == self.link[0]:
                return p
            return replace(p, cells=[v for v in (cells if p.cells is None else p.cells)
                                     if v in free or v == ports[p.name]])

        keep = [None if cur.cells[i] in free else cur.cells[i] for i in range(n)]
        return self._solve([movable(p) for p in self.inputs], [movable(p) for p in self.outputs], dom, keep, rng,
                           more * self.step_time, None if back else cur)

    def _corridor(self, a: Coord, b: Coord, rng: random.Random, cells: Sequence[Coord]) -> set[Coord]:
        """Everything next to a random staircase from one cell to the other."""
        c, path = list(a), [a]
        while tuple(c) != b:
            i = rng.choice([i for i in range(3) if c[i] != b[i]])
            c[i] += 1 if b[i] > c[i] else -1
            path.append(tuple(c))  # type: ignore[arg-type]
        wide = {v for v in cells if any(max(abs(x - y) for x, y in zip(v, q)) <= 1 for q in path)}
        return wide if len(wide) <= 110 else {
            v for v in wide if any(sum(abs(x - y) for x, y in zip(v, q)) <= 1 for q in path)}

    def _boxes(self, centres: Sequence[Coord], rng: random.Random, cells: Sequence[Coord]) -> set[Coord]:
        free: set[Coord] = set()
        for c in centres:
            size = rng.choice((2, 3, 3, 3, 4, 4))
            low = [max(0, min(x - rng.randrange(size), m - size)) for x, m in zip(c, self.dims)]
            some = {v for v in cells if all(a <= x < a + size for x, a in zip(v, low))}
            if len(free | some) <= (80 if free else 125):
                free |= some
        return free

    def _solve(self, ins: Sequence[InPort], outs: Sequence[OutPort], dom: Mapping[Coord, list[BlockState]],
               near: Sequence[Coord | None], rng: random.Random, seconds: float, start: _State | None = None
               ) -> _State | None:
        _, found, stats = route(self.net, self.dims, ins, outs, self.tiling, link=self.link, exact=self.exact,
                                partial=True, domains=dom, near=near, radius=0, time_limit=seconds,
                                hint=start and start.layout, hint_cells=start and start.cells,
                                patience=self.patience, seed=rng.randrange(10 ** 6), name=self.name)
        return _State(found, stats["cost"], stats["missing"], stats["cells"]) if found else None
