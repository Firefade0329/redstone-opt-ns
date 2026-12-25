"""Large-neighbourhood compression of a working circuit.

Two moves, both exact re-solves with CP-SAT where most blocks are frozen:

* *window*: free all voxels of a small 3D window and ask for a strictly cheaper layout;
* *shrink*: delete one plane of voxels, push the two halves together, free ``seam`` planes on either side of
  the cut and ask for any working layout in the smaller box.

The problem may be a truth table, waveforms, or both.

Every accepted circuit went through ``synthesize`` and therefore through both simulators.
"""
from __future__ import annotations

import random
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from itertools import product
from typing import Any

from ..core.circuit import Circuit
from ..core.spec import PhysicsConfig, PortSpec
from ..core.types import ACTIVE, Coord
from .cpsat_lattice import Tiling, single
from .cpsat_physics import DEFAULT_OBJECTIVE, PALETTE_BASIC, Problem, Solution, palette_states, synthesize

TilingFor = Callable[[Coord], Tiling]


def circuit_cost(c: Circuit, objective: Mapping[str, float] = DEFAULT_OBJECTIVE) -> float:
    return sum(objective.get("block_count", 0) + (objective.get("component_count", 0) if b.block_type in ACTIVE else 0)
               for b in c.blocks.values())


@dataclass
class LnsResult:
    best: Solution
    box: Coord
    cost: float
    history: list[dict[str, Any]] = field(default_factory=list)
    #: True if every window was proven unable to improve the final circuit
    window_optimal: bool = False


@dataclass
class Compressor:
    problem: Problem
    start: Solution
    box: Coord
    tiling_for: TilingFor = single
    palette: Iterable[str] = PALETTE_BASIC
    objective: Mapping[str, float] = field(default_factory=lambda: dict(DEFAULT_OBJECTIVE))
    window: Coord = (3, 3, 3)
    shrink_axes: str = "yz"
    #: planes freed on each side of a removed plane
    seam: int = 1
    free_ports: bool = False
    #: voxels a port may move to (with ``free_ports``); default: every freed voxel
    port_spots: Callable[[str, Coord, Coord], bool] | None = None
    max_run: int | None = None
    race: str = "basic"
    ends: bool = False
    workers: int = 2
    window_time: float = 10.0
    physics: PhysicsConfig | None = None
    seed: int = 0
    on_improve: Callable[[Solution, Coord], None] | None = None
    params: Mapping[str, Any] | None = None

    def run(self, time_limit: float = 120.0) -> LnsResult:
        self._deadline = time.monotonic() + time_limit
        self._rng = random.Random(self.seed)
        self._history: list[dict[str, Any]] = []
        cur, box = self.start, self.box
        if self._solve(cur, box, set(), None, None)[0] == "INFEASIBLE":
            raise ValueError("the start circuit does not meet the problem as encoded (latency, race rule, ends, max_run)")
        done = False
        while time.monotonic() < self._deadline and not done:
            smaller = self._shrink(cur, box)
            if smaller:
                cur, box = smaller
                continue
            better, done = self._windows(cur, box)
            if better is cur and not done:
                break                                     # some window timed out; no proof, no gain
            cur = better
        return LnsResult(cur, box, circuit_cost(cur.circuit, self.objective), self._history, done)

    # -- one sub-problem ---------------------------------------------------------------------------------
    def _solve(self, cur: Solution, box: Coord, free: set[Coord], objective: Mapping[str, float] | None,
               max_cost: float | None) -> tuple[str, Solution | None]:
        left = min(self.window_time, self._deadline - time.monotonic())
        if left <= 0:
            return "UNKNOWN", None
        states = palette_states(self.palette)
        c = cur.circuit
        domains = {v: (list(dict.fromkeys([*states, c.get(v)])) if v in free else [c.get(v)])
                   for v in product(*(range(n) for n in box))}
        fixed = replace(self.problem, inputs=cur.inputs, outputs=cur.outputs)
        choices = None
        if self.free_ports:
            ok = self.port_spots or (lambda name, v, b: True)
            choices = {p.name: sorted({p.coord, *(v for v in free if ok(p.name, v, box))})
                       for p in (*cur.inputs, *cur.outputs)}
        try:
            r = synthesize(fixed, box, self.tiling_for(box), self.palette, left, objective, cur, port_choices=choices,
                           domains=domains, race=self.race, physics=self.physics, workers=self.workers,
                           seed=self._rng.randrange(1 << 30), ends=self.ends, max_run=self.max_run,
                           max_cost=max_cost, params=self.params)
        except ValueError:                                 # a frozen block or port lost its support
            return "INFEASIBLE", None
        return r.status, r.best

    # -- moves ----------------------------------------------------------------------------------------------
    def _windows(self, cur: Solution, box: Coord) -> tuple[Solution, bool]:
        size = tuple(min(a, b) for a, b in zip(self.window, box))
        spots = list(product(*(range(b - s + 1) for b, s in zip(box, size))))
        self._rng.shuffle(spots)
        proven = True
        for o in spots:
            free = {tuple(a + d for a, d in zip(o, off)) for off in product(*(range(s) for s in size))}
            cost = circuit_cost(cur.circuit, self.objective)
            status, best = self._solve(cur, box, free, self.objective, cost - 1)
            if best is not None:
                self._note("window", box, best, at=o)
                return best, False
            proven &= status == "INFEASIBLE"
            if time.monotonic() >= self._deadline:
                return cur, False
        return cur, proven

    def _shrink(self, cur: Solution, box: Coord) -> tuple[Solution, Coord] | None:
        axes = ["xyz".index(a) for a in self.shrink_axes]
        moves = [(a, k) for a in axes for k in range(box[a]) if box[a] > 1]
        self._rng.shuffle(moves)
        for axis, k in moves:
            new_box: Coord = tuple(n - (i == axis) for i, n in enumerate(box))  # type: ignore[assignment]

            def move(c: Coord) -> Coord:
                x = min(c[axis] - (c[axis] > k), new_box[axis] - 1)
                return tuple(x if i == axis else n for i, n in enumerate(c))  # type: ignore[return-value]

            blocks = {move(c): b for c, b in cur.circuit.blocks.items() if c[axis] != k}
            shift = lambda ps: [p.model_copy(update={"coord": move(p.coord)}) for p in ps]  # noqa: E731
            guess = Solution(Circuit(name=cur.circuit.name, blocks=blocks), shift(cur.inputs), shift(cur.outputs), 0.0)
            seam = range(k - self.seam, k + self.seam)
            free = {v for v in product(*(range(n) for n in new_box)) if v[axis] in seam}
            status, best = self._solve(guess, new_box, free, None, None)
            if best is not None:
                self._note("shrink", new_box, best, axis="xyz"[axis], plane=k)
                return best, new_box
            if time.monotonic() >= self._deadline:
                break
        return None

    def _note(self, move: str, box: Coord, sol: Solution, **info: Any) -> None:
        self._history.append({"move": move, "box": box, "cost": circuit_cost(sol.circuit, self.objective), **info})
        if self.on_improve:
            self.on_improve(sol, box)


def compress(problem: Problem, start: Solution, box: Coord, time_limit: float = 120.0, **options: Any) -> LnsResult:
    """Shortcut for ``Compressor(problem, start, box, **options).run(time_limit)``."""
    return Compressor(problem, start, box, **options).run(time_limit)


def solution_from_circuit(circuit: Circuit, problem: Problem,
                          ports: Mapping[str, Coord] | None = None) -> Solution:
    """Wrap an existing circuit, e.g. one found by another engine, so that it can be compressed."""
    place = lambda ps: [p.model_copy(update={"coord": ports[p.name]}) if ports and p.name in ports else p  # noqa: E731
                        for p in ps]
    return Solution(circuit, place(problem.inputs), place(problem.outputs), circuit_cost(circuit))


def ports_from_metadata(circuit: Circuit) -> tuple[list[PortSpec], list[PortSpec]]:
    """Ports stored by ``Solution.to_circuit``."""
    get = lambda k: [PortSpec(**{**p, "coord": tuple(p["coord"])}) for p in circuit.metadata[k]]  # noqa: E731
    return get("inputs"), get("outputs")
