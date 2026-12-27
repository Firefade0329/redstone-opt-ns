"""How strong an input has to be, and how strong an output is.

The checks drive every on/off input at the full level 15. Real wires lose one level per block, and circuits that compare
levels may then give wrong answers. ``weakest_input`` finds out by simulation from which level on a design works whatever
mix of levels arrives; 15 means that a repeater has to stand right in front of the port.
"""
from __future__ import annotations

import random
from collections.abc import Iterator, Sequence
from itertools import product

from ..physics.simulator import StaticRedstoneSimulator
from ..solver.anneal import Found, Run, Segment
from .dsl import mismatches
from .task import Task

_MOST = 200


def _mixes(n: int, low: int) -> Iterator[tuple[int, ...]]:
    """Level vectors from ``low`` to 15 that contain ``low``; the corners and random ones if there are many."""
    if (16 - low) ** n <= _MOST:
        yield from (x for x in product(range(low, 16), repeat=n) if low in x)
        return
    yield from (x for x in product((low, 15), repeat=n) if low in x)
    rng = random.Random(low)
    for _ in range(_MOST):
        x = [rng.randint(low, 15) for _ in range(n)]
        x[rng.randrange(n)] = low
        yield tuple(x)


def weakest_input(task: Task, f: Found) -> int:
    """The lowest level so that every on/off input may arrive with any strength from there to 15."""
    names = [p.name for p in task.spec.ports.inputs if p.domain == "binary_15"]
    runs = task.runs(seed=0)

    def scaled(levels: dict[str, int]) -> list[Run]:
        to = lambda x: {k: levels.get(k, 15) if v and k in levels else v for k, v in x.items()}  # noqa: E731
        return [Run(to(r.init), [Segment(to(s.levels), s.gt, s.expect) for s in r.segments], r.settle_gt) for r in runs]

    def works(mix: Sequence[int]) -> bool:
        some = scaled(dict(zip(names, mix)))
        return not any(mismatches(StaticRedstoneSimulator(f.circuit, f.inputs, f.outputs, order=order, seed=1), some,
                                  task.modes) for order in ("fifo", "random"))

    low = 15
    while low > 1 and all(works(x) for x in _mixes(len(names), low - 1)):
        low -= 1
    return low


def weakest_output(task: Task, f: Found) -> dict[str, int]:
    """The lowest level of every on/off output while it is on and at rest, with all inputs at full strength."""
    low: dict[str, int] = {}
    sim = StaticRedstoneSimulator(f.circuit, f.inputs, f.outputs)
    for r in task.runs(seed=0):
        sim.reset(dict(r.init))
        for _ in range(r.settle_gt):
            sim.step(dict(r.init))
        for s in r.segments:
            for _ in range(s.gt):
                sim.step(dict(s.levels))
            if not s.expect:
                continue
            for q, x in sim.outputs().items():
                if x and task.modes[q] != "level":
                    low[q] = min(low.get(q, 15), x)
    return low


__all__ = ["weakest_input", "weakest_output"]
