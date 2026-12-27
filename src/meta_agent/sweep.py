"""Small circuits, systematically: every simple network in every small box and stacking.

::

    python -m src.meta_agent.sweep configs/benchmarks/t_flip_flop.yaml --parts 4 --latency 4 --below 45 --out OUT

The orchestrator divides its time between many ideas. A task that a handful of parts can do deserves the opposite:
collect the networks that work for all input sequences and update orders, sort them by how much wiring they need, and
ask the exact solver about each of them in each box, simplest networks first. Whatever comes out passes the same
checks as everywhere else (``Task.verify``) before it counts. The last line of a run counts the answers. "does not fit" is a
proof for that network and box; cases that are open, that were refused by the checks or had no time left prove nothing.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import random
import time
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from ..core.spec import CircuitSpec
from ..core.types import Coord
from ..solver.anneal import Found
from ..solver.cpsat_layout import embed
from ..solver.place_route import Netlist, search_netlists, wiring_effort
from .dsl import netlist_simulator
from .orchestrator import check_net, geometries, volume, width_allows
from .pareto_archive import Design, ParetoArchive, stack_text
from .task import Task, Tiling, Verdict, part_count, stack_volume

#: chances of the kinds of parts: the usual mix, and one with more repeaters, for circuits that keep a state in one
MIXES = ({"TORCH": 3.0, "REPEATER": 3.0, "COMP_CMP": 0.7, "COMP_SUB": 2.0},
         {"TORCH": 1.0, "REPEATER": 5.0, "COMP_CMP": 2.0, "COMP_SUB": 2.0})


def family(n: Netlist) -> str:
    """Equal for networks that differ in dust losses and constant levels only: the loss rules cover those."""
    return json.dumps([[[p[0], p[1], sorted(s for s, _ in p[2]), p[3] > 0, sorted(s for s, _ in p[4]), p[5] > 0]
                        for p in n.parts], [sorted(s for s, _ in o) for o in n.outs]])


class Sweep:
    def __init__(self, spec: CircuitSpec, threads: int = 4, seed: int = 1, log: Callable[[str], Any] = print) -> None:
        self.spec, self.task, self.threads, self.seed, self.log = spec, Task.of(spec), threads, seed, log
        self.runs = self.task.runs(seed)

    # -- networks -----------------------------------------------------------------------------------------
    def networks(self, parts: Iterable[int], latency_gt: int, seconds: float = 60, most: int = 40) -> list[Netlist]:
        """The ``most`` simplest networks that are fast enough and hold for all input sequences and update orders,
        with the dust losses they tolerate, and variants of them with a repeater more."""
        task, parts = self.task, list(parts)
        ways = [(n, c, m) for n in parts for c in task.consts for m in ((task.kinds,) if task.kinds else MIXES)]
        best: dict[str, Netlist] = {}
        for n, consts, kinds in ways:
            for net in search_netlists(n, task.ins, {q: task.modes[q] for q in task.outs}, self.runs, kinds=kinds,
                                       max_loss=task.max_loss, consts=consts, seconds=seconds / len(ways),
                                       threads=self.threads, seed=self.seed, want=4000, slack=3, t_hi=6, t_lo=.5,
                                       w_yield=2 if task.analog_out else 6, sweep=200_000):
                key = family(net)
                if net.locks_are_direct() and (key not in best or best[key].tolerance < net.tolerance):
                    best[key] = net
        nets = sorted(best.values(), key=lambda n: (len(n.parts), wiring_effort(n)))
        with multiprocessing.get_context("fork").Pool(self.threads) as pool:
            fast = pool.map(_holds, [(task, n, latency_gt) for n in nets], chunksize=4)
            nets = [n for n, ok in zip(nets, fast) if ok]
            self.log(f"{len(best)} kinds of networks, {len(nets)} of them hold within {latency_gt} gt")
            ready = [v for vs in pool.imap(_learn_losses, [(task, n, latency_gt, self.runs) for n in nets[:most]])
                     for v in vs]
        return sorted(ready, key=lambda n: (len(n.parts), wiring_effort(n)))

    # -- boxes --------------------------------------------------------------------------------------------
    def places(self, below: int) -> list[tuple[Coord, Tiling]]:
        return [(box, t) for box, t in geometries(self.task) if volume(box, t) < below]

    def run(self, nets: Sequence[Netlist], below: int, minutes: float, archive: ParetoArchive, *,
            seconds: float = 10, block: int = 4) -> Counter[str]:
        """Try the networks in all boxes below that volume, ``block`` networks at a time and each case for at most
        ``seconds``. After a success only smaller boxes remain."""
        rng, end = random.Random(self.seed), time.monotonic() + 60 * minutes
        todo = [(i // block, rng.random(), n, box, t) for i, n in enumerate(nets) for box, t in self.places(below)
                if self.task.link or width_allows(n, t)]
        todo.sort(key=lambda x: x[:2])
        self.log(f"{len(nets)} networks, {len(todo)} cases")
        context, count = multiprocessing.get_context("fork"), Counter[str]()
        limit = context.Value("i", below)
        jobs = ((k, self.task, n, box, t, seconds, end, self.seed + k) for k, (_, _, n, box, t) in enumerate(todo))
        with context.Pool(self.threads, _share, (limit,)) as pool:
            for k, status, f, v in pool.imap_unordered(_fit, jobs):
                count[status] += 1
                if f is None or not v.ok:
                    continue
                d = self.design(f, *todo[k][3:], v, todo[k][2])
                if d.metrics["stack_volume"] < limit.value:
                    limit.value = d.metrics["stack_volume"]
                if archive.add(d):
                    self.log(f"NEW {d.metrics}, box {d.dims}, {stack_text(d.tiling)}")
        return count

    def design(self, f: Found, box: Coord, tiling: Tiling, v: Verdict, net: Netlist) -> Design:
        f, v = self.task.tidy(f, box, tiling, v)
        cost = {"stack_volume": stack_volume(f, box, tiling), "max_latency_gt": v.latency_gt,
                "component_count": part_count(f.circuit)}
        return Design(f, box, dict(tiling), cost, "CP-SAT from an empty box, network from scratch", v.settle_gt,
                      json.dumps(asdict(net)), v.next_slice, {"check": v.reason, "steps": ["sweep"]})


# -- work done in other processes ------------------------------------------------------------------------------
_limit: Any = None


def _share(limit: Any) -> None:
    global _limit
    _limit = limit


def _delay(task: Task, n: Netlist, rounds: int) -> int:
    return task.measure(lambda order, seed: netlist_simulator(n, order, seed), rounds)[0]


def _holds(job: tuple[Task, Netlist, int]) -> bool:
    task, n, latency = job
    return _delay(task, n, 1) <= latency and task.sound(n)[0]


def _learn_losses(job: tuple[Task, Netlist, int, list]) -> list[Netlist]:
    task, n, latency, runs = job
    ok, _, variants = check_net((task, n, False, runs))
    return [v for v in variants or [n] if _delay(task, v, 3) <= latency] if ok else []


def _fit(job: tuple) -> tuple[int, str, Found | None, Verdict | None]:
    k, task, net, box, tiling, seconds, end, seed = job
    if volume(box, tiling) >= _limit.value:
        return k, "no longer of interest", None, None
    if time.monotonic() > end:
        return k, "no time left", None, None
    stacked = tiling["kind"] != "none"
    for again in range(3):                          # another layout may pass where one was refused
        r = embed(net, box, task.in_ports(box, tiling), task.out_ports(box, tiling), dict(tiling),
                  link=task.link if stacked else None, exact=bool(net.slack) or task.analog_out, time_limit=seconds,
                  name=task.spec.name, seed=seed + 7919 * again)
        if r.found is None:
            return k, "does not fit" if r.status == "INFEASIBLE" else "open", None, None
        v = task.verify(r.found, box, tiling)
        if v.ok:
            return k, "found", r.found, v
    return k, f"refused: {v.reason}"[:80], r.found, v


def _numbers(text: str) -> Iterator[int]:
    """``3`` or ``3-5``"""
    lo, _, hi = text.partition("-")
    yield from range(int(lo), int(hi or lo) + 1)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Place all simple networks of a task in all small boxes.")
    ap.add_argument("spec")
    ap.add_argument("--parts", default="2-4", help="timed parts of the networks, such as 3 or 3-5")
    ap.add_argument("--latency", type=int, default=100, help="gt at most")
    ap.add_argument("--below", type=int, required=True, help="only boxes with less volume per slice")
    ap.add_argument("--minutes", type=float, default=10, help="for placing; the networks take --search seconds")
    ap.add_argument("--search", type=float, default=60)
    ap.add_argument("--networks", type=int, default=40, help="use that many of the simplest networks")
    ap.add_argument("--case", type=float, default=10, help="seconds per network and box")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    spec, out = CircuitSpec.from_yaml(a.spec), Path(a.out)
    sweep = Sweep(spec, a.threads, a.seed, lambda s: print(s, flush=True))
    archive = ParetoArchive(path=out / "archive.json")
    nets = sweep.networks(_numbers(a.parts), a.latency, a.search, a.networks)
    print(dict(sweep.run(nets, a.below, a.minutes, archive, seconds=a.case)))
    rows = archive.export(spec, out / "designs")
    print(archive.table())
    return 0 if all(r["z3"] == r["search"] == "proved" for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
