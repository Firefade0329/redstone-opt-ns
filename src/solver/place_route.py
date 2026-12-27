"""Two-step synthesis: find an abstract netlist, then find blocks that realise it.

``search_netlists`` looks for small networks of torches, repeaters and comparators with the wanted
behaviour, without any geometry. ``place`` puts such a netlist into a box: it moves the parts and
the wires around until the compiled netlist of the layout is exactly the wanted one, and then judges
the layout with its real dust losses, update priorities and random update orders.

Both steps start from nothing and run in ``rust/redstone_search``. A result counts only after ``src.verifier``
has checked it.
"""
from __future__ import annotations

import copy
import random
import json
import os
import subprocess
import tempfile
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import combinations, product
from math import prod
from typing import Any

from ..core.types import Coord
from ..lattice.stacking import copies_near, step
from .anneal import Found, InPort, OutPort, Run, _cells, _parse, binary

PALETTE_WIRES: dict[str, float] = {"AIR": 6, "SOLID": 5, "GLASS": 1.5, "DUST": 5, "TARGET": 0.3}
KINDS = ("TORCH", "REPEATER", "COMP_CMP", "COMP_SUB")
#: (part, 2 for its rear or 4 for its side, source)
Pin = tuple[int, int, int]


@dataclass
class Netlist:
    """``parts``: (kind, delay, rear, rear constant, side, side constant); a read is (source, dust loss).

    Sources below ``len(parts)`` are parts, the following ones are the input ports in order.
    """

    parts: list[Any]
    outs: list[list[tuple[int, int]]]
    weight: float = 0.0
    latency_gt: int = 0
    inputs: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()
    #: share of random wire lengths and tick priorities under which it still works
    tolerance: float = 1.0
    #: [part, 2 (rear) or 4 (side), source, lowest, highest]: dust losses that may be mixed freely; the source after
    #: the last port is a redstone block, whose loss makes the constant level
    slack: list[list[int]] = field(default_factory=list)
    #: [pins, other pins, k]: the losses at the pins have to add up to at least those at the other pins plus k,
    #: where a pin is [part, 2 or 4, source]
    orders: list[list[Any]] = field(default_factory=list)
    #: per part: must it point straight at a repeater or comparator (``True``), must it not (``False``) or does it
    #: not matter (``None``)? Its ticks then have a higher priority, which decides races. Empty: nothing matters.
    faces: list[bool | None] = field(default_factory=list)

    def locks_are_direct(self) -> bool:
        """A part that locks a repeater points straight at its side, so nothing else can read that part."""
        reads = Counter(s for k, _, rear, _, side, _ in self.parts for s, _ in (*rear, *side))
        reads.update(s for out in self.outs for s, _ in out)
        return all(reads[s] == 1 for kind, _, _, _, side, _ in self.parts if kind == "REPEATER" for s, _ in side)

    def describe(self) -> str:
        n = len(self.parts)

        def src(e: Sequence[Sequence[int]], const: int = 0) -> str:
            names = [f"{'p%d' % s if s < n else self.inputs[s - n]}{'-%d' % loss if loss else ''}" for s, loss in e]
            return " | ".join(names + ([str(const)] if const else [])) or "0"

        rows = []
        for i, (kind, delay, rear, rc, side, sc) in enumerate(self.parts):
            a, b = src(rear, rc), src(side, sc)
            body = {"TORCH": f"not({a})", "REPEATER": f"repeater{delay}({a})" + (f" locked by {b}" if side else ""),
                    "COMP_CMP": f"({a}) if >= ({b})", "COMP_SUB": f"({a}) - ({b})"}[kind]
            rows.append(f"p{i} = {body}")
        return "\n".join(rows + [f"{q} = {src(e)}" for q, e in zip(self.outputs, self.outs)])


def runs_json(runs: Sequence[Run], ins: Sequence[str], outs: Sequence[str]) -> list[dict[str, Any]]:
    return [{"init": [int(r.init[n]) for n in ins], "settle": r.settle_gt,
             "segs": [{"lv": [int(s.levels[n]) for n in ins], "gt": s.gt, "expect": [s.expect.get(n) for n in outs]}
                      for s in r.segments]} for r in runs]


def _call(command: str, job: Mapping[str, Any], log: list[str] | None = None) -> list[dict[str, Any]]:
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(job, f)
    try:
        res = subprocess.run([str(binary()), command, f.name], capture_output=True, text=True)
        if res.returncode:
            raise RuntimeError(f"{command} failed: {res.stderr[-2000:]}")
        if log is not None:
            log += res.stderr.splitlines()
    finally:
        os.unlink(f.name)
    return [json.loads(line) for line in res.stdout.splitlines()]


def search_netlists(parts: int, inputs: Sequence[str], outputs: Mapping[str, str], runs: Sequence[Run], *,
                    kinds: Mapping[str, float] | None = None, max_delay: int = 2, max_loss: int = 2,
                    consts: bool = False, seconds: float = 20, threads: int = 4, seed: int = 1, want: int = 300,
                    start: Netlist | None = None, **options: Any) -> list[Netlist]:
    """Different netlists of at most ``parts`` timed parts, simplest first.

    ``outputs`` maps names to modes ("toggle", "bool", "level"); ``max_loss`` is the largest dust loss
    tried on a wire (0 is enough where no comparator is used).
    """
    k = {"TORCH": 3.0, "REPEATER": 3.0, "COMP_CMP": 0.7, "COMP_SUB": 2.0} if kinds is None else kinds
    outs = list(outputs)
    job: dict[str, Any] = {
        "parts": parts, "inputs": list(inputs), "outputs": outs, "modes": list(outputs.values()),
        "runs": runs_json(runs, inputs, outs), "kinds": [k.get(x, 0.0) for x in KINDS], "max_delay": max_delay,
        "max_loss": max_loss, "consts": consts, "seconds": seconds, "threads": threads, "seed": seed, "want": want,
        "sweep": 100_000, "t_hi": 8, "t_lo": 1, **options}
    if start is not None:
        job["start"], job["start_out"] = start.parts, start.outs
    found = [Netlist(o["parts"], o["outs"], o["weight"], o["latency_gt"], tuple(inputs), tuple(outs), o["yield"])
             for o in _call("netlist", job)]
    return sorted(found, key=lambda x: x.weight)


def repeater_variants(net: Netlist, limit: int = 60) -> list[Netlist]:
    """The network with a repeater for comparators that only pass a signal on, or in front of an input. Repeaters
    do not care about wire lengths, which makes a layout easier to find. Not every variant still works."""
    n, base = len(net.parts), [copy.deepcopy(net.parts)]
    for i, (kind, _, rear, rc, side, sc) in enumerate(net.parts):
        if kind.startswith("COMP") and not (rc or side or sc):
            base += [[*p[:i], ["REPEATER", 1, [[s, 0] for s, _ in rear], 0, [], 0], *p[i + 1:]] for p in base]
    out = [(p, net.outs) for p in base]
    for parts in base:
        for port in range(len(net.inputs)):
            uses = [(i, f) for i, p in enumerate(parts) for f in (2, 4) if any(s == n + port for s, _ in p[f])]
            for r in range(1, len(uses) + 1):
                for some in combinations(uses, r):
                    # the new part gets number n, which moves the ports up by one
                    def reads(edges: Sequence[Sequence[int]], swap: bool, k: int = n + port) -> list[list[int]]:
                        return [[n, 0] if swap and s == k else [s + (s >= n), loss] for s, loss in edges]

                    new = [[kind, delay, reads(rear, (i, 2) in some), rc, reads(side, (i, 4) in some), sc]
                           for i, (kind, delay, rear, rc, side, sc) in enumerate(parts)]
                    out.append(([*new, ["REPEATER", 1, [[n + port + 1, 0]], 0, [], 0]],
                                [reads(e, False) for e in net.outs]))
    return [replace(net, parts=p, outs=o, weight=net.weight + len(p) - n, slack=[], orders=[], faces=[]) for p, o in out[1:limit + 1]]


def wiring_effort(net: Netlist) -> int:
    """How hard a network is to lay out: its connections, plus a surcharge wherever a signal that is joined with
    others is needed on its own as well. The joint then has to be kept apart from the other readers. At the rear of
    a part a block does that for free, at outputs and sides only dust does the joining."""
    reads = [(0, {s for s, _ in p[2]}) for p in net.parts] + [(2, {s for s, _ in p[4]}) for p in net.parts] + \
        [(4, {s for s, _ in o}) for o in net.outs]
    joined = sum(price for price, a in reads if len(a) > 1 for s in a if any(s in b and a != b for _, b in reads))
    return sum(len(a) for _, a in reads) + joined


def loss_ranges(net: Netlist, works: Callable[[Netlist], bool], top: int = 5, limit: int = 300) -> Netlist:
    """Fill in ``slack``: which dust losses every comparator pin tolerates. Every combination of losses inside the
    ranges has been tried with ``works``, except that at most ``limit`` combinations are tried per new value."""
    pins = [(i, f, k) for i, p in enumerate(net.parts) if p[0].startswith("COMP") for f in (2, 4)
            for k in range(len(p[f]))]
    lo = {q: net.parts[q[0]][q[1]][q[2]][1] for q in pins}
    hi = dict(lo)

    def try_all(pin: tuple[int, int, int], value: int) -> bool:
        others = [q for q in pins if q != pin]
        ranges = [range(lo[q], hi[q] + 1) for q in others]
        if prod(map(len, ranges)) > limit:
            return False
        for values in product(*ranges):
            m = replace(net, parts=copy.deepcopy(net.parts))
            for (i, f, k), v in [(pin, value), *zip(others, values)]:
                m.parts[i][f][k][1] = v
            if not works(m):
                return False
        return True

    growing = {(q, d) for q in pins for d in (-1, 1)}
    while growing:
        for q, d in sorted(growing):
            v = lo[q] - 1 if d < 0 else hi[q] + 1
            if 0 <= v <= top and try_all(q, v):
                (lo if d < 0 else hi)[q] = v
            else:
                growing.discard((q, d))
    return replace(net, slack=[[i, f, net.parts[i][f][k][0], lo[i, f, k], hi[i, f, k]] for i, f, k in pins])


def loss_orders(net: Netlist, works: Callable[[Netlist], bool], top: int = 5, tries: int = 150, seed: int = 0
                ) -> Netlist | None:
    """A looser alternative to ``loss_ranges`` for networks that only switch on and off: any losses up to ``top`` as
    long as no signal is weaker at the side of a comparator than those at its rear. ``None`` when a random choice of
    such losses fails."""
    rng, comps = random.Random(seed), [i for i, p in enumerate(net.parts) if p[0].startswith("COMP")]
    for k in range(tries):
        m = replace(net, parts=copy.deepcopy(net.parts))
        for i in comps:
            _, _, rear, _, side, _ = m.parts[i]
            for e in side:
                e[1] = rng.randint(0, top) if k else 0
            low = max((loss for _, loss in side), default=0)
            for e in rear:
                e[1] = rng.randint(low, top) if k else low
        if not works(m):
            return None
    return replace(net, slack=[[i, f, s, 0, top] for i in comps for f in (2, 4) for s, _ in net.parts[i][f]],
                   orders=[[[[i, 2, r]], [[i, 4, s]], 0] for i in comps for r, _ in net.parts[i][2]
                           for s, _ in net.parts[i][4]])


def loss_rules(net: Netlist, works: Callable[[Netlist], bool], top: int = 5, tries: int = 150, walk: int = 1500,
               seed: int = 0) -> Netlist | None:
    """The loosest alternative: fill in ``slack`` and ``orders`` with what a random walk through working losses has in
    common. Each comparator can tie the losses on any way into its rear to those on any way into its side. Rules
    are added until ``tries`` random choices in a row work, so they are learned, not proven: a layout still needs its
    full check. ``None`` when the losses of ``net`` itself do not work or no set of rules is good enough."""
    rng, comp = random.Random(seed), [p[0].startswith("COMP") for p in net.parts]
    const = len(net.parts) + len(net.inputs)
    base = {(i, f, s): loss for i, p in enumerate(net.parts) if comp[i] for f in (2, 4)
            for s, loss in [*p[f], *([(const, 15 - p[f + 1])] if p[f + 1] else [])]}
    pins, memo = list(base), {}
    most = {q: 14 if q[2] == const else max(top, base[q]) for q in pins}

    def ok(losses: Mapping[Pin, int]) -> bool:
        key = tuple(losses[q] for q in pins)
        if key not in memo:
            m = replace(net, parts=copy.deepcopy(net.parts), slack=[], orders=[])
            for i, f, s in pins:
                if s == const:
                    m.parts[i][f + 1] = 15 - losses[i, f, s]
                else:
                    next(e for e in m.parts[i][f] if e[0] == s)[1] = losses[i, f, s]
            memo[key] = bool(works(m))
        return memo[key]

    if not pins or not ok(base):
        return None
    few = lambda: rng.sample(pins, min(len(pins), rng.choice((1, 1, 2, 3))))  # noqa: E731
    good, cur = [base], base
    for _ in range(walk):
        new = dict(cur)
        if rng.random() < .5:
            d = rng.choice((1, 1, 1, -1, 2))
            new.update({q: min(most[q], max(0, cur[q] + d)) for q in pins if rng.random() < .5})
        else:
            new.update({q: rng.randint(0, most[q]) for q in few()})
        if ok(new):
            good.append(cur := new)
        elif rng.random() < .02:
            cur = rng.choice(good)

    holds = lambda x, r: sum(x[q] for q in r[0]) >= sum(x[q] for q in r[1]) + r[2]  # noqa: E731
    known = _possible_rules(net, comp)
    need = [r for r in known if all(holds(x, r) for x in good)]
    more = [r for r in known if holds(base, r) and r not in need]
    span = {q: (min(x[q] for x in good), max(x[q] for x in good)) for q in pins}
    inside = lambda x: (all(span[q][0] <= x[q] <= span[q][1] for q in pins)  # noqa: E731
                        and all(holds(x, r) for r in need))
    passed = 0
    while passed < tries:
        # a random point of what the rules allow: walk there from a point that works
        x = rng.choice([base, *filter(inside, rng.sample(good, min(8, len(good))))])
        for _ in range(30):
            y = {**x, **{q: rng.randint(*span[q]) for q in few()}}
            x = y if inside(y) else x
        if ok(x):
            passed += 1
            continue
        # it fails: rule it out in the way that costs the fewest points that work
        cuts = [(q, lo, hi) for q in pins for lo, hi in ((span[q][0], x[q] - 1), (x[q] + 1, span[q][1]))
                if lo <= base[q] <= hi]
        fixes = [(sum(not holds(g, r) for g in good), 0, r) for r in more if not holds(x, r)] + \
                [(sum(not lo <= g[q] <= hi for g in good) + .5, 1, (q, lo, hi)) for q, lo, hi in cuts]
        if not fixes:
            return None
        _, kind, fix = min(fixes, key=lambda c: c[:2])
        if kind:
            span[fix[0]] = fix[1:]
        else:
            need.append(fix)
            more.remove(fix)
        passed = 0
    # without the rules that follow from the ranges alone
    need = [r for r in need if sum(span[q][0] for q in r[0]) < sum(span[q][1] for q in r[1]) + r[2]]
    return replace(net, slack=[[*q, *span[q]] for q in pins],
                   orders=[[[list(q) for q in a], [list(q) for q in b], k] for a, b, k in need])


def tick_variants(net: Netlist, works: Callable[[Netlist], bool]) -> list[Netlist]:
    """The ways to fill in ``faces`` so that the network works, those that leave most open first. A part gets a higher
    tick priority by pointing straight at a repeater or comparator that it feeds. Locks always do that."""
    diode = [p[0] != "TORCH" for p in net.parts]
    fed = {s for p, d in zip(net.parts, diode) if d for f in (2, 4) for s, _ in p[f]}
    locks = {s for p in net.parts if p[0] == "REPEATER" for s, _ in p[4]}
    free = [i for i, d in enumerate(diode) if d and i in fed and i not in locks]
    fill = lambda some: replace(net, faces=[dict(zip(free, some)).get(i, i in locks if d else None)  # noqa: E731
                                            for i, d in enumerate(diode)])
    good = {some for some in product((False, True), repeat=len(free)) if works(fill(some))}
    if len(good) == 2 ** len(free):
        return [replace(net, faces=[])]
    picked: list[tuple[bool | None, ...]] = []
    for some in sorted(product((None, False, True), repeat=len(free)), key=lambda x: -x.count(None)):
        every = product(*((False, True) if x is None else (x,) for x in some))
        inside = any(all(a is None or a == x for a, x in zip(old, some)) for old in picked)
        if not inside and all(x in good for x in every):
            picked.append(some)
    return [fill(some) for some in picked]


def _possible_rules(net: Netlist, comp: Sequence[bool], depth: int = 2) -> list[tuple[Any, Any, int]]:
    """At every comparator, any way that a signal comes in at the rear against any at the side, through at most
    ``depth`` more comparators: does the signal at the rear get through, or does the one at the side stop it?"""
    def ways(i: int, f: int, d: int) -> Iterator[tuple[Pin, ...]]:
        if net.parts[i][f + 1]:
            yield ((i, f, len(net.parts) + len(net.inputs)),)
        for s, _ in net.parts[i][f]:
            yield ((i, f, s),)
            if d and s < len(comp) and comp[s]:
                yield from (((i, f, s), *w) for w in ways(s, 2, d - 1))

    found: dict[tuple[Any, Any, int], None] = {}
    for i in filter(comp.__getitem__, range(len(comp))):
        for a, b in product(ways(i, 2, depth), ways(i, 4, depth)):
            if len(set(a)) == len(a) and len(set(b)) == len(b):
                x, y = (tuple(sorted(set(p) - set(q))) for p, q in ((a, b), (b, a)))
                # equal levels stop a subtraction, but they let a comparison pass
                same = net.parts[i][0] == "COMP_CMP"
                found |= {(x, y, int(same)): None, (y, x, int(not same)): None}
    return list(found)


@dataclass
class PlaceJob:
    dims: Coord
    netlists: Sequence[Netlist]
    inputs: Sequence[InPort]
    outputs: Sequence[OutPort]
    runs: Sequence[Run]
    tiling: Mapping[str, Any] = field(default_factory=lambda: {"kind": "none"})
    palette: Mapping[str, float] = field(default_factory=lambda: dict(PALETTE_WIRES))
    #: (output, input): the output has to drive that input of the next copy in the tiling
    link: tuple[str, str] | None = None
    seconds: float = 60
    threads: int = 4
    seed: int = 0
    options: Mapping[str, Any] = field(default_factory=dict)


def _stack(dims: Coord, t: Mapping[str, Any]) -> dict[str, Any]:
    if t["kind"] == "none":
        return {}
    return {"step": step(t), "copies": [(k, g.mirror_x, g.mirror_z, g.shift) for k, g in copies_near(dims, t)]}


def place(job: PlaceJob, name: str = "placed", log: list[str] | None = None,
          near: list[dict[str, Any]] | None = None) -> list[Found]:
    """Layouts with the behaviour of one of the netlists, cheapest last. With the option ``verbose`` the lowest
    cost of every round goes to ``log``; a missing connection costs 5. ``near`` receives the cheapest incomplete
    layout of every round: ``near`` (cost), ``netlist``, cells of the ``parts`` and ``ports``, ``blocks``."""
    ins, outs = [p.name for p in job.inputs], [p.name for p in job.outputs]
    data: dict[str, Any] = {
        "dims": list(job.dims), "tiling": _stack(job.dims, job.tiling), "palette": dict(job.palette),
        "netlists": [{"parts": n.parts, "outs": n.outs} for n in job.netlists],
        "inputs": [{"name": p.name, "cells": _cells(p.cells)} for p in job.inputs],
        "outputs": [{"name": p.name, "cells": _cells(p.cells), "mode": p.mode, "dust_only": p.dust_only}
                    for p in job.outputs],
        "runs": runs_json(job.runs, ins, outs), "seconds": job.seconds, "threads": job.threads, "seed": job.seed,
        "sweep": 200_000, "t_hi": 8, "t_lo": 0.5, "near": near is not None, **job.options}
    if job.link:
        data["link"] = [[outs.index(job.link[0]), ins.index(job.link[1])]]
    res = []
    for o in _call("layout", data, log):
        if "near" in o:
            near.append(o)  # type: ignore[union-attr]
            continue
        f = _parse(o, (*job.inputs, *job.outputs), name)
        f.stats["netlist"] = o["netlist"]
        res.append(f)
    return res
