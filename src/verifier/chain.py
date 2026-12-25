"""How many slices of a ripple chain can be linked before one of their torches may burn out.

When all inputs of a long adder change at once, the carry can flip many times in the far slices. This module
computes, slice by slice, every carry signal that can arrive there: for every old and new input of every slice and
every order of events within a gt, also those in which the carry blinks inside a single gt. The set of these signals
is kept as a small deterministic automaton, so nothing is sampled. What comes out is an upper bound on how often a
torch switches off, and on the time until everything is at rest.

The orders are chosen freely for every slice, which is more than the game can do. A chain within the limit is
therefore safe for certain; one beyond it burns out in some cases at best.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import product

import numpy as np

from ..core.circuit import Circuit
from ..core.spec import PortSpec
from ..core.types import Coord
from ..physics.simulator import StaticRedstoneSimulator, tile
from .explicit import TORCH, CState, FlatNet, FlatReads, Stepper, flatten, state_of

Levels = tuple[int, ...]


@dataclass(frozen=True)
class Wear:
    """The worst that can happen in one slice after all inputs of the chain changed in the same gt."""

    slices: int
    #: switch-offs of one torch within the burn-out window, including those left from the changes before
    switch_offs: int
    #: gt after which nothing happens any more
    quiet_gt: int


@dataclass
class ChainLimit:
    #: chains up to this length cannot burn out a torch
    safe: int
    wear: list[Wear]
    #: why the count ended there
    reason: str


class _Signals:
    """Sets of level sequences as an acyclic automaton. Every edge is one gt, labelled with the levels that the
    signal takes during it one after the other; from node 0 on nothing changes any more. Equal nodes are shared."""

    def __init__(self) -> None:
        self.edges: list[tuple[tuple[Levels, int], ...]] = [(((), 0),)]
        self._ids = {frozenset(self.edges[0]): 0}
        self._joined: dict[frozenset[int], int] = {}

    def node(self, edges: frozenset[tuple[Levels, int]]) -> int:
        if edges not in self._ids:
            self._ids[edges] = len(self.edges)
            self.edges.append(tuple(edges))
        return self._ids[edges]

    def union(self, nodes: frozenset[int]) -> int:
        """One node with the signals of all of them, at most one edge per label."""
        if len(nodes) == 1 and 0 in nodes:
            return 0
        if nodes not in self._joined:
            by: dict[Levels, set[int]] = {}
            for n in nodes:
                for levels, m in self.edges[n]:
                    by.setdefault(levels, set()).add(m)
            self._joined[nodes] = self.node(frozenset((x, self.union(frozenset(ms))) for x, ms in by.items()))
        return self._joined[nodes]


@dataclass
class RippleChain:
    """``link`` names the output and the input that meet when the next slice is put down ``step`` further. All other
    inputs of all slices may change to anything at gt 0, then nothing changes for ``hold`` gt per slice."""

    circuit: Circuit
    inputs: Sequence[PortSpec]
    outputs: Sequence[PortSpec]
    link: tuple[str, str]
    step: Coord
    hold: int
    levels: tuple[int, int] = (0, 15)
    _net: FlatNet = field(init=False)
    _inlet: FlatReads = field(init=False)

    def __post_init__(self) -> None:
        self._net = flatten(StaticRedstoneSimulator(self.circuit, self.inputs, self.outputs).net)
        self._carry = self._net.ports.index(self.link[1])
        self._others = [i for i in range(len(self._net.ports)) if i != self._carry]
        self._inlet = self._join()
        self._stepper = Stepper(self._net)
        self._torches = [i for i, k in enumerate(self._net.kind) if k == TORCH]
        self._memo: dict[tuple, tuple] = {}
        self._rest: dict[Levels, CState] = {}
        self._signals = _Signals()

    def _join(self) -> FlatReads:
        """What the next slice gets, as a function of the parts of this one. Raises unless that is all that the two
        have to do with each other."""
        net, n, far = self._net, len(self._net), lambda c: tuple(a + b for a, b in zip(c, self.step))
        cin = next(p for p in self.inputs if p.name == self.link[1])
        name = lambda p, k: p.model_copy(update={"name": f"{p.name}{k}",  # noqa: E731
                                                 "coord": far(p.coord) if k else p.coord})
        two = tile(self.circuit, {"0": (0, 0, 0), "1": self.step})
        ports = [name(p, 0) for p in self.inputs] + [name(p, 1) for p in self.inputs if p is not cin]
        pair = flatten(StaticRedstoneSimulator(two, ports, [name(cin, 1)]).net)
        if len(pair) != 2 * n:
            raise ValueError("two linked slices have other parts than two single ones")
        own, nxt = [pair.coords.index(c) for c in net.coords], [pair.coords.index(far(c)) for c in net.coords]
        inlet = pair.outputs[f"{cin.name}1"]
        back = {i: k for k, i in enumerate(own)}
        if inlet.const or inlet.ports or any(i not in back for i, _ in inlet.comps):
            raise ValueError("the linked input does not only depend on the parts of the slice before")
        for i, f in product(range(n), ("rear", "side")):
            alone: FlatReads = getattr(net, f)[i]
            for k, at in enumerate((own, nxt)):
                got: FlatReads = getattr(pair, f)[at[i]]
                comps = {at[j]: loss for j, loss in alone.comps}
                wires = {f"{net.ports[p]}{k}": loss for p, loss in alone.ports}
                if k and cin.name + "1" in wires:
                    more = wires.pop(cin.name + "1")
                    comps |= {j: loss + more for j, loss in inlet.comps if loss + more < 15}
                if (got.const, dict(got.comps), {pair.ports[p]: loss for p, loss in got.ports}) != \
                        (alone.const, comps, wires):
                    raise ValueError("the slices touch each other outside the link")
        return FlatReads(0, tuple((back[i], loss) for i, loss in inlet.comps))

    # -- one gt ------------------------------------------------------------------------------------
    def _gt(self, state: CState, ports: Levels, new: Levels, carry: Levels) -> tuple:
        """Every way through one gt: ``(state, ports, levels the next slice sees, torches that went out)``. The other
        inputs change to ``new`` and the carry goes through the given levels at any moments between the ticks."""
        key = (state, ports, new, carry)
        if key in self._memo:
            return self._memo[key]
        sp, (out, cds) = self._stepper, state
        due = frozenset(i for i, c in enumerate(cds) if c & 31 == 1)
        prio = {i: sp.prio(i, out[i], cds[i]) for i in due}
        rest = tuple(0 if c & 31 <= 1 else c - 1 for c in cds)
        change = frozenset(p for p in self._others if ports[p] != new[p])
        todo = [(out, rest, ports, due, change, 0, (), frozenset())]
        seen, ends = set(todo), set()
        while todo:
            o, c, q, due, change, k, seen_next, dark = todo.pop()
            if not due and not change and k == len(carry):
                ends.add(((o, c), q, seen_next, dark))
                continue
            then = []
            for i in due:
                if prio[i] == min(prio[j] for j in due):
                    for o2, c2 in sp.fire(i, o, c, q, due - {i}):
                        level = self._inlet.value(o2, ())
                        then.append((o2, c2, q, due - {i}, change, k,
                                     seen_next if level == self._inlet.value(o, ()) else (*seen_next, level),
                                     dark | {i} if i in self._torches and o[i] and not o2[i] else dark))
            for p in change:
                then += [(*x, due, change - {p}, k, seen_next, dark) for x in sp.set_port(p, new[p], o, c, q, due)]
            if k < len(carry):
                then += [(*x, due, change, k + 1, seen_next, dark)
                         for x in sp.set_port(self._carry, carry[k], o, c, q, due)]
            for m in then:
                if m not in seen:
                    seen.add(m)
                    todo.append(m)
        self._memo[key] = tuple(ends)
        return self._memo[key]

    def _resting(self, ports: Levels) -> CState:
        if ports not in self._rest:
            free = [p.model_copy(update={"domain": "analog_15"}) for p in self.inputs]
            sim, x = StaticRedstoneSimulator(self.circuit, free, self.outputs), dict(zip(self._net.ports, ports))
            sim.reset(x)
            if sim.settle(x) is None:
                raise ValueError(f"a slice never comes to rest with {x}")
            self._rest[ports] = state_of(sim)
        return self._rest[ports]

    # -- one slice ---------------------------------------------------------------------------------
    def _slice(self, carries: dict[int, int], window: int, budget: int
               ) -> tuple[dict[int, int], np.ndarray, int, int] | None:
        """The carries that this slice sends on, given those it gets (level before the change -> node). Also: entry
        ``[t, k]`` is the most switch-offs of one torch in the ``k + 1`` gt up to gt ``t``, for every torch; the
        last gt in which something happens; and the number of states."""
        sent: dict[int, set[int]] = {}
        most = np.zeros((0, len(self._torches), window + 1), np.int16)
        quiet = size = 0
        for before, node in carries.items():
            for old, new in product(product(self.levels, repeat=len(self._others)), repeat=2):
                vec = lambda x: tuple(before if p == self._carry else x[self._others.index(p)]  # noqa: E731
                                      for p in range(len(self._net.ports)))
                rest, target = self._resting(vec(old)), vec(new)
                first, layers = (node, rest, vec(old)), []
                now = {first: np.zeros(most.shape[1:], np.int16)}
                while now:
                    then: dict[tuple, np.ndarray] = {}
                    edges: dict[tuple, set | None] = {}
                    t = len(layers)
                    if t == len(most):
                        most = np.concatenate([most, np.zeros((1, *most.shape[1:]), np.int16)])
                    for key, count in now.items():
                        n, state, ports = key
                        if t and not n and not any(state[1]):
                            if state != self._resting(ports):
                                raise ValueError("a slice can come to rest in different states")
                            edges[key] = None
                            continue
                        shifted, out = np.zeros_like(count), set()
                        shifted[:, 1:] = count[:, :-1]
                        for carry, m in self._signals.edges[n]:
                            for state2, ports2, levels, dark in self._gt(state, ports, target, carry):
                                c = shifted + np.array([[i in dark] for i in self._torches], np.int16).reshape(-1, 1)
                                most[t] = np.maximum(most[t], c)
                                if dark or levels or carry:
                                    quiet = max(quiet, t)
                                key2 = (m, state2, ports2)
                                out.add((levels, key2))
                                then[key2] = np.maximum(then[key2], c) if key2 in then else c
                        edges[key] = out
                    layers.append(edges)
                    size += len(edges)
                    if size > budget:
                        return None
                    now = then
                ids: dict[tuple, int] = {}
                for edges in reversed(layers):
                    ids = {key: 0 if out is None else self._signals.node(frozenset((x, ids[k]) for x, k in out))
                           for key, out in edges.items()}
                sent.setdefault(self._inlet.value(rest[0], ()), set()).add(ids[first])
        return {x: self._signals.union(frozenset(ns)) for x, ns in sent.items()}, most, quiet, size

    def limit(self, longest: int = 64, burns_at: int = 8, window: int = 60, budget: int = 600_000) -> ChainLimit:
        """Walk along the chain until a torch may switch off ``burns_at`` times within ``window`` gt, or until a slice
        needs more than ``budget`` states."""
        low, high = self.levels
        flip = {x: self._signals.node(frozenset({((y,), 0)})) for x, y in ((low, high), (high, low))}
        carries = {x: self._signals.union(frozenset({0, n})) for x, n in flip.items()}
        wear: list[Wear] = []
        most: list[np.ndarray] = []
        for n in range(1, longest + 1):
            if (r := self._slice(carries, window, budget)) is None:
                return ChainLimit(n - 1, wear, f"slice {n} has more than {budget} states")
            carries, counts, quiet, _ = r
            most.append(counts)
            if quiet >= self.hold * n:
                return ChainLimit(n - 1, wear, f"slice {n} can still be busy after {quiet} gt")
            # a chain of n slices gets new inputs every hold * n gt; its first slices see that as well
            worst = max(_repeated(c, self.hold * n, window) for c in most)
            wear.append(Wear(n, worst, quiet))
            if worst >= burns_at:
                return ChainLimit(n - 1, wear, f"in {n} slices a torch may switch off {worst} times within {window} gt")
        return ChainLimit(longest, wear, "no longer chains were looked at")


def _repeated(most: np.ndarray, period: int, window: int) -> int:
    """Most switch-offs of one torch in any window if the inputs change every ``period`` gt or later."""
    last, torches = len(most) - 1, most.shape[1]
    if not torches:
        return 0
    # up to gt t (for t <= window), and from gt t on
    until = [most[t, :, t] for t in range(min(last, window) + 1)]
    since = [np.max([most[u, :, min(u - t, window)] for u in range(t, last + 1)], axis=0) for t in range(last + 1)]
    worst = most.max(axis=(0, 2))
    for t, head in enumerate(until):
        total, start = head.copy(), t - window + period
        while start <= last:
            total = total + since[max(start, 0)]
            start += period
        worst = np.maximum(worst, total)
    return int(worst.max())
