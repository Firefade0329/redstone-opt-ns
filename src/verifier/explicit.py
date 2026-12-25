"""Explicit-state model checking: visit every state a circuit can reach.

``flatten`` removes dust from the netlist (the level of a dust is ``max(source - distance)``), so a
state is just the outputs and countdowns of the timed parts. ``check`` explores all of them against
an input environment given as a small automaton, trying every order of same-priority ticks, every
moment inside the gt at which an input may arrive, and both outcomes of a possible glitch (see
``StaticRedstoneSimulator._glitch``). If the search closes, the property holds for input sequences
of any length. Torch burn-out history is not part of the state; ``burnout_bound`` covers it.

This file shares no code with the Z3 proofs except ``flatten``.
"""
from __future__ import annotations

import time
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from ..core.circuit import Circuit
from ..core.spec import PhysicsConfig, PortSpec
from ..core.types import BlockType
from ..physics.rules import Netlist, Reads
from ..physics.simulator import SimState, StaticRedstoneSimulator

TORCH, REPEATER, CMP, SUB = range(4)
_KIND = {BlockType.TORCH: TORCH, BlockType.REPEATER: REPEATER, BlockType.COMP_CMP: CMP, BlockType.COMP_SUB: SUB}


# ------------------------------------------------------------------------------------------------
# dust-free netlist
# ------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class FlatReads:
    """Value = max(const, comp - loss, port - loss), never below 0."""

    const: int = 0
    comps: tuple[tuple[int, int], ...] = ()
    ports: tuple[tuple[int, int], ...] = ()

    def value(self, out: Sequence[int], ports: Sequence[int]) -> int:
        m = self.const
        for i, loss in self.comps:
            if out[i] - loss > m:
                m = out[i] - loss
        for i, loss in self.ports:
            if ports[i] - loss > m:
                m = ports[i] - loss
        return m


@dataclass(frozen=True)
class FlatNet:
    kind: tuple[int, ...]
    delay: tuple[int, ...]
    faces_diode: tuple[bool, ...]
    rear: tuple[FlatReads, ...]
    side: tuple[FlatReads, ...]
    ports: tuple[str, ...]
    outputs: dict[str, FlatReads]
    coords: tuple = ()

    def __len__(self) -> int:
        return len(self.kind)


def flatten(net: Netlist) -> FlatNet:
    # distance of every dust feeding dust v, found by walking the feed edges backwards
    reach: list[dict[int, int]] = []
    for d in net.dusts:
        dist = {d.index: 0}
        frontier = [d.index]
        for k in range(1, 15):
            nxt = []
            for v in frontier:
                for u in net.dusts[v].feeds:
                    if u not in dist:
                        dist[u] = k
                        nxt.append(u)
            frontier = nxt
        reach.append(dist)

    def flat(r: Reads) -> FlatReads:
        const = r.const
        comps = {i: 0 for i in r.comps}
        ports = {i: 0 for i in r.ports}
        for v in r.dusts:
            for u, k in reach[v].items():
                src = net.dusts[u].direct
                const = max(const, src.const - k)
                for i in src.comps:
                    comps[i] = min(comps.get(i, 99), k)
                for i in src.ports:
                    ports[i] = min(ports.get(i, 99), k)
        return FlatReads(const, tuple(sorted(comps.items())), tuple(sorted(ports.items())))

    return FlatNet(tuple(_KIND[c.kind] for c in net.comps), tuple(c.delay_gt for c in net.comps),
                   tuple(c.faces_diode for c in net.comps), tuple(flat(c.rear) for c in net.comps),
                   tuple(flat(c.side) for c in net.comps), net.ports,
                   {k: flat(r) for k, r in net.outputs.items()}, tuple(c.coord for c in net.comps))


def locked(net: FlatNet, i: int, side: int) -> bool:
    return net.kind[i] == REPEATER and side > 0


def target(kind: int, rear: int, side: int) -> int:
    if kind == TORCH:
        return 0 if rear > 0 else 15
    if kind == REPEATER:
        return 15 if rear > 0 else 0
    if kind == SUB:
        return rear - side if rear > side else 0
    return rear if rear >= side else 0


# ------------------------------------------------------------------------------------------------
# circuit states: (outputs, countdowns); countdown 0 = nothing scheduled
# ------------------------------------------------------------------------------------------------
#: marks the switch-off tick a repeater books for itself after a too short pulse; the game gives it
#: priority -2 even when the repeater faces another diode
PULSE = 32
CState = tuple[tuple[int, ...], tuple[int, ...]]


def state_of(sim: StaticRedstoneSimulator, st: SimState | None = None) -> CState:
    st = st or sim.state
    cds = []
    for i, d in enumerate(st.due):
        c = 0 if d is None else d - st.t
        if c and sim.net.comps[i].kind is BlockType.REPEATER and sim.net.comps[i].faces_diode and st.prio[i] == -2:
            c |= PULSE
        cds.append(c)
    return tuple(st.out), tuple(cds)


def load_state(sim: StaticRedstoneSimulator, state: CState, ports: Sequence[int]) -> None:
    """Put the simulator into an explicit state (time restarts at 0)."""
    out, cds = state
    st = sim.initial_state(dict(zip(sim.net.ports, ports)))
    st.out, st.ports = list(out), list(ports)
    st.dust = sim.solve_dust(st.out, st.ports)
    st.next_seq = len(out)
    for i, cd in enumerate(cds):
        st.due[i] = (cd & 31) or None
        st.seq[i] = i
        st.prio[i] = -2 if cd & PULSE else sim._priority(st, sim.net.comps[i])
    sim.state = st


class Stepper:
    """All possible outcomes of one game tick, memoised.

    ``arrival``: ``"any"`` lets an input change between any two scheduled ticks (it may itself come
    from another redstone part), ``"edges"`` only before or after all of them.
    """

    def __init__(self, net: FlatNet, arrival: str = "any", glitches: bool = True) -> None:
        if arrival not in ("any", "edges"):
            raise ValueError(f"unknown arrival mode {arrival!r}")
        self.net, self.arrival, self.glitches = net, arrival, glitches
        n = len(net)
        self.comp_readers: list[tuple[int, ...]] = [
            tuple(i for i in range(n) if any(j == s for r in (net.rear[i], net.side[i]) for s, _ in r.comps))
            for j in range(n)]
        self.port_readers: list[tuple[int, ...]] = [
            tuple(i for i in range(n) if any(j == s for r in (net.rear[i], net.side[i]) for s, _ in r.ports))
            for j in range(len(net.ports))]
        self._memo: dict[tuple, tuple[CState, ...]] = {}

    def prio(self, i: int, on: int, cd: int) -> int:
        net = self.net
        if net.kind[i] == REPEATER:
            return -2 if cd & PULSE else -3 if net.faces_diode[i] else -2 if on else -1
        return -1 if net.faces_diode[i] else 0

    # a micro state is (out, cd, ports, waiting, pending_inputs)
    def _notify(self, out: tuple, cd: tuple, ports: tuple, waiting: frozenset, who: Iterable[int],
                old_out: tuple, old_ports: tuple) -> list[tuple]:
        """Countdown vectors possible after the listed parts were told about one change."""
        net = self.net
        base = list(cd)
        optional = []
        for i in who:
            if base[i] or i in waiting:
                continue
            k = net.kind[i]
            rear, side = net.rear[i].value(out, ports), net.side[i].value(out, ports)
            if not (k == REPEATER and side > 0) and target(k, rear, side) != out[i]:
                base[i] = net.delay[i]
            elif self.glitches and k != TORCH:
                rear0, side0 = net.rear[i].value(old_out, old_ports), net.side[i].value(old_out, old_ports)
                if rear0 != rear and side0 != side:
                    for r, s in ((rear, side0), (rear0, side)):
                        if not (k == REPEATER and s > 0) and target(k, r, s) != out[i]:
                            optional.append(i)
                            break
        res = [tuple(base)]
        for i in optional:
            for c in list(res):
                g = list(c)
                g[i] = net.delay[i]
                res.append(tuple(g))
        return res

    def fire(self, i: int, out: tuple, cd: tuple, ports: tuple, waiting: frozenset) -> list[tuple[tuple, tuple]]:
        net = self.net
        k = net.kind[i]
        rear, side = net.rear[i].value(out, ports), net.side[i].value(out, ports)
        if k == REPEATER and side > 0:
            return [(out, cd)]
        want = target(k, rear, side)
        new = 15 if k == REPEATER and not out[i] else want
        if new == out[i]:
            return [(out, cd)]
        out2 = out[:i] + (new,) + out[i + 1:]
        res = self._notify(out2, cd, ports, waiting, self.comp_readers[i], out, ports)
        if k == REPEATER and new and not want:
            res = [c if c[i] else c[:i] + (net.delay[i] | (PULSE if net.faces_diode[i] else 0),) + c[i + 1:]
                   for c in res]
        return [(out2, c) for c in res]

    def set_port(self, p: int, level: int, out: tuple, cd: tuple, ports: tuple,
                 waiting: frozenset) -> list[tuple[tuple, tuple, tuple]]:
        ports2 = ports[:p] + (level,) + ports[p + 1:]
        return [(out, c, ports2) for c in
                self._notify(out, cd, ports2, waiting, self.port_readers[p], out, ports)]

    def _start(self, state: CState, old: tuple, new: tuple) -> tuple:
        out, cd = state
        due = frozenset(i for i, c in enumerate(cd) if c & 31 == 1)
        left = tuple(0 if c & 31 <= 1 else c - 1 for c in cd)
        prios = {i: self.prio(i, out[i], cd[i]) for i in due}
        changes = frozenset(p for p, (a, b) in enumerate(zip(old, new)) if a != b)
        return (out, left, old, due, changes), prios

    def _micro(self, m: tuple, prios: Mapping[int, int], new: tuple, total: int):
        """Yield ``(action, next micro state)``."""
        out, cd, ports, due, changes = m
        if due:
            best = min(prios[i] for i in due)
            for i in due:
                if prios[i] == best:
                    rest = due - {i}
                    for o, c in self.fire(i, out, cd, ports, rest):
                        yield ("fire", i, o, c), (o, c, ports, rest, changes)
        if changes and (self.arrival == "any" or not due or len(due) == total):
            for p in changes:
                for o, c, q in self.set_port(p, new[p], out, cd, ports, due):
                    yield ("port", p, o, c), (o, c, q, due, changes - {p})

    def successors(self, state: CState, old: tuple, new: tuple) -> tuple[CState, ...]:
        key = (state, old, new)
        hit = self._memo.get(key)
        if hit is not None:
            return hit
        first, prios = self._start(state, old, new)
        seen, stack, ends = {first}, [first], []
        total = len(first[3])
        while stack:
            m = stack.pop()
            if not m[3] and not m[4]:
                ends.append((m[0], m[1]))
                continue
            for _, n in self._micro(m, prios, new, total):
                if n not in seen:
                    seen.add(n)
                    stack.append(n)
        res = tuple(dict.fromkeys(ends))
        self._memo[key] = res
        return res

    def explain(self, state: CState, old: tuple, new: tuple, goal: CState) -> list[tuple]:
        """One order of events inside the gt that leads from ``state`` to ``goal``."""
        first, prios = self._start(state, old, new)
        parent: dict[tuple, tuple | None] = {first: None}
        queue = [first]
        for m in queue:
            if not m[3] and not m[4]:
                if (m[0], m[1]) == goal:
                    path = []
                    while parent[m] is not None:
                        m, act = parent[m]
                        path.append(act)
                    return path[::-1]
                continue
            for act, n in self._micro(m, prios, new, len(first[3])):
                if n not in parent:
                    parent[n] = (m, act)
                    queue.append(n)
        raise ValueError("goal is not a successor")


# ------------------------------------------------------------------------------------------------
# environments
# ------------------------------------------------------------------------------------------------
Requirement = Mapping[str, object]         # output name -> level, or predicate on the level


@dataclass(frozen=True)
class Move:
    env: Hashable
    inputs: tuple[int, ...]
    require: tuple[tuple[str, object], ...] = ()


@dataclass
class Environment:
    """Automaton that produces the inputs and says what the outputs must be.

    ``start(outputs)`` maps the settled outputs to the first environment state; ``moves(e)`` lists
    what may happen in the next gt. Timers must be capped so that the automaton stays finite.
    """

    ports: tuple[str, ...]
    idle: tuple[int, ...]
    start: Callable[[Mapping[str, int]], Hashable]
    moves: Callable[[Hashable], Iterable[Move]]
    description: str = ""


def _req(d: Mapping[str, object] | None) -> tuple:
    return tuple(sorted((d or {}).items(), key=lambda kv: kv[0]))


def is_on(level: int) -> bool:
    return level > 0


def is_off(level: int) -> bool:
    return level == 0


def toggle_env(clk: str, outputs: Mapping[int, Requirement], widths: tuple[int, int], gap: int, settle: int,
               high: int = 15) -> Environment:
    """Every pulse of any width in ``widths`` flips the state; low time between pulses >= ``gap``.
    The outputs must be right (and stay right) from ``settle`` gt after the falling edge."""
    lo, hi = widths
    cap = max(gap, settle)

    def start(out: Mapping[str, int]) -> Hashable:
        for q, r in outputs.items():
            if _holds(_req(r), out):
                return ("low", cap, q)
        raise ValueError(f"power-up output {dict(out)} matches no state")

    def moves(e):
        phase, t, q = e
        if phase == "low":
            n = min(t + 1, cap)
            yield Move(("low", n, q), (0,), _req(outputs[q]) if t >= settle else ())
            if t >= gap:
                yield Move(("high", 1, 1 - q), (high,), ())
        else:
            if t < hi:
                yield Move(("high", t + 1, q), (high,), ())
            if t >= lo:
                yield Move(("low", 1, q), (0,), ())

    return Environment((clk,), (0,), start, moves, f"pulses on {clk}, width {lo}..{hi} gt, gap >= {gap} gt")


def latch_env(data: str, enable: str, out: str, levels: Sequence[int], widths: tuple[int, int], gap: int,
              setup: int, settle: int, write_level: int = 15, idle_level: int = 0,
              q0: int | None = None) -> Environment:
    """``enable`` pulses store ``data``. Data may change at any time that is at least ``gap`` after
    the falling edge and ``setup`` before the next rising edge; it is stable during the pulse."""
    lo, hi = widths
    cap = max(gap, setup, settle)

    def start(o: Mapping[str, int]) -> Hashable:
        return ("low", cap, cap, levels[0], o[out] if q0 is None else q0)

    def moves(e):
        phase, t, ds, d, q = e
        if phase == "low":
            yield Move(("low", min(t + 1, cap), min(ds + 1, cap), d, q), (d, idle_level),
                       ((out, q),) if t >= settle and ds >= settle else ())
            if t >= gap:
                for d2 in levels:
                    if d2 != d:
                        yield Move(("low", min(t + 1, cap), 1, d2, q), (d2, idle_level), ())
                if ds >= setup:
                    yield Move(("high", 1, cap, d, d), (d, write_level), ())
        else:
            if t < hi:
                yield Move(("high", t + 1, cap, d, q), (d, write_level), ())
            if t >= lo:
                yield Move(("low", 1, cap, d, q), (d, idle_level), ())

    return Environment((data, enable), (levels[0], idle_level), start, moves,
                       f"{enable} pulses {lo}..{hi} gt, {data} in {list(levels)}, setup {setup}, gap {gap}")


def function_env(ports: Sequence[str], values: Sequence[Sequence[int]], fn: Callable[..., Requirement],
                 settle: int, hold: int | None = None, only: Sequence[tuple[int, ...]] | None = None) -> Environment:
    """Combinational logic: any input vector may follow any other once the last one was held for
    ``hold`` gt (default: ``settle``; smaller values also throw glitches at the circuit). ``only`` lists the input
    vectors that occur, if not all of them do."""
    import itertools
    vectors = list(only or itertools.product(*values))
    want = {v: _req(fn(*v)) for v in vectors}
    hold = settle if hold is None else hold
    cap = max(settle, hold)

    def moves(e):
        v, t = e
        yield Move((v, min(t + 1, cap)), v, want[v] if t >= settle else ())
        if t >= hold:
            for w in vectors:
                if w != v:
                    yield Move((w, 1), w, ())

    return Environment(tuple(ports), vectors[0], lambda _: (vectors[0], cap), moves,
                       f"any of {len(vectors)} input vectors, held >= {hold} gt")


def set_reset_env(s: str, r: str, outputs: Mapping[int, Requirement], widths: tuple[int, int], gap: int,
                  settle: int, both: bool = False) -> Environment:
    """Set and reset pulses, one at a time. ``both=True`` adds pulses on both inputs that end in the
    same gt; nothing is demanded after those, use ``order_dependence`` to look at them."""
    lo, hi = widths
    cap = max(gap, settle)

    def start(out: Mapping[str, int]) -> Hashable:
        for q, req in outputs.items():
            if _holds(_req(req), out):
                return ("low", cap, q)
        raise ValueError(f"power-up output {dict(out)} matches no state")

    def moves(e):
        phase, t, q = e
        level = {"low": (0, 0), "s": (15, 0), "r": (0, 15), "both": (15, 15)}
        if phase == "low":
            yield Move(("low", min(t + 1, cap), q), (0, 0),
                       _req(outputs[q]) if t >= settle and q in outputs else ())
            if t >= gap:
                yield Move(("s", 1, 1), (15, 0))
                yield Move(("r", 1, 0), (0, 15))
                if both:
                    yield Move(("both", 1, 2), (15, 15))
        else:
            if t < hi:
                yield Move((phase, t + 1, q), level[phase])
            if t >= lo:
                yield Move(("low", 1, q), (0, 0))

    return Environment((s, r), (0, 0), start, moves, f"set/reset pulses {lo}..{hi} gt, gap >= {gap}")


def integrator_env(up: str, down: str, out: str, step_gt: int, settle: int, both: bool = True,
                   early: int = 0, late: int = 0) -> Environment:
    """Holding ``up`` (``down``) for ``k * step_gt`` gt adds (subtracts) ``k``, clipped to 0..15;
    holding both changes nothing. ``early``/``late`` widen the accepted release times."""
    cap = settle
    longest = 17 * step_gt                                    # by then every level has saturated
    combos = [("u", (15, 0), 1), ("d", (0, 15), -1)] + ([("b", (15, 15), 0)] if both else [])

    def moves(e):
        phase, t, q = e
        if phase == "low":
            yield Move(("low", min(t + 1, cap), q), (0, 0), ((out, q),) if t >= settle else ())
            if t >= settle:
                for name, lv, _ in combos:
                    yield Move((name, 1, q), lv)
            return
        lv, sign = next((l, s) for n, l, s in combos if n == phase)
        k, rest = divmod(t, step_gt)
        if rest >= step_gt - early:
            k, rest = k + 1, 0
        q_now = max(0, min(15, q + sign * k))
        yield Move((phase, t + 1 if t < longest else longest - step_gt + 1, q), lv)
        if k >= 1 and rest <= late:
            yield Move(("low", 1, q_now), (0, 0))

    return Environment((up, down), (0, 0), lambda o: ("low", cap, o[out]), moves,
                       f"{up}/{down} held for multiples of {step_gt} gt")


# ------------------------------------------------------------------------------------------------
# search
# ------------------------------------------------------------------------------------------------
def _holds(req: tuple, outputs: Mapping[str, int]) -> bool:
    for name, want in req:
        if callable(want):
            if not want(outputs[name]):
                return False
        elif outputs[name] != want:
            return False
    return True


@dataclass
class TraceStep:
    t: int
    inputs: dict[str, int]
    actions: list[tuple]
    state: CState
    outputs: dict[str, int]


@dataclass
class CheckResult:
    status: str                          # "proved" | "refuted" | "unknown"
    states: int
    circuit_states: int
    edges: int
    wall_time_s: float
    reason: str = ""
    trace: list[TraceStep] = field(default_factory=list)
    start: tuple | None = None           # (circuit state, idle inputs)
    burnout: dict[str, int] | None = None
    #: some gt had more than one possible outcome although the property held
    order_dependent: bool = False

    @property
    def ok(self) -> bool:
        return self.status == "proved"

    def __str__(self) -> str:
        head = {"proved": "closed", "refuted": "counterexample", "unknown": "not closed"}[self.status]
        return (f"{head}: {self.states} states, {self.edges} transitions, {self.wall_time_s:.1f} s"
                + (f" - {self.reason}" if self.reason else ""))


def check(circuit: Circuit | StaticRedstoneSimulator, inputs: Sequence[PortSpec], outputs: Sequence[PortSpec], env: Environment,
          physics: PhysicsConfig | None = None, max_states: int = 2_000_000, arrival: str = "any",
          glitches: bool = True, starts: Iterable[CState] | None = None, burnout: bool = True) -> CheckResult:
    """Breadth-first search over (circuit state, environment state).

    A simulator in place of the circuit is used as it is, e.g. one that holds an abstract netlist."""
    t0 = time.perf_counter()
    sim = circuit if isinstance(circuit, StaticRedstoneSimulator) else StaticRedstoneSimulator(circuit, inputs, outputs, physics)
    net = flatten(sim.net)
    perm = [env.ports.index(p) if p in env.ports else None for p in net.ports]
    if set(env.ports) - set(net.ports):
        raise ValueError(f"environment drives unknown ports {set(env.ports) - set(net.ports)}")

    def vec(v: tuple[int, ...]) -> tuple[int, ...]:
        return tuple(0 if k is None else v[k] for k in perm)

    idle = vec(env.idle)
    if starts is None:
        sim.reset(dict(zip(net.ports, idle)))
        if sim.settle(max_gt=400) is None:
            return CheckResult("refuted", 0, 0, 0, time.perf_counter() - t0, "never settles after power-up")
        starts = [state_of(sim)]
    stepper = Stepper(net, arrival, glitches)
    out_reads = list(net.outputs.items())
    levels: dict[tuple, dict[str, int]] = {}

    def outs(state: CState, ports: tuple) -> dict[str, int]:
        key = (state[0], ports)
        r = levels.get(key)
        if r is None:
            r = levels[key] = {k: f.value(state[0], ports) for k, f in out_reads}
        return r

    index: dict[tuple, int] = {}
    nodes: list[tuple] = []
    parent: list[int] = []
    edges_from: list[int] = []
    edges_to: list[int] = []
    branched = False
    for s in starts:
        key = (s, idle, env.start(outs(s, idle)))
        if key not in index:
            index[key] = len(nodes)
            nodes.append(key)
            parent.append(-1)
    moves_memo: dict[Hashable, list[Move]] = {}

    def result(status: str, reason: str = "", bad: tuple | None = None) -> CheckResult:
        r = CheckResult(status, len(nodes), len({n[0] for n in nodes}), len(edges_to),
                        time.perf_counter() - t0, reason, order_dependent=branched)
        if bad is not None:
            at, state, ports = bad
            chain = [(state, ports)]
            while at != -1:
                chain.append(nodes[at][:2])
                at = parent[at]
            chain.reverse()
            r.start = chain[0]
            for t, ((a, pa), (b, pb)) in enumerate(zip(chain, chain[1:]), 1):
                r.trace.append(TraceStep(t, dict(zip(net.ports, pb)), stepper.explain(a, pa, pb, b), b,
                                         dict(outs(b, pb))))
        return r

    head = 0
    while head < len(nodes):
        state, ports, e = nodes[head]
        mv = moves_memo.get(e)
        if mv is None:
            mv = moves_memo[e] = [Move(m.env, vec(m.inputs), m.require) for m in env.moves(e)]
        for m in mv:
            nxt = stepper.successors(state, ports, m.inputs)
            if len(nxt) > 1:
                branched = True
            for s in nxt:
                if m.require and not _holds(m.require, outs(s, m.inputs)):
                    want = {k: getattr(v, "__name__", v) for k, v in m.require}
                    return result("refuted", f"outputs {outs(s, m.inputs)}, expected {want}", (head, s, m.inputs))
                key = (s, m.inputs, m.env)
                j = index.get(key)
                if j is None:
                    j = index[key] = len(nodes)
                    nodes.append(key)
                    parent.append(head)
                    if j >= max_states:
                        return result("unknown", f"stopped at {max_states} states")
                edges_from.append(head)
                edges_to.append(j)
        head += 1
    res = result("proved")
    if burnout:
        res.burnout = _burnout_bound(net, nodes, edges_from, edges_to, sim.physics.torch_burnout_window_gt)
        worst = max(res.burnout.values(), default=0)
        if worst >= sim.physics.torch_burnout_max_offs:
            res.status = "refuted"
            res.reason = f"a torch can burn out: {worst} switch-offs within the window {res.burnout}"
    return res


def _burnout_bound(net: FlatNet, nodes: list[tuple], src: list[int], dst: list[int], window: int) -> dict[str, int]:
    """Largest number of switch-offs any torch can make in ``window + 1`` consecutive gt, over all
    paths of the state graph."""
    import numpy as np
    torches = [i for i, k in enumerate(net.kind) if k == TORCH]
    if not torches or not src:
        return {}
    a, b = np.asarray(src), np.asarray(dst)            # ``a`` is ascending
    first = np.flatnonzero(np.r_[True, a[1:] != a[:-1]])
    owners = a[first]
    res = {}
    for i in torches:
        lit = np.fromiter((n[0][0][i] > 0 for n in nodes), bool, len(nodes))
        off = (lit[a] & ~lit[b]).astype(np.int16)
        best = np.zeros(len(nodes), np.int16)
        for _ in range(window + 1):
            step = np.maximum.reduceat(off + best[b], first)
            best = np.zeros(len(nodes), np.int16)
            best[owners] = step
        res[str(net.coords[i])] = int(best.max())
    return res


def replay(circuit: Circuit, inputs: Sequence[PortSpec], outputs: Sequence[PortSpec], result: CheckResult,
           physics: PhysicsConfig | None = None) -> bool:
    """Run a counterexample on ``simulator.py`` event by event; True if every state is reproduced."""
    if result.start is None:
        raise ValueError("this result carries no trace")
    sim = StaticRedstoneSimulator(circuit, inputs, outputs, physics)
    load_state(sim, *result.start)
    st = sim.state
    for step in result.trace:
        st.t += 1
        due = [i for i, d in enumerate(st.due) if d == st.t]
        for i in due:
            st.due[i] = None
        waiting = set(due)
        for kind, i, _, cd in step.actions:
            if kind == "fire":
                waiting.discard(i)
                sim._fire(st, i, waiting)
            else:
                sim._apply_input(st, i, step.inputs[sim.net.ports[i]], waiting)
            for j, c in enumerate(cd):             # glitch ticks chosen by the checker
                if c and st.due[j] is None:
                    sim._schedule(st, j, sim.net.comps[j].delay_gt, sim._priority(st, sim.net.comps[j]))
        if state_of(sim) != step.state or sim.outputs() != step.outputs:
            return False
    return True


def order_dependence(circuit: Circuit, inputs: Sequence[PortSpec], outputs: Sequence[PortSpec], env: Environment,
                     physics: PhysicsConfig | None = None, max_states: int = 200_000) -> tuple | None:
    """First (gt outcome set) where the settled result depends on update order: returns
    ``(state, old inputs, new inputs, final states)`` or ``None``. "Final" means after the inputs
    stay constant until nothing is scheduled any more."""
    sim = StaticRedstoneSimulator(circuit, inputs, outputs, physics)
    net = flatten(sim.net)
    perm = [env.ports.index(p) for p in net.ports]
    idle = tuple(env.idle[k] for k in perm)
    sim.reset(dict(zip(net.ports, idle)))
    if sim.settle(max_gt=400) is None:
        raise ValueError("never settles after power-up")
    stepper = Stepper(net)

    def finals(s: CState, ports: tuple) -> frozenset:
        seen, stack, res = {s}, [s], set()
        while stack:
            c = stack.pop()
            if not any(c[1]):
                res.add(c[0])
                continue
            nxt = stepper.successors(c, ports, ports)
            for n in nxt:
                if n not in seen:
                    seen.add(n)
                    stack.append(n)
            if len(seen) > 5000:
                break
        return frozenset(res) if res else frozenset({"oscillates"})

    start = (state_of(sim), idle, env.start(sim.outputs()))
    seen, queue = {start}, [start]
    for state, ports, e in queue:
        for m in env.moves(e):
            new = tuple(m.inputs[k] for k in perm)
            nxt = stepper.successors(state, ports, new)
            if len(nxt) > 1:
                ends = frozenset().union(*(finals(s, new) for s in nxt))
                if len(ends) > 1:
                    return state, ports, new, ends
            for s in nxt:
                key = (s, new, m.env)
                if key not in seen:
                    seen.add(key)
                    queue.append(key)
        if len(seen) > max_states:
            break
    return None
