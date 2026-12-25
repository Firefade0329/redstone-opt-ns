"""Z3 proofs that a memory circuit behaves for input sequences of any length.

The resting states ``S*(key)`` are found by simulation and stored in tables. Each *lemma* starts in
"any table state with a symbolic key", plays an input waveform with symbolic levels and pulse
widths, and shows that the circuit ends in exactly the table state of the new key, free of races.
Because every lemma ends where another one may start, induction over the input sequence covers all
legal sequences: pulses of any allowed width, each starting once the previous one has settled.

``prove_toggle`` / ``prove_fsm``   pulse-driven state machines (T flip-flop, counters)
``prove_latch``                    data + enable memories, all 16 x 16 level pairs at once
``prove_integrator``               "held for k * x gt changes the level by k"
"""
from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import z3

from ..core.circuit import Circuit
from ..core.spec import CircuitSpec, FSMSpec, PhysicsConfig, PortSpec
from ..physics.rules import Netlist
from ..physics.simulator import StaticRedstoneSimulator
from .explicit import CState, flatten, load_state, state_of
from .z3_equiv import (BURNOUT_ASSUMPTION, RACE_ASSUMPTION, Bool, Counterexample, Level, Obligations,
                       ProofResult, SymCircuit, SymState, b_and, b_ne, b_not, b_or, combine, l_ite, l_ne, model_bool,
                       model_int)

Key = tuple[int, ...]
#: inputs played once after placing the build, e.g. a reset: ``[({"UP": 15}, 100)]``
Prepare = Sequence[tuple[Mapping[str, int], int]]


# ------------------------------------------------------------------------------------------------
# symbolic variables
# ------------------------------------------------------------------------------------------------
class Time:
    """A symbolic number of gt: ``lo, lo + step, .. hi``. Comparisons outside the range fold to constants."""

    def __init__(self, name: str, lo: int, hi: int, step: int = 1) -> None:
        self.name, self.lo, self.hi, self.step = name, lo, hi - (hi - lo) % step, step
        hi = self.hi
        self.var = z3.BitVec(name, 8) if hi > lo else lo

    def at_least(self, k: int) -> Bool:
        if k <= self.lo:
            return True
        return False if k > self.hi else z3.UGE(self.var, k)

    def equals(self, k: int) -> Bool:
        if not self.lo <= k <= self.hi or (k - self.lo) % self.step:
            return False
        return True if self.lo == self.hi else self.var == k

    def domain(self) -> list[Bool]:
        if self.lo == self.hi:
            return []
        grid = [z3.URem(self.var - self.lo, self.step) == 0] if self.step > 1 else []
        return [z3.UGE(self.var, self.lo), z3.ULE(self.var, self.hi), *grid]


def level_var(name: str) -> z3.BitVecRef:
    return z3.BitVec(name, 4)


# ------------------------------------------------------------------------------------------------
# tables of states
# ------------------------------------------------------------------------------------------------
@dataclass
class StateTable:
    """Concrete circuit states by key. A key may have several states (different phases of the same
    logical situation); then "is in the table" means "is one of them"."""

    name: str
    ports: Callable[[Key], tuple[int, ...]]                # input levels that belong to the key
    entries: dict[Key, list[CState]] = field(default_factory=dict)

    def add(self, key: Key, state: CState) -> bool:
        states = self.entries.setdefault(key, [])
        if state in states:
            return False
        states.append(state)
        return True

    @property
    def unique(self) -> bool:
        return all(len(v) == 1 for v in self.entries.values())

    def __len__(self) -> int:
        return sum(map(len, self.entries.values()))

    def _key_is(self, key: Sequence[Level], k: Key) -> Bool:
        return b_and(*(b_not(l_ne(a, b)) for a, b in zip(key, k)))

    def _select(self, key: Sequence[Level], values: Mapping[Key, int], binary: bool):
        """The value as a formula over the key; recognises constants, copies and inversions."""
        groups: dict[int, list[Key]] = {}
        for k, v in values.items():
            groups.setdefault(v, []).append(k)
        if len(groups) == 1:
            v = next(iter(groups))
            return v > 0 if binary else v
        if not binary:
            for j, a in enumerate(key):
                if all(v == k[j] for k, v in values.items()):
                    return a
                if not isinstance(a, int) and all(v == 15 - k[j] for k, v in values.items()):
                    return ~a
        for j, a in enumerate(key):                        # depends on one key component only?
            one: dict[int, int] = {}
            if all(one.setdefault(k[j], v) == v for k, v in values.items()):
                key, groups = (a,), {}
                for k, v in one.items():
                    groups.setdefault(v, []).append((k,))
                break
        order = sorted(groups, key=lambda v: len(groups[v]))
        if binary:
            small = order[0]
            hit = b_or(*(self._key_is(key, k) for k in groups[small]))
            return hit if small > 0 else b_not(hit)
        res: Level = order[-1]
        for v in order[:-1]:
            res = l_ite(b_or(*(self._key_is(key, k) for k in groups[v])), v, res)
        return res

    def in_domain(self, key: Sequence[Level]) -> Bool:
        need = 1
        for _ in key:
            need *= 16
        if len(self.entries) == need:
            return True
        return b_or(*(self._key_is(key, k) for k in self.entries))

    def start(self, sym: SymCircuit, key: Sequence[Level], ports: Sequence[Level]) -> tuple[SymState, list[Bool]]:
        """Symbolic state "some entry of ``key``" and the constraints that go with it."""
        if self.unique:
            out = [self._select(key, {k: s[0][0][i] for k, s in self.entries.items()}, b)
                   for i, b in enumerate(sym.binary)]
            due = [[self._select(key, {k: 15 * (s[0][1][i] & 31 == c + 1) for k, s in self.entries.items()}, True)
                    for c in range(d)] for i, d in enumerate(sym.net.delay)]
            return SymState(out, due, [[False] * d for d in sym.net.delay], list(ports)), [self.in_domain(key)]
        st = sym.free(f"s_{self.name}", ports, ticks=True)
        return st, [self.contains(sym, st, key)]

    def contains(self, sym: SymCircuit, st: SymState, key: Sequence[Level]) -> Bool:
        if self.unique:
            want, _ = self.start(sym, key, st.ports)
            diff = [sym.differs(i, a, b) for i, (a, b) in enumerate(zip(st.out, want.out))]
            diff += [b_ne(a, b) for p, q in zip(st.due, want.due) for a, b in zip(p, q)]
            diff += [x for q in st.maybe for x in q]
            return b_and(self.in_domain(key), b_not(b_or(*diff)))
        return b_or(*(b_and(self._key_is(key, k), sym.equals(st, s)) for k, ss in self.entries.items() for s in ss))


# ------------------------------------------------------------------------------------------------
# lemmas
# ------------------------------------------------------------------------------------------------
@dataclass
class Lemma:
    """``wave(t)`` gives the input levels (net port order) in gt ``t``; ``wave(0)`` are the levels the
    start state rests on. ``end_when(t)`` says at which gt the state must be in ``end`` with key
    ``end_key``."""

    name: str
    start: StateTable
    start_key: Sequence[Level]
    wave: Callable[[int], Sequence[Level]]
    end: StateTable
    end_key: Sequence[Level]
    steps: int
    end_when: Callable[[int], Bool]
    levels: Sequence[z3.BitVecRef] = ()
    times: Sequence[Time] = ()
    #: extra restrictions on the symbolic levels
    where: Sequence[Bool] = ()
    #: input levels and duration that bring ``end`` to rest, for replaying counterexamples
    tail: tuple[tuple[int, ...], int] | None = None


class ClosureProver:
    """``circuit`` may also be a compiled netlist, i.e. a network without a layout; of the ports only the names and
    domains count then."""

    def __init__(self, circuit: Circuit | Netlist, inputs: Sequence[PortSpec], outputs: Sequence[PortSpec],
                 expect: Callable[[Key], Mapping[str, int]], physics: PhysicsConfig | None = None,
                 timeout_s: float = 120.0, prepare: Prepare = ()) -> None:
        self.circuit, self.inputs, self.outputs = circuit, list(inputs), list(outputs)
        self.physics, self.timeout_s = physics, timeout_s
        self.name = circuit.name if isinstance(circuit, Circuit) else "network"
        self.sim = self.simulator()
        self.net = flatten(self.sim.net)
        self.sym = SymCircuit(self.net)
        self.expect = expect
        self.prepare = prepare
        self.dom = {p.name: p.domain for p in outputs}

    # -- simulation -------------------------------------------------------------------------------
    def simulator(self, order: str = "fifo", seed: int = 0) -> StaticRedstoneSimulator:
        if not isinstance(self.circuit, Circuit):
            return StaticRedstoneSimulator.from_netlist(self.circuit, order, seed)
        return StaticRedstoneSimulator(self.circuit, self.inputs, self.outputs, self.physics, order, seed)

    def vec(self, levels: Mapping[str, int]) -> tuple[int, ...]:
        return tuple(int(levels.get(p, 0)) for p in self.net.ports)

    def play(self, state: CState, ports: Sequence[int], wave: Sequence[tuple[Sequence[int], int]]) -> CState:
        """Simulate ``wave`` = [(levels, gt), ...] from a given state."""
        load_state(self.sim, state, ports)
        for levels, gt in wave:
            for _ in range(gt):
                self.sim.advance(self.sim.state, dict(zip(self.net.ports, levels)))
        return state_of(self.sim)

    def read(self, state: CState, ports: Sequence[int]) -> dict[str, int]:
        return {k: r.value(state[0], ports) for k, r in self.net.outputs.items()}

    def power_up(self, ports: Sequence[int]) -> CState | None:
        """Resting state after placing the circuit and playing the ``prepare`` inputs."""
        self.sim.reset(dict(zip(self.net.ports, ports)))
        for levels, gt in self.prepare:
            for _ in range(gt):
                self.sim.advance(self.sim.state, {**dict(zip(self.net.ports, ports)), **levels})
        done = self.sim.settle(dict(zip(self.net.ports, ports)), max_gt=400)
        return None if done is None else state_of(self.sim)

    def output_ok(self, got: Mapping[str, int], want: Mapping[str, int]) -> bool:
        return all(got[k] == v if self.dom[k] == "analog_15" else (got[k] > 0) == (v > 0) for k, v in want.items())

    # -- proofs -----------------------------------------------------------------------------------
    def check_table(self, table: StateTable) -> ProofResult:
        """Every entry rests and shows the right output (plain evaluation, no solver needed)."""
        t0 = time.perf_counter()
        r = ProofResult("proved", f"{self.name}: table '{table.name}' ({len(table)} states) rests with the "
                        "right outputs", "evaluation")
        for key, states in table.entries.items():
            ports = table.ports(key)
            for s in states:
                st = self.sym.concrete(s, ports)
                got, want = self.read(s, ports), dict(self.expect(key))
                if not self.sym.resting(st):
                    r.status, r.reason = "refuted", f"state for key {key} does not rest"
                elif not self.output_ok(got, want):
                    r.status, r.reason = "refuted", f"key {key}: outputs {got}, expected {want}"
        r.wall_time_s = time.perf_counter() - t0
        return r

    def prove(self, lem: Lemma) -> ProofResult:
        r = self._prove(lem, SymCircuit(self.net))
        if r.status == "unknown" and r.counterexample and r.counterexample.violated.startswith("race"):
            sym = SymCircuit(self.net)
            sym.any_order()
            again = self._prove(lem, sym)
            again.wall_time_s += r.wall_time_s
            return r if again.status == "unknown" else again
        return r

    def _prove(self, lem: Lemma, sym: SymCircuit) -> ProofResult:
        t0 = time.perf_counter()
        res = ProofResult("unknown", f"{self.name}: {lem.name}", "z3/symbolic execution",
                          [RACE_ASSUMPTION, BURNOUT_ASSUMPTION])
        st, dom = lem.start.start(sym, lem.start_key, lem.wave(0))
        start = st
        dom = [d for d in (*dom, *lem.where) if d is not True]
        for v in lem.times:
            dom += v.domain()
        ob = Obligations(sym, [d if not isinstance(d, bool) else z3.BoolVal(d) for d in dom])
        for t in range(1, lem.steps + 1):
            st, races = sym.step(st, lem.wave(t))
            ob.races(t, races)
            when = lem.end_when(t)
            if when is not False:
                ob.add("does not end in the expected state", t,
                       b_and(when, b_not(lem.end.contains(sym, st, lem.end_key))))
        verdict, model, text, why = ob.solve(self.timeout_s)
        res.queries.append((lem.name, text))
        res.stats = {"gt": lem.steps, "conditions": len(ob.bad)}
        if verdict == "unsat":
            res.status = "proved"
        elif verdict == "sat":
            hit = next((b for b in ob.bad if not b[0].startswith("race") and model_bool(model, b[2])), None) \
                or next(b for b in ob.bad if model_bool(model, b[2]))
            waves = [[model_int(model, v) for v in lem.wave(t)] for t in range(lem.steps + 1)]
            at = next(t for t in range(lem.steps + 1) if model_bool(model, lem.end_when(t)))
            end_key = tuple(model_int(model, k) for k in lem.end_key)
            waves = waves[:at + 1]
            if lem.tail:
                waves += [list(lem.tail[0])] * lem.tail[1]
            var = {str(v): model_int(model, v) for v in lem.levels}
            var |= {v.name: v.lo if v.lo == v.hi else model.eval(v.var, model_completion=True).as_long()
                    for v in lem.times}
            want = dict(self.expect(end_key))
            cex = Counterexample(hit[0], var, sym.evaluate(start, model), tuple(waves[0]),
                                 {p: [w[i] for w in waves[1:]] for i, p in enumerate(self.net.ports)},
                                 want, len(waves) - 1)
            res.counterexample = cex
            res.status = "refuted" if self._replay(cex) else "unknown"
            res.reason = f"{hit[0]} for {var}" + (
                f": outputs {cex.observed}, expected {cex.expected}" if cex.replayed
                else "; the simulator still gives the right outputs, so this may only be a harmless race "
                     "or an extra internal state")
        else:
            res.reason = f"solver gave up: {why}"
        res.wall_time_s = time.perf_counter() - t0
        return res

    def _replay(self, cex: Counterexample, seeds: int = 80) -> bool:
        """True if some update order misses the expected outputs."""
        for seed in range(-1, seeds):
            sim = self.simulator("fifo" if seed < 0 else "random", seed)
            load_state(sim, cex.start, cex.start_inputs)
            got: dict[str, int] = {}
            for k in range(cex.check_at):
                got = sim.step({p: w[k] for p, w in cex.waveform.items()}).outputs
            if not self.output_ok(got, cex.expected):
                cex.replayed, cex.observed, cex.seed = True, got, seed
                return True
        return False


def _pulse(levels_low: Sequence[Level], levels_high: Sequence[Level], w: Time) -> Callable[[int], Sequence[Level]]:
    """High during gt 1..w, low before and after."""
    def wave(t: int) -> Sequence[Level]:
        on = b_and(t >= 1, w.at_least(t))
        return [l_ite(on, a, b) if not (isinstance(a, int) and a == b) else a for a, b in zip(levels_high, levels_low)]
    return wave


def _failed(prop: str, why: str, t0: float, status: str = "refuted") -> ProofResult:
    return ProofResult(status, prop, "simulation", reason=why, wall_time_s=time.perf_counter() - t0)


# ------------------------------------------------------------------------------------------------
# pulse-driven state machines
# ------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class PulseEdge:
    source: int
    dest: int
    port: str
    widths: tuple[int, int]
    high: int = 15


def prove_pulse_machine(circuit: Circuit | Netlist, inputs: Sequence[PortSpec], outputs: Sequence[PortSpec],
                        state_outputs: Sequence[Mapping[str, int]], edges: Sequence[PulseEdge], settle_gt: int,
                        hold: Mapping[str, int] | None = None, unbounded: bool = True,
                        physics: PhysicsConfig | None = None, timeout_s: float = 120.0,
                        prepare: Prepare = ()) -> ProofResult:
    """States 0..n-1 with one input pulse per transition.

    Proves for every edge and every integer width in its range: a pulse that starts at rest in state
    ``source`` leaves the circuit at rest in state ``dest`` ``settle_gt`` gt after the falling edge.
    ``unbounded`` additionally tries to show that the circuit is at rest while the input is still
    high at the longest width, which extends the result to all longer pulses.
    """
    t0 = time.perf_counter()
    pr = ClosureProver(circuit, inputs, outputs, lambda k: state_outputs[k[0]], physics, timeout_s, prepare)
    prop = f"{pr.name}: {len(state_outputs)}-state machine closed under input pulses"
    low = pr.vec(hold or {})
    table = StateTable("rest", lambda k: low)
    s = pr.power_up(low)
    if s is None:
        return _failed(prop, "never settles after power-up; it may need a reset, see 'prepare'", t0)
    got = pr.read(s, low)
    q0 = [q for q, want in enumerate(state_outputs) if pr.output_ok(got, want)]
    if not q0:
        return _failed(prop, f"power-up outputs {got} match no state", t0)
    # several states may share the same outputs: take the first assignment that is consistent
    problem = ""
    for q in q0:
        table.entries.clear()
        table.add((q,), s)
        todo, problem = [(q, s)], ""
        for a, state in todo:
            for e in edges:
                if e.source != a or problem:
                    continue
                high = pr.vec({**(hold or {}), e.port: e.high})
                for w in sorted({e.widths[0], e.widths[1]}):
                    end = pr.play(state, low, [(high, w), (low, settle_gt)])
                    out = pr.read(end, low)
                    if any(end[1]) or not pr.output_ok(out, state_outputs[e.dest]):
                        problem = (f"state {a}, pulse of {w} gt on {e.port}: outputs {out} "
                                   f"{'(still switching) ' if any(end[1]) else ''}instead of "
                                   f"{dict(state_outputs[e.dest])} after {settle_gt} gt")
                        cex = Counterexample("simulation", {"q": a, "w": w}, state, low,
                                             {p: [high[i]] * w + [low[i]] * (settle_gt)
                                              for i, p in enumerate(pr.net.ports)},
                                             dict(state_outputs[e.dest]), w + settle_gt, True, out, -1)
                        break
                    if (e.dest,) not in table.entries:
                        table.add((e.dest,), end)
                        todo.append((e.dest, end))
            if problem:
                break
        if not problem:
            break
    if problem:
        r = _failed(prop, problem, t0)
        r.counterexample = cex
        return r
    missing = [q for q in range(len(state_outputs)) if (q,) not in table.entries]
    if missing:
        return _failed(prop, f"states {missing} are never reached from power-up", t0)
    parts = [pr.check_table(table)]
    groups: dict[tuple, list[PulseEdge]] = {}
    for e in edges:
        groups.setdefault((e.port, e.widths, e.high), []).append(e)
    notes = []
    for (port, (lo, hi), level), es in groups.items():
        q = level_var("q")
        dest: Level = es[0].dest
        for e in es[1:]:
            dest = l_ite(b_not(l_ne(q, e.source)), e.dest, dest)
        w = Time("w", lo, hi)
        high = pr.vec({**(hold or {}), port: level})
        sources = StateTable("rest", table.ports, {(e.source,): table.entries[(e.source,)] for e in es})
        lem = Lemma(f"pulse on {port}, {lo}..{hi} gt wide, settled {settle_gt} gt after it", sources, (q,),
                    _pulse(low, high, w), table, (dest,), hi + settle_gt,
                    lambda t, w=w: w.equals(t - settle_gt), [q], [w])
        parts.append(pr.prove(lem))
        if unbounded and parts[-1].ok:
            if _rests_while_high(pr, sources, q, low, high, hi):
                notes.append(f"pulses on {port} may be arbitrarily long (>= {lo} gt)")
    res = combine(prop, "z3 induction over pulses", parts,
                  [f"at least {settle_gt} gt between the end of one pulse and the start of the next"])
    res.stats = {"states": len(table), "min_gap_gt": settle_gt, "notes": notes}
    res.wall_time_s = time.perf_counter() - t0
    return res


def _rests_while_high(pr: ClosureProver, sources: StateTable, q, low, high, hi: int) -> bool:
    st, dom = sources.start(pr.sym, (q,), low)
    for _ in range(hi):
        st, _races = pr.sym.step(st, high)
    ob = Obligations(pr.sym, [d for d in dom if not isinstance(d, bool)])
    ob.add("moving", hi, b_not(pr.sym.resting(st)))
    return ob.solve(pr.timeout_s)[0] == "unsat"


def prove_toggle(circuit: Circuit | Netlist, inputs: Sequence[PortSpec], outputs: Sequence[PortSpec], clk: str,
                 out: str, widths: tuple[int, int] = (4, 20), settle_gt: int = 16, **kw) -> ProofResult:
    """T flip-flop: every clock pulse inverts ``out``."""
    return prove_pulse_machine(circuit, inputs, outputs, [{out: 0}, {out: 15}],
                               [PulseEdge(0, 1, clk, widths), PulseEdge(1, 0, clk, widths)], settle_gt, **kw)


def prove_fsm(circuit: Circuit, spec: CircuitSpec, unbounded: bool = True, timeout_s: float = 120.0) -> ProofResult:
    """The ``fsm`` section of a task file. All integer widths between the smallest and largest listed
    pulse are proven, not only the listed ones."""
    fsm: FSMSpec = spec.fsm  # type: ignore[assignment]
    if fsm is None or fsm.memory_mode != "fixed_point":
        raise ValueError("prove_fsm needs an fsm section with memory_mode 'fixed_point'")
    idx = {s: i for i, s in enumerate(fsm.states)}
    edges, settle = [], 0
    for tr in fsm.transitions:
        if len(tr.input_waveforms) != 1 or tr.static_inputs:
            raise ValueError("only transitions with a single pulsed port are supported here")
        w = tr.input_waveforms[0]
        edges.append(PulseEdge(idx[tr.from_state], idx[tr.to_state], w.port,
                               (min(w.pulse_widths_gt), max(w.pulse_widths_gt)), w.high_value))
        settle = max(settle, w.max_settle_gt)
    return prove_pulse_machine(circuit, spec.ports.inputs, spec.ports.outputs,
                               [fsm.outputs.get(s, {}) for s in fsm.states], edges, settle, fsm.hold_inputs,
                               unbounded, spec.physics(), timeout_s)


# ------------------------------------------------------------------------------------------------
# data + enable memory
# ------------------------------------------------------------------------------------------------
def prove_latch(circuit: Circuit | Netlist, inputs: Sequence[PortSpec], outputs: Sequence[PortSpec], data: str,
                enable: str, out: str, widths: tuple[int, int] = (4, 20), settle_gt: int = 16, write_level: int = 15,
                idle_level: int = 0, levels: Sequence[int] = tuple(range(16)), unbounded: bool = True,
                physics: PhysicsConfig | None = None, timeout_s: float = 300.0,
                prepare: Prepare = ()) -> ProofResult:
    """``out`` keeps its level while ``enable`` is idle, whatever ``data`` does, and takes the level of
    ``data`` with every enable pulse. Levels are symbolic: all (stored, data) pairs in one query.

    ``levels`` restricts the data alphabet, e.g. ``(0, 15)`` for a binary D latch.
    """
    t0 = time.perf_counter()
    pr = ClosureProver(circuit, inputs, outputs, lambda k: {out: k[0]}, physics, timeout_s, prepare)
    prop = f"{pr.name}: stores {len(levels)} levels, closed under writes and data changes"

    def idle(d: Level) -> list[Level]:
        return [d if p == data else idle_level if p == enable else 0 for p in pr.net.ports]

    def write(d: Level) -> list[Level]:
        return [d if p == data else write_level if p == enable else 0 for p in pr.net.ports]

    table = StateTable("rest", lambda k: tuple(idle(k[1])))
    s = pr.power_up(idle(levels[0]))
    if s is None:
        return _failed(prop, "never settles after power-up; it may need a reset, see 'prepare'", t0)
    prev = idle(levels[0])
    for q in levels:
        before = pr.play(s, prev, [(idle(q), settle_gt)])
        s = pr.play(before, idle(q), [(write(q), widths[0]), (idle(q), settle_gt)])
        prev = idle(q)
        got = pr.read(s, prev)
        if any(s[1]) or not pr.output_ok(got, {out: q}):
            r = _failed(prop, f"writing {q} with a pulse of {widths[0]} gt leaves outputs {got}"
                        f"{' (still switching)' if any(s[1]) else ''} after {settle_gt} gt", t0)
            r.counterexample = Counterexample(
                "simulation", {"d": q, "w": widths[0]}, before, tuple(prev),
                {p: [write(q)[i]] * widths[0] + [idle(q)[i]] * (settle_gt) for i, p in enumerate(pr.net.ports)},
                {out: q}, widths[0] + settle_gt, True, got, -1)
            return r
        for d in levels:
            sd = s if d == q else pr.play(s, idle(q), [(idle(d), settle_gt)])
            table.add((q, d), sd)
    parts = [pr.check_table(table)]
    if parts[0].ok:
        q, d, d1 = level_var("q"), level_var("d"), level_var("d_new")
        move = Lemma("data changes while idle", table, (q, d), lambda t: idle(d1 if t else d), table, (q, d1),
                     settle_gt, lambda t: t == settle_gt, [q, d, d1], where=[table.in_domain((q, d1))])
        w = Time("w", *widths)
        store = Lemma(f"enable pulse {widths[0]}..{widths[1]} gt", table, (q, d), _pulse(idle(d), write(d), w),
                      table, (d, d), widths[1] + settle_gt, lambda t: w.equals(t - settle_gt), [q, d], [w])
        parts.append(pr.prove(move))
        parts.append(pr.prove(store))
    res = combine(prop, "z3 induction over writes and data changes", parts,
                  [f"inputs change at least {settle_gt} gt after the previous change (except the enable edges of "
                   f"one pulse)", f"{data} is stable during the pulse"])
    res.stats = {"states": len(table), "min_gap_gt": settle_gt}
    if unbounded and res.ok:
        q, d = level_var("q"), level_var("d")
        st, dom = table.start(pr.sym, (q, d), idle(d))
        for _ in range(widths[1]):
            st, _races = pr.sym.step(st, write(d))
        ob = Obligations(pr.sym, [x for x in dom if not isinstance(x, bool)])
        ob.add("moving", widths[1], b_not(pr.sym.resting(st)))
        if ob.solve(timeout_s)[0] == "unsat":
            res.stats["notes"] = [f"enable may stay on arbitrarily long (>= {widths[0]} gt)"]
    res.wall_time_s = time.perf_counter() - t0
    return res


# ------------------------------------------------------------------------------------------------
# up/down integrator
# ------------------------------------------------------------------------------------------------
def prove_integrator(circuit: Circuit | Netlist, inputs: Sequence[PortSpec], outputs: Sequence[PortSpec], up: str,
                     down: str, out: str, step_gt: int, settle_gt: int = 20, late: int = 0, both: bool = True,
                     both_widths: tuple[int, int] | None = None, physics: PhysicsConfig | None = None,
                     timeout_s: float = 300.0, prepare: Prepare = ()) -> ProofResult:
    """Holding ``up`` for ``k * step_gt`` gt adds exactly ``k`` (at most 15), ``down`` subtracts.

    Lemmas for each direction, all with a symbolic level: *start* (rest -> running after one period),
    *continue* (one more period = one more step, also when saturated), *release* (up to ``late`` gt
    after a period, running -> rest with the level reached). Induction over the periods gives every
    ``k``; induction over the pulses gives every sequence. A long loop may need ``prepare`` (hold one
    input until it saturates) because freshly placed parts leave stray signals in it. ``both`` adds:
    simultaneous pulses on the two inputs change nothing, for up to 8 periods or any width in ``both_widths``.
    """
    t0 = time.perf_counter()
    pr = ClosureProver(circuit, inputs, outputs, lambda k: {out: k[0]}, physics, timeout_s, prepare)
    prop = f"{pr.name}: +/-1 per {step_gt} gt, all 16 levels, saturating at 0 and 15"
    low = pr.vec({})
    rest = StateTable("rest", lambda k: low)
    s = pr.power_up(low)
    if s is None:
        return _failed(prop, "never settles after power-up; it may need a reset, see 'prepare'", t0)
    n0 = pr.read(s, low)[out]
    rest.add((n0,), s)
    drive = {+1: pr.vec({up: 15}), -1: pr.vec({down: 15})}

    def clip(n: int) -> int:
        return max(0, min(15, n))

    for sign in (+1, -1):
        n, st = n0, s
        while n != clip(n + sign):
            end = pr.play(st, low, [(drive[sign], step_gt), (low, settle_gt)])
            got = pr.read(end, low)[out]
            if any(end[1]) or got != n + sign:
                r = _failed(prop, f"level {n}: {'up' if sign > 0 else 'down'} for {step_gt} gt gives {got}"
                            f"{' (still switching)' if any(end[1]) else ''}, expected {n + sign}", t0)
                r.counterexample = Counterexample(
                    "simulation", {"n": n}, st, low,
                    {p: [drive[sign][i]] * step_gt + [low[i]] * (settle_gt) for i, p in enumerate(pr.net.ports)},
                    {out: n + sign}, step_gt + settle_gt, True, {out: got}, -1)
                return r
            n, st = n + sign, end
            rest.add((n,), st)
    parts = [pr.check_table(rest)]
    for sign in (+1, -1):
        name, port = ("up", up) if sign > 0 else ("down", down)
        high = drive[sign]
        run = StateTable(f"run_{name}", lambda k, h=high: h)
        todo = []
        for (n,), ss in rest.entries.items():
            e = (clip(n + sign), pr.play(ss[0], low, [(high, step_gt)]))
            if run.add((e[0],), e[1]):
                todo.append(e)
        for m, st in todo:
            e = (clip(m + sign), pr.play(st, high, [(high, step_gt)]))
            if run.add((e[0],), e[1]):
                todo.append(e)
            if len(todo) > 400:
                return _failed(prop, f"holding {port} never becomes periodic", t0, "unknown")
        n = level_var("n")
        nxt = l_ite(n == 15, 15, n + 1) if sign > 0 else l_ite(n == 0, 0, n - 1)
        end = lambda t: t == step_gt                                                       # noqa: E731
        parts.append(pr.prove(Lemma(f"{port}: first {step_gt} gt", rest, (n,), lambda t, h=high: h if t else low,
                                    run, (nxt,), step_gt, end, [n], tail=(low, settle_gt))))
        parts.append(pr.prove(Lemma(f"{port}: {step_gt} gt more", run, (n,), lambda t, h=high: h, run, (nxt,),
                                    step_gt, end, [n], tail=(low, settle_gt))))
        extra = Time("extra", 0, late)
        parts.append(pr.prove(Lemma(
            f"{port}: release up to {late} gt late", run, (n,),
            lambda t, h=high: [l_ite(b_or(t == 0, extra.at_least(t)), a, b) for a, b in zip(h, low)],
            rest, (n,), late + settle_gt, lambda t: extra.equals(t - settle_gt), [n], [extra])))
    if both:
        n = level_var("n")
        w = Time("w", *both_widths) if both_widths else Time("w", step_gt, 8 * step_gt, step_gt)
        parts.append(pr.prove(Lemma(f"{up} and {down} together, {w.lo}..{w.hi} gt" + f" in steps of {w.step}" * (w.step > 1),
                                    rest, (n,), _pulse(low, pr.vec({up: 15, down: 15}), w), rest, (n,),
                                    w.hi + settle_gt, lambda t: w.equals(t - settle_gt), [n], [w])))
    res = combine(prop, "z3 induction over hold periods and pulses", parts,
                  [f"a new pulse starts at least {settle_gt} gt after the last one ended",
                   f"pulses last k * {step_gt} gt" + (f" plus at most {late}" if late else "")])
    res.stats = {"min_gap_gt": settle_gt}
    res.wall_time_s = time.perf_counter() - t0
    return res
