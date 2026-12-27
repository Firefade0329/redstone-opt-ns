"""What a task file asks for, in the forms the search and the checkers need.

A ``Task`` wraps a ``CircuitSpec`` and knows how to turn it into stimuli with expected outputs, how to check a
finished layout over all input sequences and update orders, how to turn a failure into a new stimulus, and
how to obtain a proof. Four kinds of behaviour are recognised:

* truth tables;
* pulse machines: every transition is one pulse on one input (T flip-flop, counters);
* analog latches: a transition ``* -> level`` per level, with the level as static data input;
* integrators: transitions ``* -> +k`` / ``* -> -k`` whose pulses last ``k`` periods.

A carry link ``Q -> CLK`` between toggling slices makes the stack a binary ripple counter; a link between
slices with truth tables makes it a ripple adder. The stack is then checked as well as the slice.
"""
from __future__ import annotations

import random
import time
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import product
from math import prod
from typing import Any

from ..core.circuit import Circuit
from ..core.spec import CircuitSpec, PortSpec
from ..core.types import TIMED, BlockType, Coord
from ..lattice.quotient import ABPair, Lattice, isolation_check
from ..lattice.stacking import PAIRS, axis, copy_at, period
from ..lattice.stacking import step as stack_step
from ..physics.rules import placement_problems
from ..physics.simulator import StaticRedstoneSimulator, tile
from ..solver.anneal import Found, InPort, OutPort, Run, Segment
from ..solver.place_route import Netlist
from ..verifier import RippleChain, explicit, prove_combinational, prove_integrator, prove_latch, prove_pulse_machine
from ..verifier.explicit import CheckResult, Environment, Move, TraceStep
from ..verifier.z3_closure import PulseEdge
from ..verifier.z3_equiv import ProofResult, listed
from ..verifier.access import backflow, port_access
from ..verifier.ends import end_effects
from .dsl import mismatches, netlist_simulator

Levels = Mapping[str, int]
Tiling = Mapping[str, Any]
NO_TILING: Tiling = {"kind": "none"}
MAX_STATES = 400_000
#: truth tables: inputs keep still for at least this many gt, because constant faster switching burns torches out
QUIET = 8


# ------------------------------------------------------------------------------------------------
# geometry
# ------------------------------------------------------------------------------------------------
def trimmed(f: Found) -> tuple[Coord, Coord]:
    return f.circuit.bounding_box()


def copies(f: Found, dims: Coord, tiling: Tiling) -> Lattice | ABPair | None:
    """The stacking as the lattice module understands it. ``dims`` is the box the layout was searched in,
    because mirrored and turned copies stay inside that box."""
    if tiling["kind"] == "none":
        return None
    lattice = Lattice([period(tiling)])
    if tiling["kind"] == "shift":
        return lattice
    odd = copy_at(dims, tiling, 1)
    return ABPair(f.circuit, odd.circuit(f.circuit), odd, lattice)


def stack_volume(f: Found, dims: Coord, tiling: Tiling) -> int:
    """Voxels per module in an endless stack: pitch times the bounding cross-section."""
    c = copies(f, dims, tiling)
    if c is None:
        lo, hi = trimmed(f)
        return (hi[0] - lo[0] + 1) * (hi[1] - lo[1] + 1) * (hi[2] - lo[2] + 1)
    return int(round(c.stack_volume() if isinstance(c, ABPair) else c.stack_volume(f.circuit)))


# ------------------------------------------------------------------------------------------------
# tasks
# ------------------------------------------------------------------------------------------------
@dataclass
class Verdict:
    ok: bool
    reason: str
    result: CheckResult | None = None
    #: stimulus that shows the failure, ready to be added to the search
    counterexample: Run | None = None
    #: proven bound: gt from an input change (or the start of the shortest pulse) until the outputs are final
    latency_gt: int = 0
    #: settle time (after the last input change) that the check has proven
    settle_gt: int = 0
    #: linked stacks: offset from a slice to the one it drives
    next_slice: Coord | None = None


@dataclass
class Task:
    spec: CircuitSpec
    analog_out: bool = False
    link: tuple[str, str] | None = field(init=False, default=None)

    @staticmethod
    def of(spec: CircuitSpec) -> "Task":
        if len(spec.lattice.basis) > 1 or len(spec.lattice.carry_links) > 1:
            raise ValueError("the search supports stacking along one axis with at most one carry link")
        if any(max(b[:2]) <= 0 or b[0] and b[1] or b[2] for b in spec.lattice.basis):
            raise ValueError("stacks grow along x or y; turn the module so that its basis reads [pitch, 0, 0]")
        if spec.fsm is None:
            return TruthTask(spec)
        tr = spec.fsm.transitions
        if any(t.static_inputs for t in tr):
            return LatchTask(spec)
        if any(t.to_state[:1] in "+-" for t in tr):
            return IntegratorTask(spec)
        return PulseTask(spec)

    def __post_init__(self) -> None:
        links = self.spec.lattice.carry_links
        if links:
            self.link = (links[0]["from"], links[0]["to"])
        self.setup()

    def setup(self) -> None: ...

    # -- ports --------------------------------------------------------------------------------------------
    @property
    def ins(self) -> list[str]:
        return [p.name for p in self.spec.ports.inputs]

    @property
    def outs(self) -> list[str]:
        return [p.name for p in self.spec.ports.outputs]

    @property
    def modes(self) -> dict[str, str]:
        return {p.name: "level" if p.domain == "analog_15" else self.binary_mode for p in self.spec.ports.outputs}

    binary_mode = "bool"
    #: how often each kind of part is tried (no annotation: a dataclass field would hide the subclasses' values)
    kinds = None
    max_loss = 2
    #: networks without and with redstone blocks as constant levels
    consts = (False, True)

    def port_cells(self, box: Coord, tiling: Tiling, as_input: bool) -> list[Coord]:
        """Faces that stay reachable: all four sides of a free-standing module or a tower, the two z faces in a stack
        along x. Two rows of mirrored copies hide the inner z face from each other, so there it is the outer one or
        the top."""
        x, y, z = box
        sides, dz = {0, z - 1}, tiling.get("dz", 0)
        around = tiling["kind"] == "none" or axis(tiling) == 1
        rows = tiling["kind"] in PAIRS and dz != 0
        if rows:
            sides = {0 if dz > 0 else z - 1}
        return [(a, b, c) for a in range(x) for b in range(1 if as_input else 0, y) for c in range(z)
                if c in sides or (rows and b == y - 1) or (around and not rows and a in (0, x - 1))]

    def in_ports(self, box: Coord, tiling: Tiling) -> list[InPort]:
        linked = self.link[1] if self.link and tiling["kind"] != "none" else None
        cells = self.port_cells(box, tiling, True)
        return [InPort(p.name, None if p.name == linked else cells, p.domain == "analog_15",
                       "" if p.name == linked or p.domain == "analog_15" else "weak", p.behind_diode)
                for p in self.spec.ports.inputs]

    def out_ports(self, box: Coord, tiling: Tiling) -> list[OutPort]:
        linked = self.link[0] if self.link and tiling["kind"] != "none" else None
        return [OutPort(p.name, self.modes[p.name], None if p.name == linked else self.port_cells(box, tiling, False),
                        analog=p.domain == "analog_15") for p in self.spec.ports.outputs]

    # -- behaviour ----------------------------------------------------------------------------------------
    @property
    def idle(self) -> dict[str, int]:
        hold = self.spec.fsm.hold_inputs if self.spec.fsm else {}
        return {n: hold.get(n, 0) for n in self.ins}

    settle = 20

    def runs(self, seed: int = 0) -> list[Run]:
        """First, deliberately short set of stimuli; counterexamples are added later."""
        raise NotImplementedError

    def expect(self, segments: Sequence[tuple[Levels, int]], first: Levels) -> list[dict[str, int]]:
        """Wanted outputs at the end of each stretch of constant inputs ({} = anything). ``first`` are the
        outputs after power-up."""
        raise NotImplementedError

    def env(self, settle: int) -> Environment:
        raise NotImplementedError

    def prove(self, f: Found, settle: int, timeout_s: float = 60.0) -> ProofResult:
        """Independent proof with Z3."""
        raise NotImplementedError

    def bounds(self) -> list[str]:
        """Facts about every solution, for the log and for prompts."""
        return []

    def run_from(self, segments: Sequence[tuple[Levels, int]], first: Levels) -> Run:
        want = self.expect(segments, first)
        return Run(self.idle, [Segment(dict(x), gt, w) for (x, gt), w in zip(segments, want)], 60)

    #: inputs to play once after power-up (levels, gt), for loops that keep stray signals from being placed
    reset: Sequence[tuple[Levels, int]] = ()

    # -- checking -----------------------------------------------------------------------------------------
    def explore(self, sim: StaticRedstoneSimulator, settle: int) -> CheckResult:
        """Exhaustive check of a layout or a bare network with outputs final after ``settle`` gt."""
        starts = None
        if self.reset:
            sim.reset(self.idle)
            for x, gt in self.reset:
                for _ in range(gt):
                    sim.step(dict(x))
            if sim.settle(self.idle, max_gt=400) is None:
                return CheckResult("refuted", 0, 0, 0, 0.0, "never settles after the reset")
            starts = [explicit.state_of(sim)]
        return explicit.check(sim, (), (), self.env(settle), max_states=MAX_STATES, starts=starts)

    def rehearse(self, simulator: Callable[[str, int], StaticRedstoneSimulator], rounds: int) -> CheckResult | None:
        """Play the plain stimuli first: most wrong circuits fail here, which is far cheaper than a search
        through all their states."""
        for k in range(rounds):
            sim = simulator("random" if k else "fifo", k)
            for run in self.runs(seed=k):
                if not (bad := mismatches(sim, [run], self.modes)):
                    continue
                last, why = bad[0]
                sim.reset(dict(run.init))
                for _ in range(run.settle_gt):
                    sim.step(dict(run.init))
                trace = [TraceStep(0, dict(run.init), [], (), sim.outputs())]
                for s in run.segments[:last + 1]:
                    for _ in range(s.gt):
                        sim.step(dict(s.levels))
                        trace.append(TraceStep(len(trace), dict(s.levels), [], (), sim.outputs()))
                return CheckResult("refuted", 0, 0, 0, 0.0, why, trace)
        return None

    def explore_fastest(self, simulator: Callable[[str, int], StaticRedstoneSimulator], rounds: int = 3
                        ) -> tuple[CheckResult, int, int]:
        """(result, latency, settle time) with the shortest settle time that holds for every update order."""
        if r := self.rehearse(simulator, rounds):
            return r, 0, 0
        latency, settle = self.measure(simulator, rounds)
        if settle > self.settle:
            r = self.explore(simulator("fifo", 0), self.settle)
            return replace(r, status="refuted", reason=r.reason or "too slow"), latency, settle
        r = self.explore(simulator("fifo", 0), settle)
        while r.status == "refuted" and r.trace and settle < self.settle:
            settle += 1                                    # an unlucky update order is slower than those simulated
            r = self.explore(simulator("fifo", 0), settle)
        return r, max(latency, self.shortest + settle), settle

    def sound(self, net: Netlist, rounds: int = 1) -> tuple[bool, Run | None]:
        """Does a bare network behave for all input sequences and update orders? If not, a stimulus that shows it."""
        r, _, _ = self.explore_fastest(lambda order, seed: netlist_simulator(net, order, seed), rounds)
        return r.ok, None if r.ok else self.from_trace(r)

    def measure(self, simulator: Callable[[str, int], StaticRedstoneSimulator], rounds: int = 3) -> tuple[int, int]:
        """(latency, settle time) seen in simulation: gt until the outputs stop changing, counted from an input
        change or the start of the shortest pulse, and from the end of any pulse. ``simulator(order, seed)``
        builds the simulator, so that networks without a layout can be measured in the same way."""
        latency = settle = 0
        for k in range(rounds):
            sim = simulator("random" if k else "fifo", k)
            for run in self.runs(seed=k):
                sim.reset(dict(run.init))
                for _ in range(run.settle_gt):
                    sim.step(dict(run.init))
                got, t, changed, since, before = sim.outputs(), 0, 0, 0, dict(run.init)
                stretches = [(dict(s.levels), s.gt) for s in run.segments]
                for i, (x, gt) in enumerate(stretches):
                    rest = self.resting(x)
                    if not rest or self.resting(before):
                        since = t
                    edge = t
                    for _ in range(gt):
                        sim.step(x)
                        now = sim.outputs()
                        if self.seen(now) != self.seen(got):
                            changed = t
                        got, t = now, t + 1
                    if rest and changed >= since and i:
                        settle = max(settle, changed - edge)
                        if self.resting(before) or stretches[i - 1][1] == self.shortest:
                            latency = max(latency, changed - since)
                    before = x
        return max(latency, self.shortest + settle), settle

    #: shortest pulse in the task (0: inputs change level and stay)
    shortest = 0

    def resting(self, x: Levels) -> bool:
        """No pulse is active, so the outputs are being looked at."""
        return True

    def seen(self, out: Levels) -> tuple:
        return tuple(v if self.modes[k] == "level" else v > 0 for k, v in out.items())

    def verify(self, f: Found, dims: Coord, tiling: Tiling = NO_TILING) -> Verdict:
        """Exhaustive check of the module, no signals flowing out through its inputs, isolation from its neighbours in
        the middle and at the ends of a stack, the linked stack, and whether every port can still be wired up."""
        if bad := placement_problems(f.circuit):            # e.g. a torch that hangs on the next copy
            return Verdict(False, f"cannot stand alone: {bad[0][1]} at {bad[0][0]}")
        r, latency, settle = self.explore_fastest(
            lambda order, seed: StaticRedstoneSimulator(f.circuit, f.inputs, f.outputs, order=order, seed=seed))
        if not r.ok:
            return Verdict(False, r.reason, r, self.from_trace(r), latency)
        apart = {p.name for p in self.spec.ports.inputs if p.behind_diode}
        if mixed := sorted(backflow(f.circuit, f.inputs, f.outputs).keys() - apart):
            return Verdict(False, f"other signals flow out through input {', '.join(mixed)}", r, None, latency)
        cell = copies(f, dims, tiling)
        if cell is not None:
            links = [{"from": self.link[0], "to": self.link[1]}] if self.link else []
            module, lattice = (cell, None) if isinstance(cell, ABPair) else (f.circuit, cell)
            iso = isolation_check(module, f.inputs, f.outputs, lattice, carry_links=links)
            if not iso.ok:
                return Verdict(False, "neighbouring copies influence each other", r, None, latency)
            if why := end_effects(f.circuit, f.inputs, f.outputs, dims, tiling):
                return Verdict(False, f"a slice at the end of the stack works differently: {why}", r, None, latency)
            if self.link:
                if tiling["kind"] != "shift":
                    raise ValueError("carry links need a stack by plain translation")
                # the search accepts a link to either neighbour
                steps = [tuple(k * a for a in stack_step(tiling)) for k in (1, -1)]
                whys = [self.check_stack(f, d) for d in steps]
                if all(whys):
                    return Verdict(False, f"the linked stack fails: {max(whys, key=len)}", r, None, latency)
                if shut := self.shut(f, dims, tiling):
                    return Verdict(False, shut, r, None, latency)
                return Verdict(True, str(r), r, None, latency, settle, steps[whys.index("")])
        if shut := self.shut(f, dims, tiling):
            return Verdict(False, shut, r, None, latency)
        return Verdict(True, str(r), r, None, latency, settle)

    def shut(self, f: Found, dims: Coord, tiling: Tiling) -> str:
        """Ports that no wire reaches any more when all neighbours are in place ("" if there are none)."""
        linked = self.link if self.link and tiling["kind"] != "none" else ()
        got = port_access(f.circuit, f.inputs, f.outputs, dims, tiling, linked)
        return "" if got.ok else f"no way found to wire up {', '.join(got.blocked)} once the copies are in place"

    def tidy(self, f: Found, dims: Coord, tiling: Tiling, v: Verdict, seconds: float = 10) -> tuple[Found, Verdict]:
        """Take out every block the circuit works without. The searches leave idle parts behind, and their own
        states can make the proof with Z3 fail."""
        end = time.monotonic() + seconds
        blocks, ports = f.circuit.blocks, {q.coord for q in (*f.inputs, *f.outputs)}
        # parts first, then dust, then what carried them; from the top down
        rank = {**dict.fromkeys(TIMED, 0), BlockType.DUST: 1}
        for c in sorted(blocks.keys() - ports, key=lambda c: (rank.get(blocks[c].block_type, 2), -c[1], c)):
            if time.monotonic() > end:
                break
            g = replace(f, circuit=f.circuit.model_copy(
                update={"blocks": {q: b for q, b in f.circuit.blocks.items() if q != c}}))
            if (w := self.verify(g, dims, tiling)).ok and w.latency_gt <= v.latency_gt:
                f, v = g, w
        return f, v

    def from_trace(self, r: CheckResult) -> Run | None:
        if not r.trace:
            return None
        segs: list[tuple[dict[str, int], int]] = []
        for s in r.trace:
            if segs and segs[-1][0] == s.inputs:
                segs[-1] = (segs[-1][0], segs[-1][1] + 1)
            else:
                segs.append((dict(s.inputs), 1))
        segs[-1] = (segs[-1][0], max(segs[-1][1], self.settle + 2))
        if not self.resting(segs[-1][0]):
            segs.append((self.idle, self.settle + 2))
        return self.run_from(segs, r.trace[0].outputs)

    # -- linked stacks ------------------------------------------------------------------------------------
    def stack(self, f: Found, step: Coord, n: int) -> tuple[Circuit, list[PortSpec], list[PortSpec]]:
        """``n`` linked copies, each ``step`` further and driven by the one before. Ports are renamed
        ``A0, A1, ..``; the linked input exists only on copy 0."""
        off = [tuple(k * a for a in step) for k in range(n)]
        world = tile(f.circuit, {str(k): o for k, o in enumerate(off)})
        move = lambda p, k: p.model_copy(update={"name": f"{p.name}{k}",  # noqa: E731
                                                 "coord": tuple(a + b for a, b in zip(p.coord, off[k]))})
        ins = [move(p, k) for k in range(n) for p in f.inputs if k == 0 or p.name != self.link[1]]
        return world, ins, [move(p, k) for k in range(n) for p in f.outputs]

    def row(self, f: Found, dims: Coord, tiling: Tiling, next_slice: Coord | None = None, n: int = 4
            ) -> tuple[Circuit, list[PortSpec], list[PortSpec]]:
        """The first ``n`` copies of a stack, linked ones driving each other. Ports are named as in ``stack``."""
        cell = copies(f, dims, tiling)
        if cell is None:
            raise ValueError("a free-standing module has no stack")
        if self.link:
            return self.stack(f, next_slice, n)
        world, ins, outs = Circuit(name=f"{f.circuit.name}_x{n}"), [], []
        for k in range(n):
            c, ports = f.circuit, (f.inputs, f.outputs)
            if isinstance(cell, ABPair):
                step = tuple(k // 2 * a for a in cell.lattice.basis[0])
                if k % 2:
                    c, ports = cell.b, tuple(map(cell.ports_b, ports))
            else:
                step = tuple(k * a for a in cell.basis[0])
            world = world.merge(c.translate(step))
            for have, more in zip((ins, outs), ports):
                have += [p.model_copy(update={"name": f"{p.name}{k}",
                                              "coord": tuple(a + b for a, b in zip(p.coord, step))}) for p in more]
        return world, ins, outs

    def check_stack(self, f: Found, step: Coord) -> str:
        raise ValueError("this kind of task does not support carry links")

    def stack_does(self, f: Found, step: Coord) -> str:
        """What a stack does that the task leaves open, for the summary."""
        return ""


# ------------------------------------------------------------------------------------------------
class TruthTask(Task):
    def setup(self) -> None:
        self.rows = [(tuple(r.inputs[n] for n in self.ins), dict(r.outputs)) for r in self.spec.truth_table]
        self.table = dict(self.rows)
        self.settle = min((r.max_settle_gt or self.spec.max_ticks) for r in self.spec.truth_table)   # strictest row
        self.analog_out = "level" in self.modes.values()
        #: input vectors that are not in the table never occur (e.g. two rails that are always opposite)
        self.partial = len(self.rows) < prod(len({x[i] for x, _ in self.rows}) for i in range(len(self.ins)))
        if self.partial and self.link:
            raise ValueError("linked slices need a truth table with every combination of the input levels it uses")

    def runs(self, seed: int = 0) -> list[Run]:
        """Every row at least twice, in random order: far fewer than all switches between rows."""
        rng = random.Random(seed)
        walk = [x for x, _ in self.rows] * 2
        rng.shuffle(walk)
        walk = [x for i, x in enumerate(walk) if i == 0 or x != walk[i - 1]]
        return [self.run_from([(dict(zip(self.ins, x)), self.settle + 4) for x in walk], {})]

    def expect(self, segments, first):
        return [dict(self.table[tuple(x[n] for n in self.ins)]) if gt >= self.settle else {} for x, gt in segments]

    def _want(self, *x: int) -> dict[str, Any]:
        return {k: v if self.modes[k] == "level" else explicit.is_on if v else explicit.is_off
                for k, v in self.table[x].items()}

    def env(self, settle: int) -> Environment:
        rows = [x for x, _ in self.rows]
        values = [sorted({x[i] for x in rows}) for i in range(len(self.ins))]
        return explicit.function_env(self.ins, values, self._want, settle, hold=max(self.settle, settle, QUIET),
                                     only=rows if self.partial else None)

    def prove(self, f, settle, timeout_s=60.0):
        """The proof also demands that every part has come to rest, which can take longer than the outputs
        need, so the time it covers may exceed ``settle`` but never the limit of the task."""
        for gt in range(settle + settle % 2, max(settle, self.settle) + 2, 2):
            for steady in ("fixpoint", "reachable"):
                r = prove_combinational(f.circuit, f.inputs, f.outputs, self.spec.truth_table, gt, steady,
                                        legal=listed(self.spec.truth_table) if self.partial else None,
                                        timeout_s=timeout_s)
                if r.ok:
                    return r
            if "still switching" not in r.reason:
                break
        return r

    def bounds(self) -> list[str]:
        from ..solver.cutting_planes import latency_lower_bound, min_torches
        from ..solver.cpsat_physics import SteadyCase
        cases = [SteadyCase(dict(r.inputs), dict(r.outputs), 1) for r in self.spec.truth_table]
        rt, why = latency_lower_bound(cases)
        return [f"latency >= {2 * rt} gt for circuits of any size: {why}",
                f"without comparators at least {min_torches(cases, limit=5, time_limit=2)} torches"]

    def check_stack(self, f: Found, step: Coord) -> str:
        """Two linked slices over all inputs and update orders, random inputs on four slices, and the strength of the
        carry in a chain of any length. How many slices are safe from torch burn-out is a matter for ``stack_does``."""
        cout, cin = self.link

        def ripple(x: Mapping[str, int], n: int) -> dict[str, int]:
            carry, out = x[f"{cin}0"], {}
            for k in range(n):
                row = self.table[tuple(carry if p == cin else x[f"{p}{k}"] for p in self.ins)]
                out |= {f"{q}{k}": v for q, v in row.items()}
                carry = 15 if row[cout] else 0
            return out

        world, ins, outs = self.stack(f, step, 2)
        names = [p.name for p in ins]
        want = lambda *x: {k: explicit.is_on if v else explicit.is_off  # noqa: E731
                           for k, v in ripple(dict(zip(names, x)), 2).items()}
        env = explicit.function_env(names, [(0, 15)] * len(names), want, 2 * self.settle)
        r = explicit.check(world, ins, outs, env, max_states=MAX_STATES)
        if not r.ok:
            return f"2 slices: {r.reason or r.status}"
        if fades := self._carry_fades(world, ins, outs, step, ripple):
            return fades
        world, ins, outs = self.stack(f, step, 4)
        rng = random.Random(1)
        sim = StaticRedstoneSimulator(world, ins, outs, order="random", seed=1)
        for _ in range(60):
            x = {p.name: rng.choice((0, 15)) for p in ins}
            for _ in range(5 * self.settle):
                sim.step(x)
            got = sim.outputs()
            for k, v in ripple(x, 4).items():
                if (got[k] > 0) != (v > 0):
                    return f"4 slices: {k} is {got[k]} for {x}"
            if sim.state.burned:
                return f"4 slices: a torch burns out for {x}"
        return ""

    def stack_does(self, f: Found, step: Coord) -> str:
        r = RippleChain(f.circuit, f.inputs, f.outputs, self.link, step, self.settle).limit()
        levels = ", ".join(f"{k} at least {v}" for k, v in self._weakest(f, step).items())
        return f"up to {r.safe} slices cannot burn out a torch, whatever the inputs and the update order (proved); " \
               f"signal strength where an output is on: {levels}"

    def _weakest(self, f: Found, step: Coord, slices: int = 3) -> dict[str, int]:
        """The lowest strength of every output that is on, over all inputs of a few slices."""
        world, ins, outs = self.stack(f, step, slices)
        sim = StaticRedstoneSimulator(world, ins, [p.model_copy(update={"domain": "analog_15"}) for p in outs])
        low = dict.fromkeys(self.outs, 15)
        for x in product((0, 15), repeat=len(ins)):
            vec = dict(zip([p.name for p in ins], x))
            sim.reset(vec)
            sim.settle(vec)
            for k, v in sim.outputs().items():
                name = k.rstrip("0123456789")
                low[name] = min(low[name], v or 15)
        return low

    def _carry_fades(self, two: Circuit, ins: Sequence[PortSpec], outs: Sequence[PortSpec], step: Coord,
                     ripple: Callable[[Mapping[str, int], int], dict[str, int]]) -> str:
        """Every strength that the carry can have after any number of slices has to work as well as a fresh one."""
        cin = next(p for p in ins if p.name == f"{self.link[1]}0")
        inlet = tuple(a + b for a, b in zip(cin.coord, step))
        if two.get(inlet).block_type is not BlockType.DUST:
            return "the linked input is not on dust"
        sim = StaticRedstoneSimulator(two, [p.model_copy(update={"domain": "analog_15"}) if p is cin else p for p in ins],
                                      [*outs, PortSpec(name="inlet", coord=inlet, domain="analog_15")])
        others, seen, todo = [p.name for p in ins if p is not cin], {15}, [15]
        while todo:
            level = todo.pop()
            for x in product((0, 15), repeat=len(others)):
                vec = {**dict(zip(others, x)), cin.name: level}
                sim.reset(vec)
                sim.settle(vec)
                got, want = sim.outputs(), ripple({**vec, cin.name: 15}, 2)
                if wrong := [k for k, v in want.items() if (got[k] > 0) != (v > 0)]:
                    return f"a carry of strength {level} is too weak: {wrong[0]} is {got[wrong[0]]} for {vec}"
                if want[f"{self.link[0]}0"] and got["inlet"] not in seen:
                    seen.add(got["inlet"])
                    todo.append(got["inlet"])
        return ""


# ------------------------------------------------------------------------------------------------
def machine_env(ports: Sequence[str], idle: Sequence[int], outputs: Sequence[Mapping[str, Any]],
                edges: Mapping[tuple[int, int], tuple[int, int, int, int]], gap: int, settle: int) -> Environment:
    """``edges[state, port index] = (next state, shortest, longest pulse, level)``."""
    cap = max(gap, settle)
    req = [tuple(sorted(o.items(), key=lambda kv: kv[0])) for o in outputs]
    low = tuple(idle)

    def start(out: Levels) -> Hashable:
        for q, r in enumerate(req):
            if all(want(out[k]) if callable(want) else out[k] == want for k, want in r):
                return ("low", cap, q)
        raise ValueError(f"power-up output {dict(out)} matches no state")

    def moves(e):
        phase, t, q = e
        if phase == "low":
            yield Move(("low", min(t + 1, cap), q), low, req[q] if t >= settle else ())
            if t >= gap:
                for (state, port), (_, _, _, level) in edges.items():
                    if state == q:
                        yield Move((port, 1, q), tuple(level if i == port else v for i, v in enumerate(low)))
        else:
            to, lo, hi, level = edges[q, phase]
            if t < hi:
                yield Move((phase, t + 1, q), tuple(level if i == phase else v for i, v in enumerate(low)))
            if t >= lo:
                yield Move(("low", 1, to), low)

    return Environment(tuple(ports), low, start, moves, f"{len(outputs)}-state machine, gap >= {gap} gt")


class PulseTask(Task):
    """States change by single pulses. The search looks at changes of the outputs only, starting from the first
    state, so machines that power up in another state may be missed but are never accepted wrongly."""

    binary_mode = "toggle"
    kinds = {"TORCH": 3.0, "REPEATER": 3.0, "COMP_CMP": 0.7, "COMP_SUB": 2.0}

    def setup(self) -> None:
        fsm = self.spec.fsm
        self.states = list(fsm.states)
        self.want = [dict(fsm.outputs[s]) for s in self.states]
        self.edges: dict[tuple[int, int], tuple[int, int, int, int]] = {}
        self.widths: list[int] = []
        for t in fsm.transitions:
            if len(t.input_waveforms) != 1:
                raise ValueError("a pulse machine needs exactly one pulse per transition")
            w = t.input_waveforms[0]
            for s in ([t.from_state] if t.from_state != "*" else self.states):
                key, to = (self.states.index(s), self.ins.index(w.port)), self.states.index(t.to_state)
                old = self.edges.get(key, (to, w.pulse_widths_gt[0], 0, w.high_value))
                if (old[0], old[3]) != (to, w.high_value):
                    raise ValueError(f"two transitions leave {s} on {w.port}; pulses cannot be told apart by length")
                self.edges[key] = (to, min(old[1], *w.pulse_widths_gt), max(old[2], *w.pulse_widths_gt), w.high_value)
            self.widths = sorted({*self.widths, *w.pulse_widths_gt})
        self.settle = min(w.max_settle_gt for t in fsm.transitions for w in t.input_waveforms)       # the strictest
        self.shortest = self.widths[0]
        if self.link and len(self.states) != 2:
            raise ValueError("carry links between pulse machines need two-state (toggling) slices")

    def resting(self, x):
        return all(x[n] == v for n, v in self.idle.items())

    def runs(self, seed=0):
        """Each listed pulse width twice, in random order, from states chosen by a random walk."""
        rng = random.Random(seed)
        widths = self.widths * 2
        rng.shuffle(widths)
        q, segs = 0, [(self.idle, 20)]
        for w in (widths + widths[:1]) * max(1, len(self.states) // 2):
            port = rng.choice([p for s, p in self.edges if s == q])
            to, lo, hi, level = self.edges[q, port]
            segs += [({**self.idle, self.ins[port]: level}, max(lo, min(hi, w))), (self.idle, self.settle + 10)]
            q = to
        return [self.run_from(segs, self.want[0])]

    def expect(self, segments, first):
        q0 = next((i for i, o in enumerate(self.want) if all((first[k] > 0) == (v > 0) for k, v in o.items())), 0)
        q, out = q0, []
        for x, gt in segments:
            active = [i for i, n in enumerate(self.ins) if x[n] != self.idle[n]]
            if active:
                q = self.edges[q, active[0]][0]
                out.append({})
            else:                                          # flips relative to the state after power-up
                out.append({k: 15 * ((v > 0) != (self.want[q0][k] > 0)) for k, v in self.want[q].items()}
                           if gt >= self.settle else {})
        return out

    def env(self, settle):
        want = [{k: explicit.is_on if v else explicit.is_off for k, v in o.items()} for o in self.want]
        return machine_env(self.ins, list(self.idle.values()), want, self.edges, self.settle, settle)

    def prove(self, f, settle, timeout_s=60.0):
        edges = [PulseEdge(q, to, self.ins[p], (lo, hi), level) for (q, p), (to, lo, hi, level) in self.edges.items()]
        return prove_pulse_machine(f.circuit, f.inputs, f.outputs, self.want, edges, self.settle, self.idle,
                                   timeout_s=timeout_s)

    def bounds(self):
        return [f"{len(self.states)} states need a feedback loop or a lockable repeater"]

    def check_stack(self, f: Found, step: Coord) -> str:
        """Three linked slices must count modulo 8, up or down, for all pulse widths and update orders. A slice
        that toggles late passes long pulses on, so the time between pulses grows with the stack."""
        n = 3
        world, ins, outs = self.stack(f, step, n)
        out = self.outs[0]
        world_in = [p.name for p in ins]
        bits = [{f"{out}{k}": explicit.is_on if s >> k & 1 else explicit.is_off for k in range(n)}
                for s in range(2 ** n)]
        lo, hi = min(e[1] for e in self.edges.values()), max(e[2] for e in self.edges.values())
        level = next(iter(self.edges.values()))[3]
        clk = next(p for p in ins if p.name == f"{self.link[1]}0").coord
        at = [tuple(a + k * b for a, b in zip(clk, step)) for k in (1, 2)]
        if any(world.get(v).block_type is not BlockType.DUST for v in at):
            return "the linked input is not on dust"
        sim = StaticRedstoneSimulator(world, ins, [PortSpec(name=str(v), coord=v, domain="analog_15") for v in at])
        most = [0, 0]
        for x in ([0] * n * self.settle + [level] * lo) * 4 + [0]:
            sim.step({world_in[0]: x})
            most = [max(a, b) for a, b in zip(most, sim.outputs().values())]
        if most[1] < most[0]:                              # a chain that does not fade here never does
            return f"the signal fades along the stack: {most[0]}, then {most[1]}"
        why = ""
        for count in (1, -1):
            edges = {(s, 0): ((s + count) % 2 ** n, lo, hi, level) for s in range(2 ** n)}
            env = machine_env(world_in, [0], bits, edges, n * self.settle, n * self.settle)
            r = explicit.check(world, ins, outs, env, max_states=MAX_STATES)
            if r.ok:
                return ""
            why = r.reason or r.status
        return why


    def stack_does(self, f: Found, step: Coord) -> str:
        world, ins, outs = self.stack(f, step, 3)
        sim = StaticRedstoneSimulator(world, ins, outs)
        sim.settle({ins[0].name: 0})
        number = lambda: sum((v > 0) << int(k[-1]) for k, v in sim.outputs().items())  # noqa: E731
        first = number()
        for x in [15] * self.shortest + [0] * 3 * self.settle:
            sim.step({ins[0].name: x})
        return "counts up" if (number() - first) % 8 == 1 else "counts down"


# ------------------------------------------------------------------------------------------------
class LatchTask(Task):
    kinds = {"TORCH": 1.0, "REPEATER": 1.0, "COMP_CMP": 2.0, "COMP_SUB": 3.0}
    max_loss = 1

    def setup(self) -> None:
        tr = self.spec.fsm.transitions
        if any(t.from_state != "*" or len(t.input_waveforms) != 1 or len(t.static_inputs or {}) != 1 for t in tr):
            raise ValueError("a latch needs transitions '* -> level' with one data input and one enable pulse")
        w = tr[0].input_waveforms[0]
        (self.data, _), = tr[0].static_inputs.items()
        self.enable, self.out, self.on, self.off = w.port, self.outs[0], w.high_value, w.low_value
        self.levels = sorted(t.static_inputs[self.data] for t in tr)
        for t in tr:
            if self.spec.fsm.outputs[t.to_state][self.out] != t.static_inputs[self.data]:
                raise ValueError("a latch must show the level it was given")
        pulses = [t.input_waveforms[0] for t in tr]
        if any((p.port, p.high_value, p.low_value) != (w.port, w.high_value, w.low_value) for p in pulses):
            raise ValueError("a latch has one enable input")
        self.widths = sorted({x for p in pulses for x in p.pulse_widths_gt})
        self.settle = min(p.max_settle_gt for p in pulses)                                      # the strictest
        self.shortest, self.analog_out = self.widths[0], self.modes[self.out] == "level"

    def resting(self, x):
        return x[self.enable] == self.off

    @property
    def idle(self):
        return {self.data: self.levels[0], self.enable: self.off}

    def runs(self, seed=0):
        """Store every level once; the data input moves to a random level before and after each write."""
        rng = random.Random(seed)
        order = list(self.levels)
        rng.shuffle(order)
        g, segs = self.settle + 4, [(self.idle, 10)]
        for i, d in enumerate([self.levels[0], *order]):
            hold = {self.data: d, self.enable: self.off}
            segs += [(hold, g), ({**hold, self.enable: self.on}, self.widths[i % len(self.widths)]), (hold, g),
                     ({**hold, self.data: rng.choice(self.levels)}, g)]
        return [self.run_from(segs, {})]

    def expect(self, segments, first):
        q, out = first.get(self.out), []
        for x, gt in segments:
            if not self.resting(x):
                q = x[self.data]
            out.append({self.out: q} if self.resting(x) and q is not None and gt >= self.settle else {})
        return out

    def env(self, settle):
        return explicit.latch_env(self.data, self.enable, self.out, self.levels, (self.widths[0], self.widths[-1]),
                                  self.settle, min(4, self.settle), settle, self.on, self.off)

    def prove(self, f, settle, timeout_s=60.0):
        return prove_latch(f.circuit, f.inputs, f.outputs, self.data, self.enable, self.out,
                           (self.widths[0], self.widths[-1]), self.settle, self.on, self.off, self.levels,
                           timeout_s=timeout_s)

    def bounds(self):
        return [f"{len(self.levels)} levels need at least one loop of comparators without net dust loss"]


# ------------------------------------------------------------------------------------------------
class IntegratorTask(Task):
    kinds = {"TORCH": 1.0, "REPEATER": 1.0, "COMP_CMP": 1.0, "COMP_SUB": 4.0}
    max_loss, consts = 1, (True,)

    def setup(self) -> None:
        self.both, steps = False, {}
        for t in self.spec.fsm.transitions:
            if len(t.input_waveforms) == 2:
                self.both = True
                continue
            w = t.input_waveforms[0]
            steps.setdefault((t.to_state[0], w.port), []).append((int(t.to_state[1:]), w))
        up = [v for (s, _), v in steps.items() if s == "+"][0]
        down = [v for (s, _), v in steps.items() if s == "-"][0]
        self.up, self.down, self.out = up[0][1].port, down[0][1].port, self.outs[0]
        periods = {x / k for v in (up, down) for k, w in v for x in w.pulse_widths_gt}
        if len(periods) != 1 or not next(iter(periods)).is_integer():
            raise ValueError("every pulse of an integrator must last k times the same period")
        self.step = int(next(iter(periods)))
        self.settle = min(w.max_settle_gt for t in self.spec.fsm.transitions for w in t.input_waveforms)
        self.shortest, self.analog_out = self.step, True
        self.reset = [({self.up: 0, self.down: 15}, 25 * self.step)]

    def resting(self, x):
        return not (x[self.up] or x[self.down])

    def runs(self, seed=0):
        rng, segs, g = random.Random(seed), [(self.idle, 20)], self.settle + 4
        for up, k in [(1, 16), (0, 1), (0, 3), (1, 2), (0, 16), (1, 1), (1, 1), (1, 4), (0, 2)] + \
                [(rng.randrange(2), rng.choice((1, 1, 2, 3, 5))) for _ in range(6)]:
            segs += [({self.up: 15 * up, self.down: 15 - 15 * up}, k * self.step), (self.idle, g)]
            if self.both and rng.random() < .3:
                segs += [({self.up: 15, self.down: 15}, k * self.step), (self.idle, g)]
        return [self.run_from(segs, {})]

    def expect(self, segments, first):
        q, out = first.get(self.out), []
        for x, gt in segments:
            k = gt // self.step * ((x[self.up] > 0) - (x[self.down] > 0))
            if q is not None or abs(k) > 15:
                q = max(0, min(15, (q or 0) + k))
            out.append({self.out: q} if self.resting(x) and q is not None and gt >= self.settle else {})
        return out

    def env(self, settle):
        return explicit.integrator_env(self.up, self.down, self.out, self.step, max(settle, self.settle), self.both)

    def bounds(self):
        return ["16 levels need at least one loop of comparators without net dust loss"]

    def prove(self, f, settle, timeout_s=60.0):
        return prove_integrator(f.circuit, f.inputs, f.outputs, self.up, self.down, self.out, self.step, self.settle,
                                both=self.both, timeout_s=timeout_s, prepare=self.reset)


def part_count(c: Circuit) -> int:
    """Torches, repeaters and comparators."""
    return sum(b.block_type in TIMED for b in c.blocks.values())
