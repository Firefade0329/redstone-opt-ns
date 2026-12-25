"""Symbolic execution of a fixed circuit and Z3 proofs for combinational behaviour.

One symbolic step is one game tick with the same (output, countdown) semantics as
``simulator.py``. Within a gt the game runs due ticks one by one, so parts can see half-updated
inputs. Instead of enumerating orders, every step also produces *race conditions*: formulas that
are true if some part could behave differently depending on the order. A proof demands that they
are all false, and then its result holds for every update order, every world position and every
moment at which an input arrives inside the gt.

The race conditions are safe but not exact: they look at the smallest and largest value every
input can take during the gt. Where they fail, a second attempt (``SymCircuit.any_order``) follows the
circuit through every order at once: fresh variables say what each part sees of the others. This is
slower and covers a few impossible orders too, so a circuit may still end up as "unknown", never as wrongly
proven. ``explicit.check`` decides such cases exactly.
"""
from __future__ import annotations

import itertools
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import z3

from ..core.circuit import Circuit
from ..core.spec import PhysicsConfig, PortSpec, TruthTableRow
from ..physics.simulator import StaticRedstoneSimulator
from .explicit import CMP, REPEATER, SUB, TORCH, CState, FlatNet, FlatReads, flatten, load_state

Bool = Any                                # Python bool or z3.BoolRef
Level = Any                               # int 0..15 or 4-bit z3.BitVecRef


# ------------------------------------------------------------------------------------------------
# expressions that collapse to plain Python values whenever possible
# ------------------------------------------------------------------------------------------------
def b_not(a: Bool) -> Bool:
    return (not a) if isinstance(a, bool) else z3.Not(a)


def b_and(*xs: Bool) -> Bool:
    ys = []
    for x in xs:
        if x is False:
            return False
        if x is not True:
            ys.append(x)
    return True if not ys else ys[0] if len(ys) == 1 else z3.And(ys)


def b_or(*xs: Bool) -> Bool:
    ys = []
    for x in xs:
        if x is True:
            return True
        if x is not False:
            ys.append(x)
    return False if not ys else ys[0] if len(ys) == 1 else z3.Or(ys)


def b_ne(a: Bool, b: Bool) -> Bool:
    if a is b:
        return False
    if isinstance(a, bool):
        return b_not(b) if a else b
    if isinstance(b, bool):
        return b_not(a) if b else a
    return z3.Xor(a, b)


def b_ite(c: Bool, a: Bool, b: Bool) -> Bool:
    if isinstance(c, bool):
        return a if c else b
    if a is b:
        return a
    return b_or(b_and(c, a), b_and(b_not(c), b))


def _bv(x: Level) -> z3.BitVecRef:
    return z3.BitVecVal(x, 4) if isinstance(x, int) else x


def l_ite(c: Bool, a: Level, b: Level) -> Level:
    if isinstance(c, bool):
        return a if c else b
    if a is b or (isinstance(a, int) and isinstance(b, int) and a == b):
        return a
    return z3.If(c, _bv(a), _bv(b))


def l_ge(a: Level, b: Level) -> Bool:
    if isinstance(a, int) and isinstance(b, int):
        return a >= b
    if a is b or (isinstance(b, int) and b <= 0) or (isinstance(a, int) and a >= 15):
        return True
    return z3.UGE(_bv(a), _bv(b))


def l_ne(a: Level, b: Level) -> Bool:
    if isinstance(a, int) and isinstance(b, int):
        return a != b
    return False if a is b else _bv(a) != _bv(b)


def l_max(a: Level, b: Level) -> Level:
    if isinstance(a, int) and isinstance(b, int):
        return max(a, b)
    if isinstance(a, int):
        a, b = b, a
    if isinstance(b, int) and (b == 0 or b >= 15):
        return b if b else a
    return a if a is b else z3.If(z3.UGE(a, _bv(b)), a, _bv(b))


def l_min(a: Level, b: Level) -> Level:
    if isinstance(a, int) and isinstance(b, int):
        return min(a, b)
    if isinstance(a, int):
        a, b = b, a
    if isinstance(b, int) and (b == 0 or b >= 15):
        return a if b else 0
    return a if a is b else z3.If(z3.UGE(a, _bv(b)), _bv(b), a)


def l_drop(a: Level, k: int) -> Level:
    """max(0, a - k)"""
    if k == 0:
        return a
    if isinstance(a, int):
        return max(0, a - k)
    return z3.If(z3.UGT(a, k), a - k, z3.BitVecVal(0, 4))


def l_sub(a: Level, b: Level) -> Level:
    if isinstance(b, int):
        return l_drop(a, b)
    return z3.If(z3.UGT(_bv(a), b), _bv(a) - b, z3.BitVecVal(0, 4))


def l_on(a: Level) -> Bool:
    return a > 0 if isinstance(a, int) else a != 0


# ------------------------------------------------------------------------------------------------
# symbolic circuit state
# ------------------------------------------------------------------------------------------------
@dataclass
class SymState:
    """``out[i]``: Bool for torches and repeaters, Level for comparators.
    ``due[i][k]``: a tick fires in ``k + 1`` gt. ``maybe`` is the same for ticks that only some
    update orders book."""

    out: list
    due: list[list[Bool]]
    maybe: list[list[Bool]]
    ports: list[Level]

    def quiet(self) -> Bool:
        return b_not(b_or(*(x for q in (*self.due, *self.maybe) for x in q)))


@dataclass(frozen=True)
class Race:
    part: int
    kind: str
    cond: Bool


class SymCircuit:
    def __init__(self, net: FlatNet, priority_aware: bool = True) -> None:
        self.net = net
        self.priority_aware = priority_aware
        self.binary = [k in (TORCH, REPEATER) for k in net.kind]
        #: instead of race conditions: constraints on fresh variables that stand for every update order
        self.orders: list[Bool] | None = None
        self._fresh = itertools.count()

    # -- reading ----------------------------------------------------------------------------------
    def read_on(self, r: FlatReads, out: Sequence, ports: Sequence) -> Bool:
        if r.const > 0:
            return True
        terms = [out[i] if self.binary[i] else l_ge(out[i], loss + 1) for i, loss in r.comps if loss < 15]
        terms += [l_ge(ports[i], loss + 1) for i, loss in r.ports if loss < 15]
        return b_or(*terms)

    def read_level(self, r: FlatReads, out: Sequence, ports: Sequence) -> Level:
        # two-valued sources, weakest first, so that the strongest one ends up outermost
        v: Level = r.const
        base = r.const
        for i, loss in sorted((c for c in r.comps if self.binary[c[0]]), key=lambda c: -c[1]):
            if 15 - loss > base:
                v = l_ite(out[i], 15 - loss, v)
        for i, loss in r.comps:
            if not self.binary[i]:
                v = l_max(l_drop(out[i], loss), v)
        for i, loss in r.ports:
            v = l_max(l_drop(ports[i], loss), v)
        return v

    def target(self, i: int, out: Sequence, ports: Sequence, side_out: Sequence | None = None,
               side_ports: Sequence | None = None):
        """New output if part ``i`` fired now; the side input may be read from another world."""
        k, rear = self.net.kind[i], self.net.rear[i]
        if k == TORCH:
            return b_not(self.read_on(rear, out, ports))
        if k == REPEATER:
            return self.read_on(rear, out, ports)
        a = self.read_level(rear, out, ports)
        b = self.read_level(self.net.side[i], side_out or out, side_ports or ports)
        return l_sub(a, b) if k == SUB else l_ite(l_ge(a, b), a, 0)

    def locked(self, i: int, out: Sequence, ports: Sequence) -> Bool:
        return self.net.kind[i] == REPEATER and self.read_on(self.net.side[i], out, ports)

    def differs(self, i: int, a, b) -> Bool:
        return b_ne(a, b) if self.binary[i] else l_ne(a, b)

    def output(self, name: str, st: SymState) -> Level:
        return self.read_level(self.net.outputs[name], st.out, st.ports)

    # -- worlds inside one gt -----------------------------------------------------------------------
    def _hull(self, i: int, old, new) -> tuple:
        if old is new:
            return old, new
        if self.binary[i]:
            return b_and(old, new), b_or(old, new)
        return l_min(old, new), l_max(old, new)

    def _classes(self, i: int, on) -> list[tuple[Bool, int, int]]:
        """Possible tick priorities of part ``i``: ``(condition, lowest, highest)``."""
        if self.net.kind[i] == REPEATER:
            return [(True, -3, -2)] if self.net.faces_diode[i] else [(on, -2, -2), (b_not(on), -1, -1)]
        return [(True, -1, -1)] if self.net.faces_diode[i] else [(True, 0, 0)]

    def _bounds(self, st: SymState, new: Sequence, reader: tuple[int, int] | None, after: bool) -> tuple[list, list]:
        """Per part the least and greatest output visible to a reader. ``reader`` is the priority
        range of a part that fires in this gt (None = sees every intermediate world);
        ``after`` = the reader looks after its own tick instead of during it."""
        los, his = [], []
        for j, (a, b) in enumerate(zip(st.out, new)):
            lo, hi = self._hull(j, a, b)
            if reader and self.priority_aware and a is not b:
                pick = b_ite if self.binary[j] else l_ite
                for cond, pmin, pmax in self._classes(j, a):
                    if pmax < reader[0]:                       # j certainly ran first
                        lo, hi = pick(cond, b, lo), pick(cond, b, hi)
                    elif pmin > reader[1] and not after:       # j certainly runs later
                        lo, hi = pick(cond, a, lo), pick(cond, a, hi)
            los.append(lo)
            his.append(hi)
        return los, his

    def _corners(self, i: int, lo: Sequence, hi: Sequence, plo: Sequence, phi: Sequence) -> tuple:
        """Extreme targets of part ``i`` (every target in between is possible at most)."""
        if self.binary[i]:
            return self.target(i, lo, plo), self.target(i, hi, phi)
        return self.target(i, lo, plo, hi, phi), self.target(i, hi, phi, lo, plo)

    # -- any update order -------------------------------------------------------------------------------
    def any_order(self) -> list[Bool]:
        """From now on, let every step cover all update orders by itself: where the order matters, fresh variables
        say which of its sources a part sees updated. The returned list collects the constraints on them; it
        never excludes a real order, but it may admit impossible ones."""
        self.orders = []
        return self.orders

    def _var(self, binary: bool) -> Any:
        name = f"order{next(self._fresh)}"
        return z3.Bool(name) if binary else z3.BitVec(name, 4)

    def _fire(self, st: SymState, ports: Sequence[Level], fires: Sequence[Bool]) -> list:
        """Outputs after this gt, with every part reading old or new values as the order allows."""
        n = len(self.net)
        new = [st.out[i] if fires[i] is False else self._var(self.binary[i]) for i in range(n)]
        for i in range(n):
            if fires[i] is False:
                continue
            world, seen, mine = list(st.out), list(st.ports), self._classes(i, st.out[i])
            for j in {j for r in (self.net.rear[i], self.net.side[i]) for j, _ in r.comps} - {i}:
                if fires[j] is False:
                    continue
                first = later = False
                for ci, lo, hi in mine:
                    for cj, pmin, pmax in self._classes(j, st.out[j]) if self.priority_aware else ():
                        first = b_or(first, b_and(ci, cj, pmax < lo))
                        later = b_or(later, b_and(ci, cj, pmin > hi))
                pick = b_or(first, b_and(b_not(later), self._var(True)))
                world[j] = (b_ite if self.binary[j] else l_ite)(pick, new[j], st.out[j])
            for p in {p for r in (self.net.rear[i], self.net.side[i]) for p, _ in r.ports}:
                a, b = st.ports[p], ports[p]
                if not (a is b or (isinstance(a, int) and isinstance(b, int) and a == b)):
                    seen[p] = l_ite(self._var(True), b, a)
            want, fire = self.target(i, world, seen), fires[i]
            if self.net.kind[i] == REPEATER:
                fire = b_and(fire, b_not(self.locked(i, world, seen)))
                want = b_or(b_not(st.out[i]), want)
            self.orders.append(b_not(self.differs(
                i, new[i], (b_ite if self.binary[i] else l_ite)(fire, want, st.out[i]))))
        return new

    # -- one game tick --------------------------------------------------------------------------------
    def step(self, st: SymState, ports: Sequence[Level]) -> tuple[SymState, list[Race]]:
        net, n = self.net, len(self.net)
        races: list[Race] = []
        fires = [st.due[i][0] for i in range(n)]
        # due ticks run class by class; a part sees the new outputs of all classes before its own
        new = list(st.out) if self.orders is None else self._fire(st, ports, fires)
        for prio in () if self.orders is not None else (-3, -2, -1, 0) if self.priority_aware else (None,):
            world = list(new) if self.priority_aware else st.out
            for i in range(n):
                for cond, pmin, _ in self._classes(i, st.out[i]) if self.priority_aware else ((True, None, None),):
                    c = b_and(fires[i], cond) if pmin == prio else False
                    if c is False:
                        continue
                    want = self.target(i, world, st.ports)
                    if net.kind[i] == REPEATER:
                        c = b_and(c, b_not(self.locked(i, world, st.ports)))
                        want = b_or(b_not(st.out[i]), want)                    # an unlit one always lights
                    new[i] = (b_ite if self.binary[i] else l_ite)(c, want, new[i])
        plo = [l_min(a, b) for a, b in zip(st.ports, ports)]
        phi = [l_max(a, b) for a, b in zip(st.ports, ports)]
        moved = [st.out[j] is not new[j] for j in range(n)]
        pmoved = [not (a is b or (isinstance(a, int) and isinstance(b, int) and a == b))
                  for a, b in zip(st.ports, ports)]
        cache: dict = {}

        def bounds(reader, after):
            key = (reader, after)
            if key not in cache:
                cache[key] = self._bounds(st, new, reader, after)
            return cache[key]

        due2, maybe2 = [], []
        for i in range(n):
            stirred = any(moved[j] for r in (net.rear[i], net.side[i]) for j, _ in r.comps) or \
                any(pmoved[p] for r in (net.rear[i], net.side[i]) for p, _ in r.ports)
            rep = net.kind[i] == REPEATER
            want = self.target(i, new, ports)
            lock = self.locked(i, new, ports)
            pending = b_or(*st.due[i][1:])
            wrong = b_and(self.differs(i, want, new[i]), b_not(lock))
            book = b_and(wrong, b_not(pending))
            glitch: Bool = False
            if stirred:
                # (1) a part that fires must read the same in every possible world
                for cond, pmin, pmax in self._classes(i, st.out[i]):
                    c = b_and(fires[i], cond)
                    if c is False:
                        continue
                    lo, hi = bounds((pmin, pmax), False)
                    if st.out[i] is not new[i]:                # its own output is still the old one
                        lo, hi = list(lo), list(hi)
                        lo[i] = hi[i] = st.out[i]
                    t0, t1 = self._corners(i, lo, hi, plo, phi)
                    bad = self.differs(i, t0, t1)
                    if rep:
                        l0, l1 = self.locked(i, lo, plo), self.locked(i, hi, phi)
                        bad = b_or(b_ne(l0, l1), b_and(b_not(l0), bad))
                    if self.orders is None:
                        races.append(Race(i, "reads an input that changes in the same gt", b_and(c, bad)))
                    # (2) ticks booked by intermediate values after it has fired
                    lo, hi = bounds((pmin, pmax), True)
                    glitch = b_or(glitch, b_and(c, self._glitch(i, lo, hi, plo, phi, new)))
                lo, hi = bounds(None, True)
                glitch = b_or(glitch, b_and(b_not(fires[i]), self._glitch(i, lo, hi, plo, phi, new)))
                glitch = b_and(glitch, b_not(pending), b_not(book))
            if self.orders is not None:
                # an intermediate value may have booked a tick; it then fires like any other
                due2.append(st.due[i][1:] + [b_or(book, b_and(glitch, self._var(True))) if glitch is not False
                                             else book])
                maybe2.append([False] * net.delay[i])
                continue
            # (3) a possible extra tick must have no effect
            old_maybe = b_or(*st.maybe[i])
            if old_maybe is not False:
                races.append(Race(i, "may react early because of a glitch", b_and(old_maybe, book)))
                now = st.maybe[i][0]
                if now is not False:
                    lo, hi = bounds(None, True)
                    t0, t1 = self._corners(i, lo, hi, plo, phi)
                    if rep:
                        hurt = b_and(b_not(self.locked(i, lo, plo)), b_not(b_and(st.out[i], t0, t1)))
                    else:
                        hurt = b_or(self.differs(i, t0, st.out[i]), self.differs(i, t1, st.out[i]))
                    races.append(Race(i, "a glitch tick changes the output", b_and(now, hurt)))
            due2.append(st.due[i][1:] + [book])
            maybe2.append(st.maybe[i][1:] + [glitch])
        return (SymState(new, due2, maybe2, list(ports)), [r for r in races if r.cond is not False])

    def _glitch(self, i: int, lo: Sequence, hi: Sequence, plo: Sequence, phi: Sequence, new: Sequence) -> Bool:
        if new[i] is not lo[i] or new[i] is not hi[i]:
            lo, hi = list(lo), list(hi)
            lo[i] = hi[i] = new[i]
        t0, t1 = self._corners(i, lo, hi, plo, phi)
        off = b_or(self.differs(i, t0, new[i]), self.differs(i, t1, new[i]))
        return b_and(off, b_not(self.locked(i, lo, plo)))

    # -- building states ------------------------------------------------------------------------------
    def concrete(self, state: CState, ports: Sequence[Level]) -> SymState:
        out, cds = state
        due = []
        for i, cd in enumerate(cds):
            q: list[Bool] = [False] * self.net.delay[i]
            if cd & 31:
                q[(cd & 31) - 1] = True
            due.append(q)
        return SymState([o > 0 if b else o for o, b in zip(out, self.binary)], due,
                        [[False] * d for d in self.net.delay], list(ports))

    def free(self, prefix: str, ports: Sequence[Level], ticks: bool = False) -> SymState:
        """A state made of fresh variables; without ``ticks`` nothing is scheduled."""
        out = [z3.Bool(f"{prefix}_on{i}") if b else z3.BitVec(f"{prefix}_lv{i}", 4)
               for i, b in enumerate(self.binary)]
        due = [[z3.Bool(f"{prefix}_due{i}_{k + 1}") if ticks else False for k in range(d)]
               for i, d in enumerate(self.net.delay)]
        return SymState(out, due, [[False] * d for d in self.net.delay], list(ports))

    def resting(self, st: SymState) -> Bool:
        """Nothing scheduled and nothing that would want to be: the state is a fixed point."""
        return b_and(st.quiet(), *(b_or(self.locked(i, st.out, st.ports),
                                        b_not(self.differs(i, self.target(i, st.out, st.ports), st.out[i])))
                                   for i in range(len(self.net))))

    def equals(self, st: SymState, state: CState) -> Bool:
        out, cds = state
        terms = [self.differs(i, o, out[i] > 0 if self.binary[i] else out[i]) for i, o in enumerate(st.out)]
        terms += [b_ne(x, k + 1 == cds[i] & 31) for i, q in enumerate(st.due) for k, x in enumerate(q)]
        terms += [x for q in st.maybe for x in q]
        return b_not(b_or(*terms))

    def evaluate(self, st: SymState, model: z3.ModelRef) -> CState:
        """Concrete state under a model."""
        out = [(15 if model_bool(model, o) else 0) if b else model_int(model, o)
               for o, b in zip(st.out, self.binary)]
        cds = [next((k + 1 for k, x in enumerate(q) if model_bool(model, x)), 0) for q in st.due]
        return tuple(out), tuple(cds)


def model_int(model: z3.ModelRef, x: Level) -> int:
    return x if isinstance(x, int) else model.eval(x, model_completion=True).as_long()


def model_bool(model: z3.ModelRef, x: Bool) -> bool:
    return x if isinstance(x, bool) else z3.is_true(model.eval(x, model_completion=True))


# ------------------------------------------------------------------------------------------------
# results
# ------------------------------------------------------------------------------------------------
@dataclass
class Counterexample:
    violated: str
    variables: dict[str, int]
    start: CState
    start_inputs: tuple[int, ...]
    waveform: dict[str, list[int]]         # one level per gt
    expected: dict[str, int] = field(default_factory=dict)
    check_at: int = 0                      # gt after which ``expected`` must hold
    #: the simulator shows the failure (for some update order)
    replayed: bool = False
    observed: dict[str, int] = field(default_factory=dict)
    seed: int | None = None


@dataclass
class ProofResult:
    """``status`` is "proved", "refuted" (a replayable counterexample exists) or "unknown"."""

    status: str
    property: str
    method: str
    assumptions: list[str] = field(default_factory=list)
    reason: str = ""
    wall_time_s: float = 0.0
    queries: list[tuple[str, str]] = field(default_factory=list)     # (name, SMT-LIB2 text), all expected unsat
    counterexample: Counterexample | None = None
    parts: list["ProofResult"] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status == "proved"

    def __str__(self) -> str:
        return f"{self.property}: {self.status}" + (f" ({self.reason})" if self.reason else "")


def combine(prop: str, method: str, parts: Sequence[ProofResult], assumptions: Sequence[str] = ()) -> ProofResult:
    """All parts proven = proven; one refuted = refuted; otherwise unknown."""
    status = ("refuted" if any(p.status == "refuted" for p in parts)
              else "proved" if parts and all(p.ok for p in parts) else "unknown")
    worst = next((p for p in parts if p.status == status and not p.ok), None)
    assume = list(dict.fromkeys([*assumptions, *(a for p in parts for a in p.assumptions)]))
    return ProofResult(status, prop, method, assume,
                       f"{worst.property}: {worst.reason}" if worst else "", sum(p.wall_time_s for p in parts),
                       [q for p in parts for q in p.queries], worst.counterexample if worst else None, list(parts))


RACE_ASSUMPTION = ("game rules as in docs/PHYSICS.md, 1 gt resolution; holds for every order of same-priority "
                   "ticks and every arrival moment of inputs within a gt")
BURNOUT_ASSUMPTION = "torch burn-out is not part of this proof"


class Obligations:
    """Collects "this must not happen" conditions along one symbolic run and asks Z3 once."""

    def __init__(self, sym: SymCircuit, assumptions: Sequence[Bool] = ()) -> None:
        self.sym = sym
        self.assume: list[Bool] = [a for a in assumptions if a is not True]
        self.bad: list[tuple[str, int, Bool, dict]] = []

    def add(self, label: str, t: int, cond: Bool, expected: Mapping[str, Level] | None = None) -> None:
        if cond is not False:
            self.bad.append((label, t, cond, dict(expected or {})))

    def races(self, t: int, races: Sequence[Race], active: Bool = True) -> None:
        for r in races:
            where = self.sym.net.coords[r.part] if self.sym.net.coords else r.part
            self.add(f"race: part at {where} {r.kind}", t, b_and(active, r.cond))

    def solve(self, timeout_s: float) -> tuple[str, z3.ModelRef | None, str, str]:
        """Returns (result, model, SMT-LIB2 text, reason)."""
        self.assume += [a for a in self.sym.orders or () if a is not True]
        s = z3.SolverFor("QF_BV")
        s.set("timeout", int(timeout_s * 1000))
        for a in self.assume:
            s.add(a)
        s.add(z3.Or([c if not isinstance(c, bool) else z3.BoolVal(c) for _, _, c, _ in self.bad])
              if self.bad else z3.BoolVal(False))
        text = s.to_smt2()
        r = s.check()
        if r == z3.sat:
            return "sat", s.model(), text, ""
        return str(r), None, text, s.reason_unknown() if r == z3.unknown else ""


# ------------------------------------------------------------------------------------------------
# (A) equivalence with a truth table
# ------------------------------------------------------------------------------------------------
Truth = Callable[[dict[str, Level]], Mapping[str, Level]]


def _truth_from_rows(rows: Sequence[TruthTableRow]) -> Truth:
    def f(x: dict[str, Level]) -> dict[str, Level]:
        out: dict[str, Level] = {}
        for row in rows:
            hit = b_and(*(b_not(l_ne(x[k], v)) for k, v in row.inputs.items()))
            for name, v in row.outputs.items():
                out[name] = l_ite(hit, v, out.get(name, 0))
        return out
    return f


def listed(rows: Sequence[TruthTableRow]) -> Callable[[dict[str, Level]], Bool]:
    """For ``legal``: only the input vectors of these rows occur."""
    return lambda x: b_or(*(b_and(*(b_not(l_ne(x[k], v)) for k, v in row.inputs.items())) for row in rows))


def _match(domain: str, match: str, got: Level, want: Level) -> Bool:
    """Violation condition of one output."""
    if match == "level" or (match == "auto" and domain == "analog_15"):
        return l_ne(got, want)
    return b_ne(l_on(got), l_on(want))


def _input_vars(net: FlatNet, inputs: Sequence[PortSpec], tag: str) -> tuple[list[Level], dict[str, Any]]:
    dom = {p.name: p.domain for p in inputs}
    levels, names = [], {}
    for p in net.ports:
        if dom[p] == "binary_15":
            v = z3.Bool(f"{p}_{tag}")
            levels.append(z3.If(v, z3.BitVecVal(15, 4), z3.BitVecVal(0, 4)))
        else:
            v = z3.BitVec(f"{p}_{tag}", 4)
            levels.append(v)
        names[f"{p}_{tag}"] = levels[-1]
    return levels, names


def prove_combinational(circuit: Circuit, inputs: Sequence[PortSpec], outputs: Sequence[PortSpec],
                        truth: Truth | Sequence[TruthTableRow], settle_gt: int, steady: str = "fixpoint",
                        match: str = "auto", legal: Callable[[dict[str, Level]], Bool] | None = None,
                        physics: PhysicsConfig | None = None, timeout_s: float = 120.0) -> ProofResult:
    """From every resting state under any old input, any new input gives F(x) after ``settle_gt`` gt.

    ``truth`` gets the inputs as symbolic levels (use the ``l_*``/``b_*`` helpers) or is a table.
    ``steady="fixpoint"`` starts from every fixed point of the circuit, reachable or not;
    ``"reachable"`` starts only from those found by simulation (binary inputs, or few levels) and
    also proves that no other resting state can follow. ``match``: "level" compares exact strengths,
    "logic" on/off, "auto" decides by the port's domain. ``legal`` restricts the input vectors.
    """
    args = circuit, inputs, outputs, truth, settle_gt, steady, match, legal, physics, timeout_s
    r = _prove_combinational(*args)
    if r.status == "unknown" and r.reason.startswith("race"):
        again = _prove_combinational(*args, any_order=True)
        again.wall_time_s += r.wall_time_s
        return r if again.status == "unknown" else again
    return r


def _prove_combinational(circuit: Circuit, inputs: Sequence[PortSpec], outputs: Sequence[PortSpec],
                         truth: Truth | Sequence[TruthTableRow], settle_gt: int, steady: str, match: str,
                         legal: Callable[[dict[str, Level]], Bool] | None, physics: PhysicsConfig | None,
                         timeout_s: float, any_order: bool = False) -> ProofResult:
    t0 = time.perf_counter()
    sim = StaticRedstoneSimulator(circuit, inputs, outputs, physics)
    net = flatten(sim.net)
    sym = SymCircuit(net)
    if any_order:
        sym.any_order()
    f = truth if callable(truth) else _truth_from_rows(truth)
    prop = f"{circuit.name}: outputs = F(inputs) within {settle_gt} gt after any input change"
    assume = [RACE_ASSUMPTION, "inputs change only after the previous change has settled"]
    res = ProofResult("unknown", prop, f"z3/{steady}", assume)
    old, names0 = _input_vars(net, inputs, "old")
    new, names1 = _input_vars(net, inputs, "new")
    x_old, x_new = dict(zip(net.ports, old)), dict(zip(net.ports, new))
    ob = Obligations(sym)
    if legal:
        assume.append("only the listed input vectors occur" if truth is not f else "only legal input vectors occur")
        ob.assume += [c for c in (legal(x_old), legal(x_new)) if c is not True]
    st = start = sym.free("s", old)
    table: list[tuple[tuple[int, ...], CState]] = []
    if steady == "fixpoint":
        ob.assume.append(sym.resting(st))
    elif steady == "reachable":
        try:
            table = reachable_rest_states(circuit, inputs, outputs, physics)
        except RuntimeError as e:
            res.reason, res.wall_time_s = str(e), time.perf_counter() - t0
            return res
        ob.assume.append(b_or(*(b_and(*(b_not(l_ne(a, v)) for a, v in zip(old, vec)), sym.equals(st, s))
                                for vec, s in table)))
    else:
        raise ValueError(f"unknown steady mode {steady!r}")
    ob.assume = [a if not isinstance(a, bool) else z3.BoolVal(a) for a in ob.assume]
    for t in range(1, settle_gt + 2):
        st, races = sym.step(st, new)
        ob.races(t, races)
    want = {k: v for k, v in f(x_new).items()}
    dom = {p.name: p.domain for p in outputs}
    ob.add("still switching", settle_gt + 1, b_not(sym.resting(st)), want)
    for name, v in want.items():
        ob.add(f"wrong level at {name}", settle_gt + 1, _match(dom[name], match, sym.output(name, st), v), want)
    if table:
        ob.add("settles into a state never seen in simulation", settle_gt + 1,
               b_not(b_or(*(b_and(*(b_not(l_ne(a, v)) for a, v in zip(new, vec)), sym.equals(st, s))
                            for vec, s in table))), want)
    verdict, model, text, why = ob.solve(timeout_s)
    res.queries.append(("equivalence", text))
    res.stats = {"parts": len(net), "conditions": len(ob.bad)}
    if verdict == "unsat":
        res.status = "proved"
    elif verdict == "sat":
        hit = next((b for b in ob.bad if not b[0].startswith("race") and model_bool(model, b[2])),
                   None) or next(b for b in ob.bad if model_bool(model, b[2]))
        cex = Counterexample(hit[0], {k: model_int(model, v) for k, v in (names0 | names1).items()},
                             sym.evaluate(start, model), tuple(model_int(model, v) for v in old),
                             {p: [model_int(model, v)] * (settle_gt + 1) for p, v in zip(net.ports, new)},
                             {}, settle_gt + 1)
        exp = {k: model_int(model, v) for k, v in want.items()}
        # compare on/off outputs as such: accept the level the circuit gives if its logic value is right
        cex.expected = {k: v for k, v in exp.items() if dom[k] == "analog_15" or match == "level"}
        _replay(circuit, inputs, outputs, cex, exp, physics)
        res.counterexample = cex
        res.status = "refuted" if cex.replayed else "unknown"
        res.reason = hit[0] + ("" if cex.replayed else "; the simulator shows no failure, the race may be harmless")
        if steady == "fixpoint" and cex.replayed:
            res.reason += " (start state is a fixed point; it may be unreachable in practice)"
    else:
        res.reason = f"solver gave up: {why}"
    res.wall_time_s = time.perf_counter() - t0
    return res


def _replay(circuit: Circuit, inputs: Sequence[PortSpec], outputs: Sequence[PortSpec], cex: Counterexample,
                 want: Mapping[str, int], physics: PhysicsConfig | None = None, seeds: int = 60) -> bool:
    """Play the counterexample on ``simulator.py`` under many update orders. True if some order gives
    wrong outputs, does not come to rest, or ends in another state than the others. Outputs listed in
    ``cex.expected`` are compared by level, the rest as on/off."""
    ends = set()
    for seed in range(-1, seeds):
        sim = StaticRedstoneSimulator(circuit, inputs, outputs, physics, "fifo" if seed < 0 else "random", seed)
        load_state(sim, cex.start, cex.start_inputs)
        got: dict[str, int] = {}
        for k in range(cex.check_at):
            got = sim.step({p: w[min(k, len(w) - 1)] for p, w in cex.waveform.items()}).outputs
        final = tuple(sim.state.out)
        ends.add(final)
        wrong = any(got[k] != v if k in cex.expected else (got[k] > 0) != (v > 0) for k, v in want.items())
        for _ in range(20):                                    # a leftover tick only counts if it does something
            sim.step()
            wrong |= tuple(sim.state.out) != final
        if wrong or len(ends) > 1:
            cex.replayed, cex.observed, cex.seed, cex.expected = True, got, seed, dict(want)
            return True
    cex.expected = dict(want)
    return False


def reachable_rest_states(circuit: Circuit, inputs: Sequence[PortSpec], outputs: Sequence[PortSpec],
                          physics: PhysicsConfig | None = None, max_vectors: int = 64,
                          max_states: int = 512) -> list[tuple[tuple[int, ...], CState]]:
    """All (input vector, resting state) pairs reachable by switching between settled inputs."""
    from .explicit import state_of
    sim = StaticRedstoneSimulator(circuit, inputs, outputs, physics)
    dom = {p.name: p.domain for p in inputs}
    values = [(0, 15) if dom[p] == "binary_15" else tuple(range(16)) for p in sim.net.ports]
    vectors = list(itertools.product(*values))
    if len(vectors) > max_vectors:
        raise RuntimeError(f"{len(vectors)} input vectors are too many to tabulate, use steady='fixpoint'")

    def rest(v: tuple[int, ...]) -> CState:
        if sim.settle(dict(zip(sim.net.ports, v)), 400) is None:
            raise RuntimeError(f"never settles for inputs {dict(zip(sim.net.ports, v))}")
        return state_of(sim)

    sim.reset(dict(zip(sim.net.ports, vectors[0])))
    found = {(vectors[0], rest(vectors[0])): None}
    todo = list(found)
    for v, s in todo:
        for w in vectors:
            if w == v:
                continue
            load_state(sim, s, v)
            key = (w, rest(w))
            if key not in found:
                found[key] = None
                todo.append(key)
                if len(found) > max_states:
                    raise RuntimeError(f"more than {max_states} resting states")
    return list(found)


def prove_latency(circuit: Circuit, inputs: Sequence[PortSpec], outputs: Sequence[PortSpec],
                  truth: Truth | Sequence[TruthTableRow], max_gt: int = 40, **kw) -> tuple[int | None, ProofResult]:
    """Smallest even settle time that can be proven, with its proof."""
    lo, hi = 0, (max_gt + 1) // 2
    best = prove_combinational(circuit, inputs, outputs, truth, hi * 2, **kw)
    if not best.ok:
        return None, best
    while lo < hi:
        mid = (lo + hi) // 2
        r = prove_combinational(circuit, inputs, outputs, truth, mid * 2, **kw)
        if r.ok:
            hi, best = mid, r
        else:
            lo = mid + 1
    return hi * 2, best


# ------------------------------------------------------------------------------------------------
# (B) interval self-stabilisation
# ------------------------------------------------------------------------------------------------
@dataclass
class IntervalReport:
    """``collapsed`` means: for every input vector one single resting state exists and is reached from
    any state whatsoever, so the circuit has no memory. The test is sufficient, not necessary."""

    collapsed: bool
    vectors: int
    rounds: int
    open_parts: dict[str, list[tuple]] = field(default_factory=dict)    # input vector -> loose parts
    wall_time_s: float = 0.0

    def __str__(self) -> str:
        if self.collapsed:
            return f"self-stabilising: collapses in {self.rounds} rounds for all {self.vectors} input vectors"
        return f"not shown to be memory-free: {len(self.open_parts)} of {self.vectors} input vectors stay open"


def interval_collapse(circuit: Circuit, inputs: Sequence[PortSpec], outputs: Sequence[PortSpec] = (),
                      physics: PhysicsConfig | None = None, max_vectors: int = 65536,
                      vectors: Sequence[Sequence[int]] | None = None) -> IntervalReport:
    """Start with every part anywhere in 0..15 and shrink the ranges with the transition rule.

    Every part re-reads its input whenever it changes, so nested ranges bound the behaviour for all
    delays and update orders; if they shrink to points the circuit must end up there."""
    t0 = time.perf_counter()
    sim = StaticRedstoneSimulator(circuit, inputs, outputs, physics)
    net = flatten(sim.net)
    dom = {p.name: p.domain for p in inputs}
    if vectors is None:
        values = [(0, 15) if dom[p] == "binary_15" else range(16) for p in net.ports]
        size = 1
        for v in values:
            size *= len(v)
        if size > max_vectors:
            raise ValueError(f"{size} input vectors; pass a sample through 'vectors'")
        vectors = list(itertools.product(*values))
    n, rounds, loose = len(net), 0, {}
    for x in vectors:
        lo, hi = [0] * n, [15] * n
        for r in range(1, 16 * n + 2):
            nlo, nhi = lo[:], hi[:]
            for i, k in enumerate(net.kind):
                r0, r1 = net.rear[i].value(lo, x), net.rear[i].value(hi, x)
                s0, s1 = net.side[i].value(lo, x), net.side[i].value(hi, x)
                if k == TORCH:
                    a, b = 0 if r1 > 0 else 15, 0 if r0 > 0 else 15
                elif k == REPEATER:
                    if s1 > 0:                                 # might be locked and keep anything
                        continue
                    a, b = 15 if r0 > 0 else 0, 15 if r1 > 0 else 0
                elif k == CMP:
                    a, b = r0 if r0 >= s1 else 0, r1 if r1 >= s0 else 0
                else:
                    a, b = max(0, r0 - s1), max(0, r1 - s0)
                nlo[i], nhi[i] = max(lo[i], a), min(hi[i], b)
            if nlo == lo and nhi == hi:
                break
            lo, hi = nlo, nhi
        rounds = max(rounds, r - 1)
        open_ = [(net.coords[i], lo[i], hi[i]) for i in range(n) if lo[i] != hi[i]]
        if open_:
            loose[str(dict(zip(net.ports, x)))] = open_
    return IntervalReport(not loose, len(vectors), rounds, loose, time.perf_counter() - t0)
