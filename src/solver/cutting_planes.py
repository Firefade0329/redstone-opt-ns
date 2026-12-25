"""Bounds that hold for every circuit, and cuts that carry them into the CP-SAT models.

The encoder describes the physics completely, so no cut changes the set of solutions. Cuts state
early what the solver would otherwise find out late, through hundreds of time-expanded worlds:

* ``torch_count``: a feedback-free torch/repeater circuit needs as many torches as the smallest
  network of NOR gates with free wired ORs, found by exhaustive search over networks;
* ``state_parts``: resting states under the same inputs must differ in some torch or diode;
* ``crosstalk_pairs``: dust that would touch the dust of a neighbouring copy, as plain clauses;
* ``reach`` (lazy): an output depends on an input only through a chain of signal connections. For any set
  S of cells: the input sits outside S, or the output inside, or some connection leaves S. The violated
  sets are read off a candidate layout, as with directed cuts in Steiner tree problems.

``solve_with_cuts`` solves with few truth-table rows, looks for the cheapest violated fact (first a
connection cut, then a failing row), adds it and solves again. On boxes up to 40 cells this is about as fast as
the full model of ``synthesize``: sometimes faster, sometimes slower, depending on the seed.

``register`` adds further cuts at run time; they must be valid for every solution, which ``cuts_off`` tests
against known circuits. "Every part must influence an output" is deliberately missing: a dead torch can still
bend a dust line.
"""
from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from itertools import combinations, product
from math import ceil, log
from typing import Any

from ortools.sat.python import cp_model

from ..core.circuit import Circuit
from ..core.types import COMPARATORS, HORIZONTAL_DIRS, TIMED, BlockState, BlockType, Coord, offset_coord
from .cpsat_fsm import check_layout
from .cpsat_lattice import Tiling, single
from .cpsat_physics import (PALETTE_BASIC, Builder, Encoder, Lit, Problem, Site, Solution, SteadyCase, Structure,
                            check_steady, post_problem)

T = BlockType
Vector = int                                  # one bit per truth-table row


# ------------------------------------------------------------------------------------------------
# bounds that need no layout
# ------------------------------------------------------------------------------------------------
def _bits(cases: Sequence[SteadyCase], name: str, of: str) -> int:
    return sum(1 << i for i, c in enumerate(cases) if getattr(c, of).get(name, 0) > 0)


def latency_lower_bound(cases: Sequence[SteadyCase]) -> tuple[int, str]:
    """Redstone ticks (0..2) that any circuit needs, whatever its size, with the reason.

    Right after an input change wires can only pass inputs on, so an output that is not the OR of some
    inputs needs one tick. One tick later every part still sees the resting state apart from direct wires
    from the inputs, and whatever a rear or host signal from "x or y" does, x or y does alone (see
    ``tests/test_cpsat_combinational.py``): lit for the union of x and y, dark for both, needs two ticks.
    No larger bound exists, since two torch layers compute every truth table."""
    ins = sorted({k for c in cases for k in c.inputs})
    outs = sorted({k for c in cases for k in c.outputs})
    if any(v not in (0, 15) for c in cases for v in c.inputs.values()):
        return 0, "analog inputs: no bound"
    rows = {frozenset(k for k in ins if c.inputs.get(k, 0)): c.outputs for c in cases}
    best = (0, "every output is a wired OR of inputs")
    for q in outs:
        lit = {x: o[q] > 0 for x, o in rows.items() if q in o}
        for x, y in combinations(lit, 2):
            if x | y in lit and lit[x | y] and not lit[x] and not lit[y]:
                name = lambda s: "+".join(sorted(s)) or "nothing"  # noqa: E731
                return 2, f"{q} is lit for {name(x | y)} but neither for {name(x)} nor for {name(y)}"
        usable = [k for k in ins if all(lit[x] for x in lit if k in x)]
        if any(v and not any(k in x for k in usable) for x, v in lit.items()) and any(not v for v in lit.values()):
            best = (1, f"{q} is not a wired OR of inputs")
    return best


def min_torches(cases: Sequence[SteadyCase], limit: int = 6, time_limit: float = 5.0) -> int:
    """Fewest NOT(OR(...)) gates from which every output is a wired OR. Exhaustive up to ``limit``; when
    time runs out the count proven so far is returned, which is still a valid lower bound."""
    full = (1 << len(cases)) - 1
    ins = frozenset(_bits(cases, k, "inputs") for k in sorted({k for c in cases for k in c.inputs}))
    outs = [_bits(cases, k, "outputs") for k in sorted({k for c in cases for k in c.outputs})]
    if any(k not in c.outputs for c in cases for k in cases[0].outputs):
        return 0
    deadline = time.monotonic() + time_limit

    def ors(have: frozenset[int]) -> set[int]:
        res = {0, full}                       # constant sources are free
        for x in have:
            res |= {x | y for y in res}
        return res

    def search(have: frozenset[int], left: int, floor: int, seen: set) -> bool:
        if time.monotonic() > deadline:
            raise TimeoutError
        wires = ors(have)
        if all(o in wires for o in outs):
            return True
        if left == 0 or (have, left) in seen:
            return False
        seen.add((have, left))
        return any(search(have | {full & ~w}, left - 1, floor, seen) for w in wires if full & ~w not in wires)

    for k in range(limit + 1):
        try:
            if search(ins, k, 0, set()):
                return k
        except TimeoutError:
            return k
    return limit + 1


def min_state_parts(problem: Problem, comparators: bool) -> int:
    """Timed parts needed to tell apart the resting states that share their inputs: each holds one of two
    outputs, or one of 16 levels if comparators are allowed."""
    same: dict[tuple, int] = {}
    for s in problem.states.values():
        key = tuple(sorted(s.inputs.items()))
        same[key] = same.get(key, 0) + 1
    most = max(same.values(), default=1)
    return ceil(log(most, 16 if comparators else 2) - 1e-9) if most > 1 else 0


# ------------------------------------------------------------------------------------------------
# cuts
# ------------------------------------------------------------------------------------------------
@dataclass
class CutContext:
    enc: Encoder
    problem: Problem

    @property
    def s(self) -> Structure:
        return self.enc.s

    @cached_property
    def comparators(self) -> bool:
        return any(b.block_type in COMPARATORS for dom in self.s.dom.values() for b in dom)

    @cached_property
    def dependences(self) -> list[tuple[str, tuple[str, ...]]]:
        """(output, inputs): the output is a non-constant function that some of these inputs must reach."""
        return signal_dependences(self.problem)

    @cached_property
    def edges(self) -> list[tuple[Lit, Site, Site]]:
        """(gate, from, to) for every signal connection the layout can have inside one copy."""
        s, out = self.s, []
        for q in s.sites:
            for group in s.level_edges(q):
                out += [(e.gate, e.src, q) for e in group if e.src is not None]
            out += [(gate, src, q) for gate, src in (*s.host_edges(q), *s.rear_edges(q), *s.side_edges(q))
                    if src is not None]
        return [(g, a, b) for g, a, b in out if g is not False and a != b]


def signal_dependences(p: Problem) -> list[tuple[str, tuple[str, ...]]]:
    out: dict[tuple[str, tuple[str, ...]], None] = {}
    for q in (o.name for o in p.outputs):
        rows = [c for c in p.steady if q in c.outputs]
        for a, b in combinations(rows, 2):
            diff = [k for k in a.inputs if a.inputs[k] != b.inputs.get(k)]
            if a.outputs[q] != b.outputs[q] and len(diff) == 1:
                out[(q, (diff[0],))] = None
        shown = {(w[q]) for c in p.waves for w in c.expect if w and q in w}
        moving = tuple(sorted({k for c in p.waves for x in c.waveform for k in x if x[k] != c.waveform[0].get(k)}
                              | {k for c in p.waves for k, v in p.states[c.start].inputs.items()
                                 if any(x.get(k) != v for x in c.waveform)}))
        if len(shown) > 1 and moving and not any(o == q for o, _ in out):
            out[(q, moving)] = None
    return list(out)


@dataclass(frozen=True)
class Cut:
    name: str
    post: Callable[[CutContext], int]           # adds constraints, returns how many


REGISTRY: dict[str, Cut] = {}


def register(name: str) -> Callable[[Callable[[CutContext], int]], Callable[[CutContext], int]]:
    """Decorator for further root cuts. ``fn(ctx)`` posts constraints through ``ctx.enc.b`` and returns
    their number. It runs as trusted code: never feed it text written by a language model."""
    def add(fn: Callable[[CutContext], int]) -> Callable[[CutContext], int]:
        REGISTRY[name] = Cut(name, fn)
        return fn
    return add


@register("torch_count")
def _torch_count(ctx: CutContext) -> int:
    p = ctx.problem
    feedback_free = bool(p.steady) and all(c.max_rt is not None for c in p.steady)
    if ctx.comparators or not feedback_free or not p.is_binary() or ctx.s.tiling.stack:
        return 0
    need = min_torches(p.steady)
    if need:
        ctx.enc.b.at_least(sum(ctx.s.has(v, lambda t: t is T.TORCH) for v in ctx.s.voxels), need)
    return int(need > 0)


@register("state_parts")
def _state_parts(ctx: CutContext) -> int:
    need = min_state_parts(ctx.problem, ctx.comparators)
    if need:
        ctx.enc.b.at_least(sum(ctx.s.has(v, lambda t: t in TIMED) for v in ctx.s.voxels), need)
    return int(need > 0)


@register("crosstalk_pairs")
def _crosstalk_pairs(ctx: CutContext) -> int:
    s, n = ctx.s, 0
    if s.tiling.stack:
        return 0
    seen = set()
    for g in s.tiling.reps:
        for v in s.voxels:
            for d in HORIZONTAL_DIRS:
                for h, w in s.tiling.candidates(offset_coord(g(v), d)):
                    key = tuple(sorted((v, w)))
                    if h != g and key not in seen and s.dust(v) is not False and s.dust(w) is not False:
                        seen.add(key)
                        s.b.forbid(s.dust(v), s.dust(w))
                        n += 1
    return n


def post_reach_cut(ctx: CutContext, out: str, sources: Sequence[str], inside: set[Site]) -> None:
    """One of ``sources`` sits outside ``inside``, or ``out`` inside it, or a connection leaves it."""
    s = ctx.s
    lits: list[Lit] = [a for i in sources for v, a in s.inputs[i].at.items()
                       if any((r, v) not in inside for r in range(len(s.tiling.reps)))]
    lits += [a for v, a in s.outputs[out].at.items() if any((r, v) in inside for r in range(len(s.tiling.reps)))]
    lits += [g for g, a, b in ctx.edges if a in inside and b not in inside]
    s.b.clause(*dict.fromkeys(lits))


def reach_cuts(ctx: CutContext, value: Callable[[Lit], bool]) -> int:
    """Add the violated connection cuts of a candidate, one seen from the input, one from the output."""
    if ctx.s.tiling.stack:
        return 0
    fwd: dict[Site, list[Site]] = {}
    back: dict[Site, list[Site]] = {}
    for g, a, b in ctx.edges:
        if value(g):
            fwd.setdefault(a, []).append(b)
            back.setdefault(b, []).append(a)

    def flood(start: Iterable[Site], graph: Mapping[Site, list[Site]]) -> set[Site]:
        seen = set(start)
        todo = list(seen)
        while todo:
            for q in graph.get(todo.pop(), ()):
                if q not in seen:
                    seen.add(q)
                    todo.append(q)
        return seen

    at = lambda port: next(v for v, a in port.at.items() if value(a))  # noqa: E731
    n = 0
    for out, sources in ctx.dependences:
        goal = (0, at(ctx.s.outputs[out]))
        ahead = flood([(0, at(ctx.s.inputs[i])) for i in sources], fwd)
        if goal not in ahead:
            post_reach_cut(ctx, out, sources, ahead)
            post_reach_cut(ctx, out, sources, set(ctx.s.sites) - flood([goal], back))
            n += 2
    return n


# ------------------------------------------------------------------------------------------------
# the loop
# ------------------------------------------------------------------------------------------------
@dataclass
class CutResult:
    status: str                                 # OPTIMAL | FEASIBLE | INFEASIBLE | UNKNOWN
    best: Solution | None = None
    stats: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.best is not None


def _model(problem: Problem, tiling: Tiling, palette: Iterable[str], rows: Sequence[SteadyCase],
           port_choices: Mapping[str, Iterable[Coord]] | None, domains: Mapping[Coord, Iterable[BlockState]] | None,
           max_run: int | None, race: str, prune: bool = True) -> tuple[Encoder, dict[str, Any]]:
    s = Structure(Builder(), tiling, palette, domains, problem.inputs, problem.outputs, port_choices, prune=prune)
    enc = Encoder(s, max_run, problem.is_binary())
    return enc, post_problem(enc, problem, race, steady=rows)


def solve_with_cuts(problem: Problem, box: Coord, tiling: Tiling | None = None,
                    palette: Iterable[str] = PALETTE_BASIC, time_limit: float = 60.0, *,
                    cuts: Sequence[str] | None = None, lazy: bool = True, first_rows: int = 2,
                    port_choices: Mapping[str, Iterable[Coord]] | None = None,
                    domains: Mapping[Coord, Iterable[BlockState]] | None = None, max_run: int | None = None,
                    race: str = "strict", workers: int = 2, seed: int = 0,
                    log: Callable[[str], None] = lambda line: None) -> CutResult:
    """Any layout for ``problem`` in ``box``, or a proof that there is none.

    ``cuts`` names the root cuts (default: all registered ones). A feasible answer passed both simulators;
    ``INFEASIBLE`` is a proof, because rows and cuts are only ever consequences of the full problem. A truth
    table that asks for less than ``latency_lower_bound`` is refused without looking at the box."""
    t0 = time.monotonic()
    tiling = tiling or single(box)
    if problem.steady and all(c.max_rt is not None for c in problem.steady):
        rt, why = latency_lower_bound(problem.steady)
        if max(c.max_rt for c in problem.steady) < rt:
            return CutResult("INFEASIBLE", stats={"reason": f"needs {rt} redstone ticks: {why}", "wall_s": 0.0})
    rows = sorted(problem.steady, key=lambda c: -sum(v > 0 for v in c.outputs.values()))
    active = rows[:first_rows]
    enc, _ = _model(problem, tiling, palette, active, port_choices, domains, max_run, race)
    ctx = CutContext(enc, problem)
    stats: dict[str, Any] = {"rounds": 0, "reach_cuts": 0, "conflicts": 0, "root_cuts": {}}
    for name in (REGISTRY if cuts is None else cuts):
        stats["root_cuts"][name] = REGISTRY[name].post(ctx)
    b = enc.b
    res = CutResult("UNKNOWN", stats=stats)
    while (left := time_limit - (time.monotonic() - t0)) > 0:
        solver = cp_model.CpSolver()
        p = solver.parameters
        p.max_time_in_seconds, p.num_workers, p.random_seed = left, workers, seed
        p.linearization_level = p.cp_model_probing_level = 0
        status = solver.solve(b.model)
        stats["rounds"] += 1
        stats["conflicts"] += solver.num_conflicts
        if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            res.status = "INFEASIBLE" if status == cp_model.INFEASIBLE else "UNKNOWN"
            break
        value = lambda a, solver=solver: a if isinstance(a, bool) else bool(solver.boolean_value(a))  # noqa: E731
        added = reach_cuts(ctx, value) if lazy else 0
        if added:
            stats["reach_cuts"] += added
            log(f"round {stats['rounds']}: {added} connection cuts")
        else:
            circuit, (ins, outs) = ctx.s.circuit(solver, problem.name), ctx.s.ports(solver)
            missing = [c for c in rows if c not in active
                       and check_steady(circuit, ins, outs, [c], problem.min_high, None, 1, 1)]
            if not missing:
                res.status, res.best = "FEASIBLE", Solution(circuit, ins, outs, 0.0)
                why = check_steady(circuit, ins, outs, rows, problem.min_high, tiling if not tiling.stack else None) \
                    if rows else []
                if why:
                    raise RuntimeError(f"the simulators reject a CP-SAT layout: {why[0]}")
                task = replace(problem, inputs=ins, outputs=outs)
                if problem.waves and not check_layout(task, circuit, box, tiling).ok:
                    raise RuntimeError("the simulators reject the waveforms of a CP-SAT layout")
                break
            for c in missing[:2]:
                active.append(c)
                w = enc.world(f"row{len(active)}", c.inputs)
                enc.steady(w)
                reps = range(len(tiling.reps))
                enc.require(w, {f"{n}@{r}": x for n, x in c.outputs.items() for r in reps}, min_high=problem.min_high)
            log(f"round {stats['rounds']}: {len(missing)} rows fail, now {len(active)} of {len(rows)}")
        b.model.clear_hints()
        for i in range(0 if status == cp_model.UNKNOWN else len(solver.response_proto.solution)):
            b.model.add_hint(b.model.get_bool_var_from_proto_index(i), bool(solver.response_proto.solution[i]))
    stats["rows"] = len(active)
    stats["wall_s"] = round(time.monotonic() - t0, 3)
    return res


def cuts_off(circuit: Circuit, problem: Problem, box: Coord, tiling: Tiling | None = None,
             cuts: Sequence[str] | None = None, random_sets: int = 20, seed: int = 0) -> list[str]:
    """Names of the cuts that a known solution violates (must be empty). Connection cuts are tried on random
    cell sets and on every ball around an input, not only on the sets the loop would pick."""
    import random
    tiling = tiling or single(box)
    dom = {v: [circuit.get(v)] for v in product(*(range(n) for n in box))}
    rng, bad = random.Random(seed), []

    def feasible(post: Callable[[CutContext], Any]) -> bool:
        s = Structure(Builder(), tiling, (), dom, problem.inputs, problem.outputs, prune=False)
        ctx = CutContext(Encoder(s, None, problem.is_binary()), problem)
        post(ctx)
        return cp_model.CpSolver().solve(s.b.model) in (cp_model.OPTIMAL, cp_model.FEASIBLE)

    for name in (REGISTRY if cuts is None else cuts):
        if not feasible(REGISTRY[name].post):
            bad.append(name)

    def all_sets(ctx: CutContext) -> None:
        sites = ctx.s.sites
        near = lambda v, r: {q for q in sites if sum(abs(a - b) for a, b in zip(q[1], v)) <= r}  # noqa: E731
        for out, sources in ctx.dependences:
            sets = [near(p.coord, r) for p in problem.inputs for r in range(sum(box))]
            sets += [{q for q in sites if rng.random() < rng.choice((.2, .5, .8))} for _ in range(random_sets)]
            for inside in sets:
                post_reach_cut(ctx, out, sources, inside)

    return bad + ([] if feasible(all_sets) else ["reach"])


__all__ = ["REGISTRY", "Cut", "CutContext", "CutResult", "cuts_off", "latency_lower_bound", "min_state_parts",
           "min_torches", "reach_cuts", "register", "signal_dependences", "solve_with_cuts"]
