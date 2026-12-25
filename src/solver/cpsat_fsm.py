"""Sequential circuits in CP-SAT: a state machine becomes resting states and waveforms.

A state q has no prescribed place in the circuit. Its signal pattern S*(q) is unknown and is found together
with the layout: a world that is its own successor while the inputs rest or, for a pulse that runs around a
ring, a cycle of worlds. A transition starts from S*(q), plays a waveform and must end exactly in S*(q').

One pulse width would invite circuits that only work with that width, so a transition is a *family*: all
widths act on the same layout. The worlds of the longest pulse are shared, each width only adds the stretch
after its falling edge. With ``held=True`` the circuit must also come to rest while the pulse is still on;
from there one more stretch covers every longer pulse at once.

Copies in a stack are kept apart in one of two ways. A periodic ``Tiling`` forbids signal paths between
copies altogether, so whatever a neighbour does is irrelevant. ``stack_problem`` with a ``finite_stack``
allows paths and simulates the neighbours instead: they rest, switch alone, together or shortly after.

This module only builds ``Problem``s; the encoding, the solver loop and the replay of every solution in both
simulators live in ``cpsat_physics``. Input edges fall on even game ticks there. Odd widths, late inputs and
arbitrary sequences are the business of ``src.verifier``, which has to confirm every result.
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import product
from typing import Any

from ..core.circuit import Circuit
from ..core.spec import CircuitSpec, PhysicsConfig, PortSpec, UnsatDiagnosticReport
from ..core.types import BlockType, Coord
from ..verifier.unsat_diagnoser import ConstraintGroup, diagnose
from .cpsat_lattice import Tiling, single
from .cpsat_physics import (PALETTE_BASIC, Builder, Encoder, Problem, RestState, Solution, Structure, SynthesisResult,
                            WaveCase, palette_states, post_problem, synthesize)
from .lns import solution_from_circuit


# ------------------------------------------------------------------------------------------------
# state machine -> problem
# ------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Pulse:
    """A pulse on ``port``, of any width listed, leads from ``start`` to ``end`` at most ``settle_gt`` after
    its falling edge. ``static`` inputs are set ``lead_gt`` before the pulse and released after it has
    settled, which must not disturb the state either."""

    start: str
    end: str
    port: str
    widths_gt: tuple[int, ...]
    settle_gt: int
    high: int = 15
    static: Mapping[str, int] = field(default_factory=dict)
    lead_gt: int = 4


def _rt(gt: int, what: str) -> int:
    if gt % 2:
        raise ValueError(f"{what} of {gt} gt: inputs change on even game ticks only, leave odd ones to the verifier")
    return gt // 2


def fsm_problem(inputs: Sequence[PortSpec], outputs: Sequence[PortSpec], states: Mapping[str, RestState],
                pulses: Iterable[Pulse], held: bool = False, name: str = "fsm", min_high: int = 1) -> Problem:
    """``held`` replaces the longest width of each family by "this wide or wider"."""
    states = dict(states)
    waves: list[WaveCase] = []
    for p in pulses:
        rest, end = states[p.start].inputs, states[p.end].inputs
        before = {**rest, **p.static}
        high = {**before, p.port: p.high}
        lead = [before] * (_rt(p.lead_gt, "lead") if p.static else 0)
        settle = _rt(p.settle_gt, "settling time")
        after = [{**end, **p.static}] * (settle + 1)
        if p.static:
            after = [*after[1:], *[end] * (settle + 1)]
        widths = sorted(_rt(w, "pulse width") for w in p.widths_gt)
        if held:
            tag = f"{p.start} with " + ", ".join(f"{k}={v}" for k, v in sorted(high.items()) if v != rest.get(k))
            states[tag] = RestState(high)
            waves += [WaveCase(p.start, (*lead, *[high] * (widths.pop() + 1)), end=tag),
                      WaveCase(tag, tuple(after), end=p.end)]
        waves += [WaveCase(p.start, (*lead, *[high] * w, *after), end=p.end) for w in widths]
    return Problem(list(inputs), list(outputs), waves=waves, states=states, name=name, min_high=min_high)


def problem_from_spec(spec: CircuitSpec, held: bool = False) -> Problem:
    """The ``fsm`` section of a task file. Several ``input_waveforms`` of a transition are alternatives,
    each with its own widths. ``memory_mode: limit_cycle(8)`` makes every state a cycle of 8 game ticks;
    without a number ``limit_cycle_period`` counts. A fixed point is a cycle of any period."""
    fsm = spec.fsm
    if fsm is None:
        raise ValueError(f"{spec.name} has no fsm section, use Problem.from_spec")
    mode = re.fullmatch(r"fixed_point|limit_cycle(?:\((\d+)\))?", fsm.memory_mode)
    if mode is None:
        raise ValueError(f"unknown memory_mode {fsm.memory_mode!r}")
    period = 1 if mode[0] == "fixed_point" else _rt(int(mode[1] or fsm.limit_cycle_period), "limit cycle")
    hold = {p.name: fsm.hold_inputs.get(p.name, 0) for p in spec.ports.inputs}
    states = {q: RestState(hold, fsm.outputs.get(q, {}), period) for q in fsm.states}
    pulses = []
    for t in fsm.transitions:
        for w in t.input_waveforms:
            if w.low_value != hold[w.port]:
                raise ValueError(f"{w.port} rests at {hold[w.port]}, a pulse cannot start from {w.low_value}")
            pulses.append(Pulse(t.from_state, t.to_state, w.port, tuple(w.pulse_widths_gt), w.max_settle_gt,
                                w.high_value, t.static_inputs or {}))
    return fsm_problem(spec.ports.inputs, spec.ports.outputs, states, pulses, held, spec.name)


def stack_problem(p: Problem, copies: int = 2, stagger_gt: Sequence[int] = (0, 4)) -> Problem:
    """The same task for ``copies`` modules side by side, to be used with ``finite_stack``. Every combination
    of states occurs. From each, one copy switches while the others rest, or two adjacent copies perform the
    same transition, the second one ``stagger_gt`` later."""
    if any(s.period_rt > 1 for s in p.states.values()):
        raise ValueError("cycles in neighbouring copies have no common period, use a periodic tiling")
    tag = "|".join
    at = lambda m, k: {f"{n}@{k}": x for n, x in m.items()}  # noqa: E731
    by_start = {q: [w for w in p.waves if w.start == q] for q in p.states}
    states: dict[str, RestState] = {}
    waves: list[WaveCase] = []

    def join(qs: tuple[str, ...], moves: Mapping[int, tuple[WaveCase, int]]) -> WaveCase:
        n = max(late + len(w.waveform) for w, late in moves.values())
        steps: list[dict[str, int]] = [{} for _ in range(n)]
        wants: list[dict[str, int]] = [{} for _ in range(n)]
        for k, q in enumerate(qs):
            w, late = moves.get(k, (WaveCase(q, (p.states[q].inputs,)), 0))
            for i in range(n):
                j = i - late
                steps[i].update(at(p.states[q].inputs if j < 0 else w.waveform[min(j, len(w.waveform) - 1)], k))
                wants[i].update(at((w.expect[j] if 0 <= j < len(w.expect) else None) or {}, k))
        done = tag(moves[k][0].end if k in moves else q for k, q in enumerate(qs))
        return WaveCase(tag(qs), tuple(steps), tuple(w or None for w in wants), done)

    for qs in product(p.states, repeat=copies):
        states[tag(qs)] = RestState({n: x for k, q in enumerate(qs) for n, x in at(p.states[q].inputs, k).items()},
                                    {n: x for k, q in enumerate(qs) for n, x in at(p.states[q].outputs, k).items()})
        waves += [join(qs, {k: (w, 0)}) for k, q in enumerate(qs) for w in by_start[q]]
        for k in range(copies - 1):
            for a, b in product(by_start[qs[k]], by_start[qs[k + 1]]):
                if a.waveform == b.waveform:
                    waves += [join(qs, {k: (a, 0), k + 1: (b, _rt(s, "stagger"))}) for s in stagger_gt]
    return Problem(p.inputs, p.outputs, waves=waves, states=states, name=f"{p.name} x{copies}", min_high=p.min_high)


# ------------------------------------------------------------------------------------------------
# finished and partly finished layouts
# ------------------------------------------------------------------------------------------------
def resynthesize(problem: Problem, layout: Circuit | Solution, box: Coord, free: Iterable[Coord],
                 lattice: Tiling | None = None, palette: Iterable[str] = PALETTE_BASIC, time_limit: float = 60.0,
                 objective: Mapping[str, float] | None = None, race: str = "strict", **options: Any) -> SynthesisResult:
    """Fill the ``free`` voxels anew, everything else stays as it is in ``layout`` (coordinates inside
    ``box``). The present blocks serve as a hint, so a damaged layout is repaired and a working one can only
    get cheaper. ``INFEASIBLE``: no filling from the palette works, or a frozen part has nothing to stand on.

    ``race="strict"`` also accepts layouts whose parts emit pulses of one redstone tick, as long as no
    update order changes the outcome; ``"basic"`` is a smaller model but rules those out."""
    cur = layout if isinstance(layout, Solution) else solution_from_circuit(layout, problem)
    free, states = set(free), palette_states(palette)
    circuit = cur.circuit
    if outside := [c for c in circuit.blocks if any(not 0 <= x < n for x, n in zip(c, box))]:
        raise ValueError(f"blocks outside the box: {sorted(outside)[:4]}")
    if lattice is not None and lattice.box != box:
        raise ValueError("lattice was built for another box")
    domains = {v: list(dict.fromkeys([circuit.get(v), *(states if v in free else ())]))
               for v in product(*(range(n) for n in box))}
    task = replace(problem, inputs=cur.inputs, outputs=cur.outputs)
    # with most blocks given, one presolve pass finds nearly everything and halves the total time
    options["params"] = {"max_presolve_iterations": 1, **(options.get("params") or {})}
    try:
        return synthesize(task, box, lattice, palette, time_limit, objective, cur, domains=domains, race=race,
                          **options)
    except ValueError as e:                    # raised while the model is built: a block or port lost its base
        return SynthesisResult("INFEASIBLE", stats={"reason": str(e)})


def check_layout(problem: Problem, layout: Circuit | Solution, box: Coord, lattice: Tiling | None = None,
                 race: str = "strict", time_limit: float = 60.0, **options: Any) -> SynthesisResult:
    """Does a finished layout meet the problem inside CP-SAT? If so ``result.best.states`` holds the signal
    pattern S*(q) of every state."""
    return resynthesize(problem, layout, box, (), lattice, (), time_limit, race=race, prune=False, workers=1, **options)


# ------------------------------------------------------------------------------------------------
# infeasible tasks
# ------------------------------------------------------------------------------------------------
def diagnose_fsm(problem: Problem, box: Coord, lattice: Tiling | None = None,
                 palette: Iterable[str] = PALETTE_BASIC, *, port_choices: Mapping[str, Iterable[Coord]] | None = None,
                 race: str = "off", max_cost: int | None = None, physics: PhysicsConfig | None = None,
                 time_limit_s: float = 60.0, per_solve_s: float = 10.0) -> UnsatDiagnosticReport:
    """Which demands cannot be met together in this box? They are the states, the waveforms, the positions of
    the ports, the stacking and the size limit ``max_cost`` (number of blocks); each can be left out
    separately. The default ``race="off"`` leaves the fewest layouts out, so its conflicts hold for every
    circuit that does not depend on the update order."""
    lattice, palette = lattice or single(box), tuple(palette)
    choices = {n: tuple(v) for n, v in (port_choices or {}).items()}
    ports = [*problem.inputs, *problem.outputs]
    everywhere = tuple(product(*(range(n) for n in box)))
    groups = [ConstraintGroup(f"port {q.name}", "PORT_FIXED", choices.get(q.name, (q.coord,)), {"port": q.name})
              for q in ports if set(choices.get(q.name, (q.coord,))) != set(everywhere)]
    groups += [ConstraintGroup(f"state {q}", "FIXED_POINT", params={"state": q}) for q in problem.states]
    for i, w in enumerate(problem.waves):
        first = next((k for k, x in enumerate(w.waveform) if x != problem.states[w.start].inputs), 0)
        width = sum(x == w.waveform[first] for x in w.waveform)
        what = ", ".join(f"{n}={x}" for n, x in w.waveform[first].items() if x != problem.states[w.start].inputs.get(n))
        text = f"From {w.start}, {what} for {2 * width} gt must lead to {w.end} after {2 * (len(w.waveform) - 1)} gt."
        groups.append(ConstraintGroup(f"wave {i}", "WAVEFORM_ROBUSTNESS_CONFLICT", detail=text))
    if lattice.translations or lattice.partner:
        text = f"Copies repeat every {', '.join(map(str, lattice.translations))} and may not exchange signals."
        groups.append(ConstraintGroup("stacking", "LATTICE_ISOLATION", lattice.translations, detail=text))
    if max_cost is not None:
        groups.append(ConstraintGroup("size", "VOLUME_BOUND", params={"limit": max_cost}))

    def build(active: frozenset[str]) -> Any:
        b = Builder()
        spots = {q.name: choices.get(q.name, (q.coord,)) if f"port {q.name}" in active else everywhere for q in ports}
        s = Structure(b, lattice if "stacking" in active or lattice.stack else single(box), palette,
                      inputs=problem.inputs, outputs=problem.outputs, port_choices=spots, physics=physics)
        states = {q: r for q, r in problem.states.items() if f"state {q}" in active}
        waves = [w for i, w in enumerate(problem.waves)
                 if f"wave {i}" in active and w.start in states and (w.end is None or w.end in states)]
        post_problem(Encoder(s, binary=problem.is_binary()), replace(problem, states=states, waves=waves), race)
        if "size" in active:
            b.model.add(sum(1 - s.x[v][a] for v in s.voxels for a in s.dom[v]
                            if a.block_type is BlockType.AIR and not isinstance(s.x[v][a], bool)) <= max_cost)
        return b.model

    return diagnose(build, groups, problem.name, lattice.cell_volume(), time_limit_s, per_solve_s)
