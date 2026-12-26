"""Benchmarks 2.1 and 2.2: combinational modules synthesised by CP-SAT from an empty box.

No block, wire or gate structure is given to the solver, only the truth table, the box, the way copies are
stacked and the faces on which ports may sit. The slow tests redo the searches and store what they find in
``results/phase2``; the quick tests re-verify the stored files without a solver.

Why a carry needs two redstone ticks (single-rail inputs, any size)
-------------------------------------------------------------------
Look at the outputs one redstone tick after leaving the resting state of input (0,0) for (1,0), (0,1) and
(1,1). Parts that do not see an input directly still show what they showed at rest, the same in all three
cases, so every level they contribute is a constant. The output is a maximum (dust, block power) over
such constants, over the inputs themselves, and over parts that see inputs through wires only:

* an input wired straight to the output lights it for (1,0) or (0,1) already;
* a torch lit under (1,1) has a host without any power and is lit under (1,0) as well;
* a repeater is locked by diodes only, so its lock is one of the constants. Locked, it shows a constant;
  unlocked, it is on under (1,1) because of a rear signal from A, from B or a constant, and that signal
  alone switches it on under (1,0) or (0,1);
* a comparator computes ``rear - side`` or ``rear if rear >= side``: growing in the rear, falling in the
  side level. Its rear level under (1,1) is the maximum over wires from A, wires from B and constants, so
  one of (1,0), (0,1) gives the same rear level, and a side level that is no larger. The output there is
  at least as strong.

So whatever lights the output for (1,1) also lights it for (1,0) or (0,1): no AND after one redstone tick.
The argument covers circuits that do not depend on update order. ``test_carry_needs_two_ticks`` confirms it
by exhaustive search in a small box. With both polarities of each input the carry is one torch.
"""
from __future__ import annotations

import json
from itertools import product
from pathlib import Path

import pytest

from src.core import BlockType, Circuit, PortSpec
from src.core.spec import CircuitSpec, LatticeSpec, PortsSpec, TruthTableRow
from src.solver.cpsat_lattice import Placement, Tiling, periodic, single, tiling_from_spec
from src.solver.cpsat_physics import (PALETTE_FULL, Problem, RestState, Solution, SteadyCase, WaveCase, check_steady,
                                      check_waves, exact_latency_problem, half_box, synthesize,
                                      verify_fixed_circuit_in_cpsat)
from src.solver.lns import circuit_cost, compress, ports_from_metadata

RESULTS = Path(__file__).resolve().parents[1] / "results" / "phase2"
ON = 15


def table(inputs: str, outputs: str, fn, max_rt: int) -> Problem:
    """Binary truth table; all ports sit on dust. ``fn`` maps input bits to output bits."""
    port = lambda n: PortSpec(name=n, coord=(0, 0, 0), allowed_blocks=[BlockType.DUST])  # noqa: E731
    ins, outs = inputs.split(), outputs.split()
    rows = [SteadyCase({n: ON * b for n, b in zip(ins, bits)}, {n: ON * int(b) for n, b in zip(outs, fn(*bits))}, max_rt)
            for bits in product((0, 1), repeat=len(ins))]
    return Problem([port(n) for n in ins], [port(n) for n in outs], rows, swappable=[("A", "B")] if "A" in ins else [])


def half_adder(max_rt: int) -> Problem:
    return table("A B", "S C", lambda a, b: (a ^ b, a & b), max_rt)


def xor(max_rt: int) -> Problem:
    return table("A B", "S", lambda a, b: (a ^ b,), max_rt)


def carry(max_rt: int) -> Problem:
    return table("A B", "C", lambda a, b: (a & b,), max_rt)


def decoder(max_rt: int) -> Problem:
    return table("A B", "Y0 Y1 Y2 Y3", lambda a, b: tuple(int(a + 2 * b == k) for k in range(4)), max_rt)


def dual_rail_half_adder() -> Problem:
    p = half_adder(1)
    p.inputs += [p.inputs[0].model_copy(update={"name": n}) for n in ("NA", "NB")]
    p.steady = [SteadyCase({**r.inputs, "NA": ON - r.inputs["A"], "NB": ON - r.inputs["B"]}, r.outputs, 1) for r in p.steady]
    p.swappable = []
    return p


def anywhere(p: Problem, tiling: Tiling) -> dict[str, list]:
    return {q.name: list(tiling.voxels()) for q in (*p.inputs, *p.outputs)}


def on_ends(p: Problem, tiling: Tiling) -> dict[str, list]:
    """Ports on the two z faces, which stay reachable when modules are stacked along x."""
    return {q.name: [v for v in tiling.voxels() if v[2] in (0, tiling.box[2] - 1)] for q in (*p.inputs, *p.outputs)}


def store(name: str, sol: Solution, p: Problem, tiling: Tiling, **info) -> None:
    """Keep the cheapest version of a result."""
    path = RESULTS / f"{name}.json"
    cost = circuit_cost(sol.circuit)
    if path.exists() and json.loads(path.read_text())["metadata"]["cost"] <= cost:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(box=tiling.box, translations=tiling.translations, cost=cost, volume=tiling.cell_volume(),
                max_rt=max(r.max_rt for r in p.steady), rows=[[r.inputs, r.outputs] for r in p.steady], **info)
    if tiling.partner:
        meta["partner"] = [tiling.partner.sx, tiling.partner.sz, tiling.partner.offset]
    c = sol.to_circuit(**meta)
    c.name = name
    path.write_text(c.to_json() + "\n")


# ------------------------------------------------------------------------------------------------
# quick: stored results
# ------------------------------------------------------------------------------------------------
SAVED = sorted(RESULTS.glob("*.json"))


def load(path: Path):
    c = Circuit.from_json(path.read_text())
    m = c.metadata
    partner = Placement(m["partner"][0], m["partner"][1], tuple(m["partner"][2])) if "partner" in m else None
    til = Tiling(tuple(m["box"]), tuple(tuple(t) for t in m["translations"]), partner)
    ins, outs = ports_from_metadata(c)
    return c, til, ins, outs, [SteadyCase(i, o, m["max_rt"]) for i, o in m["rows"]]


def test_benchmarks_are_stored():
    names = {p.stem for p in SAVED}
    assert any(n.startswith("half_adder_2wide") for n in names)
    assert any(n.startswith("xor_2wide") for n in names)


@pytest.mark.parametrize("path", SAVED, ids=lambda p: p.stem)
def test_stored_result(path):
    """Full truth table, every switch between rows, latency, neighbours on independent inputs, module at the
    end of a stack, several world positions; and no signal path between copies."""
    c, til, ins, outs, rows = load(path)
    periodic_world = bool(til.translations)
    assert check_steady(c, ins, outs, rows, tiling=til if periodic_world else None, ends=periodic_world) == []
    tr = verify_fixed_circuit_in_cpsat(c, ins, {p.name: [0, 0, ON] for p in ins}, 3, tiling=til)
    assert tr.status == "OK", "copies are coupled"
    assert circuit_cost(c) == c.metadata["cost"]


# ------------------------------------------------------------------------------------------------
# quick: small searches
# ------------------------------------------------------------------------------------------------
def test_xor_in_one_tick():
    """The sum output is possible within one redstone tick."""
    til = single((3, 2, 4))
    p = xor(1)
    r = synthesize(p, til.box, til, port_choices=anywhere(p, til), objective=None, time_limit=100)
    assert r.ok


def test_synthesis_from_a_spec():
    """Inverter as a ``CircuitSpec``, stacked without gaps, latency before parts before blocks."""
    dust = [BlockType.DUST]
    spec = CircuitSpec(name="inverter", lattice=LatticeSpec(type="lattice_1d", basis=[(2, 0, 0)]), max_ticks=6,
                       ports=PortsSpec(inputs=[PortSpec(name="A", coord=(0, 1, 0), allowed_blocks=dust)],
                                       outputs=[PortSpec(name="Q", coord=(1, 1, 2), allowed_blocks=dust)]),
                       truth_table=[TruthTableRow(inputs={"A": x}, outputs={"Q": ON - x}) for x in (0, ON)])
    box = (2, 3, 3)
    saved = []
    r = synthesize(spec, box, tiling_from_spec(spec.lattice, box), on_solution=saved.append, time_limit=60,
                   objective={"max_latency_rt": 10_000, "component_count": 100, "block_count": 1})
    assert r.status == "OPTIMAL" and r.bound == r.best.objective and saved[-1] is r.best
    assert r.best.objective // 10_000 == 1                                          # one redstone tick
    objectives = [s.objective for s in saved]
    assert objectives == sorted(objectives, reverse=True)


def test_smallest_and_gate_is_proven():
    """Cheapest 2-tick AND in a 2x3x3 box, with proof."""
    til = single((2, 3, 3))
    p = carry(2)
    ports = anywhere(p, til)
    ports["C"] = half_box(ports["C"], til.box)
    r = synthesize(p, til.box, til, port_choices=ports, time_limit=100)
    assert r.status == "OPTIMAL" and r.best.objective == circuit_cost(r.best.circuit) == 84


def test_lns_shrinks_a_wasteful_delay_line():
    """Waveform problem: the output repeats the input exactly 3 redstone ticks later."""
    port = lambda n: PortSpec(name=n, coord=(0, 0, 0), allowed_blocks=[BlockType.DUST])  # noqa: E731
    rests = {0: RestState({"I": 0}, {"O": 0}), ON: RestState({"I": ON}, {"O": ON})}
    waves = [WaveCase(str(x), ({"I": y},) * 4, ({"O": x},) * 3 + ({"O": y},), str(y)) for x, y in ((0, ON), (ON, 0))]
    p = Problem([port("I")], [port("O")], waves=waves, states={str(k): v for k, v in rests.items()})
    til = single((2, 2, 5))
    r = synthesize(p, til.box, til, port_choices=anywhere(p, til), objective=None, time_limit=60)
    assert r.ok
    q = compress(p, r.best, til.box, 8, window=(2, 2, 3), window_time=3, free_ports=True)
    assert q.box[2] < 5 or q.cost < circuit_cost(r.best.circuit)
    moved = Problem(q.best.inputs, q.best.outputs, waves=waves, states=p.states)
    assert check_waves(q.best.circuit, moved, q.best.states) == []


@pytest.mark.slow
def test_lns_shrinks_a_wasteful_xor():
    til = single((3, 2, 5))
    p = xor(2)
    r = synthesize(p, til.box, til, port_choices=anywhere(p, til), objective=None, time_limit=60)
    assert r.ok
    q = compress(p, r.best, til.box, 60, window=(3, 2, 3), window_time=10, free_ports=True)
    assert q.cost < circuit_cost(r.best.circuit) and q.box[2] < 5
    assert check_steady(q.best.circuit, q.best.inputs, q.best.outputs, p.steady) == []


# ------------------------------------------------------------------------------------------------
# slow: proofs and benchmark searches
# ------------------------------------------------------------------------------------------------
@pytest.mark.slow
@pytest.mark.parametrize("box, spot", [((2, 3, 3), None), ((3, 2, 4), None)] + [
    ((3, 3, 3), (x, y, z)) for x in (0, 1) for y in (1, 2) for z in (0, 1)])
def test_carry_needs_two_ticks(box, spot):
    """No layout in the box shows the carry one redstone tick after leaving the resting state of (0,0), whatever
    it does later or from other states. Covers every layout, with or without feedback, whose behaviour does
    not depend on the update order.

    The largest box is split by the place of the output, which together cover its half box: in one piece the
    solver had no answer after 50 minutes. No output fits on the bottom layer, so that layer goes along."""
    til = single(box)
    p = exact_latency_problem(carry(1), 1)
    p.waves = [w for w in p.waves if w.start == "row0"]
    p.states = {"row0": p.states["row0"]}
    ports = anywhere(p, til)
    ports["C"] = half_box(ports["C"], box)
    if spot:
        ports["C"] = [(x, y, z) for x, y, z in ports["C"] if (x, z) == (spot[0], spot[2]) and y in (0, spot[1])]
        assert spot in ports["C"]
    r = synthesize(p, box, til, palette=PALETTE_FULL, port_choices=ports, objective=None, race="off", workers=2,
                   time_limit=3000)
    assert r.status == "INFEASIBLE"


@pytest.mark.slow
def test_dual_rail_half_adder_in_one_tick():
    til = single((3, 3, 4))
    p = dual_rail_half_adder()
    r = synthesize(p, til.box, til, port_choices=anywhere(p, til), objective=None, time_limit=600)
    assert r.ok
    store("half_adder_dual_rail_1rt", r.best, p, til, solve_s=r.stats["wall_s"])


#: Copies sit side by side without a gap in a module two blocks wide, so a cell next to a part along x belongs to
#: the neighbour as well as to the module: comparators get no usable side input there, torches do the logic.
#: Leaving comparators out and keeping dust runs short only narrows the search; every hit is checked in full.
TORCHES = ("SOLID", "GLASS", "DUST", "TORCH")
TORCHES_AND_REPEATERS = (*TORCHES, "REPEATER:1")


def search_two_wide(p: Problem, box, palette, ports, cutoff: float, seeds: int = 12):
    """Solve times scatter by more than a factor of 20 between seeds, so restart rather than wait. The hit is
    then solved again, starting from itself, with the demand that it also works at the open end of a stack."""
    til = periodic(box, (2, 0, 0))
    how = dict(palette=palette, port_choices=ports(p, til), objective=None, max_run=4)
    spent = 0.0
    for seed in range(1, seeds + 1):
        r = synthesize(p, box, til, **how, workers=1, seed=seed, time_limit=cutoff)
        spent += r.stats["wall_s"]
        if r.ok:
            q = synthesize(p, box, til, **how, workers=2, hints=r.best, ends=True, time_limit=600)
            assert q.ok
            return q.best, til, dict(search_s=round(spent, 1), seed=seed, cutoff_s=cutoff, workers=1,
                                     conflicts=r.stats["conflicts"])
        assert r.status == "UNKNOWN"
    pytest.fail(f"nothing found with {seeds} seeds in {spent:.0f} s")


@pytest.mark.slow
def test_benchmark_2_1_half_adder_two_wide():
    """Half adder in a 2-wide slice, repeated every 2 blocks along x, no signal path between copies. Found from
    an empty box, then compressed by re-solving windows of it."""
    p = half_adder(3)
    first, til, info = search_two_wide(p, (2, 5, 5), TORCHES, on_ends, 300)
    q = compress(p, first, til.box, 900, tiling_for=lambda b: periodic(b, (2, 0, 0)), palette=TORCHES_AND_REPEATERS,
                 window=(2, 4, 3), window_time=100, seam=2, free_ports=True, max_run=4, ends=True,
                 port_spots=lambda n, v, b: v[2] in (0, b[2] - 1))
    store(f"half_adder_2wide_{'x'.join(map(str, q.box))}", q.best, p, periodic(q.box, (2, 0, 0)),
          found_by="CP-SAT 2x5x5 from an empty box, then LNS", window_optimal=q.window_optimal, **info)
    assert q.cost <= circuit_cost(first.circuit)


@pytest.mark.slow
def test_benchmark_2_2_xor_two_wide():
    p = xor(2)
    best, til, info = search_two_wide(p, (2, 4, 4), TORCHES_AND_REPEATERS, anywhere, 120)
    store("xor_2wide_2x4x4", best, p, til, found_by="CP-SAT from an empty box", **info)


@pytest.mark.slow
@pytest.mark.parametrize("box", [(2, 2, 7), (2, 3, 5), (2, 5, 3), (2, 7, 2), (2, 15, 1)])
def test_xor_two_wide_needs_32_cells(box):
    """2x4x4 is the smallest 2-wide box for a stackable XOR within 3 redstone ticks: every box with a smaller
    cross-section fits into one of these. (In a box one block high there is no dust, hence no port.)
    Full palette, dust ports anywhere, no feedback, exact levels."""
    p = xor(3)
    til = periodic(box, (2, 0, 0))
    ports = anywhere(p, til)
    ports["S"] = half_box(ports["S"], box)
    r = synthesize(p, box, til, palette=PALETTE_FULL, port_choices=ports, objective=None, time_limit=1200, workers=2)
    assert r.status == "INFEASIBLE"


@pytest.mark.slow
@pytest.mark.parametrize("box", [(2, 4, 5), (2, 5, 4), (2, 3, 6), (2, 3, 7), (2, 7, 3), (2, 2, 8), (2, 2, 9),
                                 (2, 2, 10), (2, 2, 11), (2, 11, 2), (2, 23, 1)])
def test_half_adder_two_wide_needs_48_cells(box):
    """Within its class the stored 2x4x6 half adder has the smallest possible volume. The class: torches, delay-1
    repeaters, dust, solid and glass; dust ports on the z faces; 3 redstone ticks without feedback; powered
    dust at most 4 steps from its source. Boxes below 32 cells are excluded by the XOR proof above; a box here
    covers all lower ones of the same depth."""
    p = half_adder(3)
    til = periodic(box, (2, 0, 0))
    ports = on_ends(p, til)
    ports["S"] = half_box(ports["S"], box)
    r = synthesize(p, box, til, palette=TORCHES_AND_REPEATERS, port_choices=ports, objective=None, max_run=4,
                   time_limit=3600, workers=2)
    assert r.status == "INFEASIBLE"
