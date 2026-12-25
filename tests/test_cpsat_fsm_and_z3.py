"""Phase 3: circuits with memory. State machines in CP-SAT, and proofs for the finished modules.

``data/tff_3wide.json`` is a T flip-flop that the netlist search and place-and-route found from an empty box.
CP-SAT is used here to check it, to rebuild parts of it and to synthesise smaller circuits on its own.
"""
from __future__ import annotations

from dataclasses import replace
from itertools import product
from pathlib import Path

import pytest

from src.core import BlockType, Circuit, PortSpec
from src.core.spec import CircuitSpec
from src.core.types import TIMED
from src.lattice.quotient import Lattice, isolation_check, tiled_simulation_check
from src.meta_agent.task import Task
from src.physics.adversarial import (Attacker, Engine, attack_pulsed, integrator_reference, latch_reference,
                                     toggle_reference)
from src.solver.anneal import Found
from src.solver.cpsat_fsm import (Pulse, check_layout, diagnose_fsm, fsm_problem, problem_from_spec, resynthesize,
                                  stack_problem)
from src.solver.cpsat_lattice import finite_stack, periodic
from src.solver.cpsat_physics import RestState, synthesize
from src.solver.lns import ports_from_metadata
from src.verifier import explicit as ex
from src.verifier import z3_closure as zc

DATA = Path(__file__).parent / "data"
ROOT = Path(__file__).parents[1]
ON = 15
Q_BY_STATE = {0: {"Q": ex.is_off}, 1: {"Q": ex.is_on}}
LOGIC = ("SOLID", "DUST", "TORCH", "REPEATER:1")

TFF = Circuit.from_json((DATA / "tff_3wide.json").read_text())
CLK, Q = ports_from_metadata(TFF)
BOX, PITCH = (3, 4, 6), (3, 0, 0)
STACK = periodic(BOX, PITCH)


def free_port(name: str) -> PortSpec:
    return PortSpec(name=name, coord=(0, 0, 0), allowed_blocks=[BlockType.DUST])


def two_states(hold: dict[str, int], **kw) -> dict[str, RestState]:
    return {"S0": RestState(hold, {"Q": 0}, **kw), "S1": RestState(hold, {"Q": ON}, **kw)}


def toggle(widths=(4, 6, 10, 20), settle=12, held=False, ports=(CLK, Q)):
    pulses = [Pulse(a, b, "CLK", tuple(widths), settle) for a, b in (("S0", "S1"), ("S1", "S0"))]
    return fsm_problem(*ports, two_states({"CLK": 0}), pulses, held, "tff")


def set_reset(widths=(4,), settle=8, held=True):
    pulses = [Pulse(a, b, port, widths, settle) for port, b in (("S", "S1"), ("R", "S0")) for a in ("S0", "S1")]
    ports = [free_port("S"), free_port("R")], [free_port("Q")]
    return fsm_problem(*ports, two_states({"S": 0, "R": 0}), pulses, held, "sr_latch")


def above_floor(p, box) -> dict[str, list]:
    cells = [v for v in product(*(range(n) for n in box)) if v[1] > 0]
    return {q.name: cells for q in (*p.inputs, *p.outputs)}


def without(c: Circuit, *cells) -> Circuit:
    return Circuit(name=c.name, blocks={v: b for v, b in c.blocks.items() if v not in cells}, metadata=c.metadata)


# ------------------------------------------------------------------------------------------------
# finished layouts inside CP-SAT
# ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("held", [False, True])
def test_tff_holds_two_states(held):
    """All pulse widths end in the same resting pattern, in an endless stack, under the strict race rule."""
    r = check_layout(toggle(held=held), TFF, BOX, STACK)
    assert r.ok, r.status
    s = r.best.states
    assert s["S0"][Q[0].coord] == 0 < s["S1"][Q[0].coord]
    parts = [v for v, b in TFF.blocks.items() if b.block_type in (BlockType.TORCH, BlockType.REPEATER)]
    assert any(s["S0"][v] != s["S1"][v] for v in parts)


@pytest.mark.parametrize("cell", [(1, 1, 1), (1, 2, 3), (2, 3, 3), (0, 3, 4)], ids=str)
def test_broken_tff_is_rejected(cell):
    """The last one leaves a module that works alone but touches its neighbour."""
    broken = without(TFF, cell)
    alone = ex.check(broken, CLK, Q, ex.toggle_env("CLK", Q_BY_STATE, (4, 20), 12, 12)).ok
    apart = isolation_check(broken, CLK, Q, Lattice([PITCH])).ok
    assert (alone, apart) == ((True, False) if cell == (0, 3, 4) else (False, True))
    assert check_layout(toggle((4, 10)), broken, BOX, STACK).status == "INFEASIBLE"
    assert check_layout(toggle((4, 10)), broken, BOX).ok == alone


def test_limits_of_the_tff_are_seen():
    assert check_layout(toggle((2, 4)), TFF, BOX, STACK).status == "INFEASIBLE"               # too short a pulse
    assert check_layout(toggle((4,), settle=2), TFF, BOX, STACK).status == "INFEASIBLE"      # too little time
    with pytest.raises(ValueError, match="even game ticks"):
        toggle((3,))


def test_neighbours_that_switch():
    """The other way to look at isolation: two copies with their own clocks, every pair of states, one switching
    alone, both at once or 4 gt apart. Laid end to end instead of side by side the same module interferes."""
    p = stack_problem(toggle((4,)), 2)
    assert len(p.states) == 4 and len(p.waves) == 4 * (2 + 2)
    assert check_layout(p, TFF, BOX, finite_stack(BOX, PITCH, 2), race="basic").ok
    assert check_layout(p, TFF, BOX, finite_stack(BOX, (0, 0, 6), 2), race="basic").status == "INFEASIBLE"
    assert not isolation_check(TFF, CLK, Q, Lattice([(0, 0, 6)])).ok


def test_inputs_that_accompany_a_pulse():
    """Repeater as a data latch: E=15 locks it, a low pulse on E lets D through; D may do anything afterwards."""
    latch = Circuit.from_layers(["## ## ##\n## ## ##\n## ## ##", ".. ++ ..\n.. 1v ..\n++ 1> ++"])
    ins = [PortSpec(name="D", coord=(0, 1, 2)), PortSpec(name="E", coord=(1, 1, 0))]
    outs = [PortSpec(name="Q", coord=(2, 1, 2))]

    def writes(flip: int):
        pulses = [Pulse(a, f"S{d}", "E", (4, 10), 6, 0, {"D": ON * (d ^ flip)}) for a in ("S0", "S1") for d in (0, 1)]
        return fsm_problem(ins, outs, two_states({"D": 0, "E": ON}), pulses)
    assert check_layout(writes(0), latch, (3, 2, 3)).ok
    assert check_layout(writes(1), latch, (3, 2, 3)).status == "INFEASIBLE"


# ------------------------------------------------------------------------------------------------
# task files, limit cycles
# ------------------------------------------------------------------------------------------------
def spec_of(name: str, mode: str, ins, outs, widths, settle, **fsm) -> CircuitSpec:
    wave = [{"port": ins[0].name, "pulse_widths_gt": list(widths), "max_settle_gt": settle}]
    base = dict(states=["S0", "S1"], hold_inputs={ins[0].name: 0}, outputs={"S0": {"Q": 0}, "S1": {"Q": ON}},
                transitions=[{"from": "S0", "to": "S1", "input_waveforms": wave}])
    base["transitions"] += [{"from": "S1", "to": "S0", "input_waveforms": wave}] if mode == "sequential_fsm" else []
    return CircuitSpec(name=name, mode=mode, ports={"inputs": ins, "outputs": outs}, fsm={**base, **fsm})


def test_tff_from_a_task_file(tmp_path):
    spec_of("tff", "sequential_fsm", CLK, Q, (4, 6, 10, 20), 12).to_yaml(tmp_path / "tff.yaml")
    spec = CircuitSpec.from_yaml(tmp_path / "tff.yaml")
    p = problem_from_spec(spec)
    assert (p.states, p.waves) == (toggle().states, toggle().waves)
    assert check_layout(p, TFF, BOX, STACK, race="basic").ok
    assert zc.prove_fsm(TFF, spec).ok


def test_pulse_running_in_a_ring():
    """Four repeaters in a ring store a bit as a running pulse. The resting pattern is a cycle of 8 gt."""
    ring = Circuit.from_layers(["## ## ##\n## .. ##\n## ## ##", "++ 1> ++\n1^ .. 1v\n++ 1< ++"])
    ins, outs = [PortSpec(name="IN", coord=(0, 1, 0))], [PortSpec(name="Q", coord=(2, 1, 2))]

    def run(widths, mode):
        return check_layout(problem_from_spec(spec_of("ring", "limit_cycle", ins, outs, widths, 8, memory_mode=mode)),
                            ring, (3, 2, 3))
    r = run((4,), "limit_cycle(8)")
    assert r.ok
    off, on = ([r.best.states[f"{q}{k}"][outs[0].coord] for k in ("", "~1", "~2", "~3")] for q in ("S0", "S1"))
    assert off == [0] * 4 and sorted(on) == [0, 0, ON, ON]
    assert run((4,), "fixed_point").status == "INFEASIBLE"
    assert run((4,), "limit_cycle(6)").status == "INFEASIBLE"
    assert run((4, 6), "limit_cycle(8)").status == "INFEASIBLE"           # the pulse keeps its width for ever
    with pytest.raises(ValueError, match="memory_mode"):
        run((4,), "spiral")


# ------------------------------------------------------------------------------------------------
# search
# ------------------------------------------------------------------------------------------------
def test_missing_part_of_the_tff_is_found_again():
    """Eight voxels in the middle are emptied and filled anew; everything around them stays."""
    window = set(product((1, 2), (1, 2), (1, 2)))
    lost = [v for v in window if v in TFF.blocks]
    assert len(lost) >= 6
    r = resynthesize(toggle((4, 10), held=True), without(TFF, *lost), BOX, window, STACK,
                     (*LOGIC, "GLASS", "REPEATER:2"), time_limit=100, objective={"block_count": 1}, race="basic",
                     workers=1)
    assert r.status == "OPTIMAL" and r.best.objective <= len(TFF.blocks)
    c = r.best.circuit
    assert ex.check(c, CLK, Q, ex.toggle_env("CLK", Q_BY_STATE, (4, 30), 12, 12)).ok
    assert isolation_check(c, CLK, Q, Lattice([PITCH])).ok


def test_sr_latch_from_an_empty_box():
    """Nothing but the state machine is given. Any set or reset pulse of 4 gt or more works."""
    box = (3, 2, 3)
    p = set_reset()
    r = synthesize(p, box, palette=LOGIC, port_choices=above_floor(p, box), objective=None, time_limit=100, workers=1)
    assert r.ok
    s = r.best
    assert ex.check(s.circuit, s.inputs, s.outputs, ex.set_reset_env("S", "R", Q_BY_STATE, (4, 30), 10, 10)).ok


def test_no_sr_latch_in_twelve_voxels():
    """Proof for every circuit of solid blocks, dust, torches and fast repeaters that does not depend on the
    update order, with dust ports anywhere."""
    box = (2, 2, 3)
    p = set_reset()
    r = synthesize(p, box, palette=LOGIC, port_choices=above_floor(p, box), objective=None, race="off", workers=1,
                   time_limit=100)
    assert r.status == "INFEASIBLE"


def test_conflict_report():
    """One block wide there is no way to hold a bit at all; the clock pulses do not even matter."""
    box = (1, 2, 3)
    p = toggle((4, 10), settle=8, ports=([free_port("CLK")], [free_port("Q")]))
    r = diagnose_fsm(p, box, palette=LOGIC, port_choices=above_floor(p, box), time_limit_s=60)
    assert r.status == "UNSAT" and r.lattice_volume_tested == 6
    assert {c.rule for c in r.conflict_core_summary} == {"FIXED_POINT"} and len(r.conflict_core_summary) == 2


# ------------------------------------------------------------------------------------------------
# Benchmark 3.1: stackable T flip-flop
# ------------------------------------------------------------------------------------------------
def test_benchmark_3_1_proofs():
    """Arbitrarily long pulse sequences: once by induction with Z3, once by visiting all reachable states with
    every update order, odd widths and late inputs included. No torch comes near burning out."""
    r = zc.prove_toggle(TFF, CLK, Q, "CLK", "Q", (4, 20), 12)
    assert r.ok, r
    b = ex.check(TFF, CLK, Q, ex.toggle_env("CLK", Q_BY_STATE, (4, 30), 8, 8))
    assert b.ok, b
    assert max(b.burnout.values()) <= 7


def test_benchmark_3_1_isolation():
    lattice = Lattice([PITCH])
    r = isolation_check(TFF, CLK, Q, lattice)
    assert r.ok and not r.couplings
    assert not tiled_simulation_check(TFF, CLK, Q, lattice)


def test_benchmark_3_1_attack():
    r = attack_pulsed(TFF, CLK, Q, toggle_reference("CLK", "Q"), [{"CLK": ON}], 12, range(1, 31), (4, 20),
                      tiles={"E": PITCH, "W": (-3, 0, 0)})
    assert not r.failures
    assert set(r.pulse_widths_failed) == {1, 2}


# ------------------------------------------------------------------------------------------------
# Benchmarks 3.2 and 3.3: published designs of the 16-level memory cell and the up/down integrator
# ------------------------------------------------------------------------------------------------
def designs(task: str) -> list:
    files = sorted((ROOT / "results").glob(f"phase*/{task}/designs/*_v*[0-9].json"))
    assert files, f"no published design for {task}"
    return files


def published(path: Path) -> tuple[Task, Found, dict]:
    task = Task.of(CircuitSpec.from_yaml(ROOT / "configs/benchmarks" / f"{path.parents[1].name}.yaml"))
    c = Circuit.from_json(path.read_text(encoding="utf-8"))
    return task, Found(c, *ports_from_metadata(c)), c.metadata


@pytest.mark.parametrize("path", designs("hex_memory") + designs("analog_updown_integrator"), ids=lambda p: p.stem)
def test_analog_design_is_proved_twice(path):
    """Every reachable state under every update order, and by induction over the 16 levels with Z3."""
    task, f, meta = published(path)
    v = task.verify(f, tuple(meta["dims"]), meta["tiling"])
    assert v.ok, v.reason
    assert v.latency_gt == meta["metrics"]["max_latency_gt"]
    r = task.prove(f, v.settle_gt)
    assert r.ok, r
    part = next(c for c in sorted(f.circuit.blocks) if f.circuit.get(c).block_type in TIMED)
    broken = replace(f, circuit=without(f.circuit, part))
    assert not task.verify(broken, tuple(meta["dims"]), meta["tiling"]).ok


@pytest.mark.parametrize("path", designs("hex_memory"), ids=lambda p: p.stem)
def test_hex_memory_attack(path):
    """Writes of all widths from the task file on two simulators, levels at random, data changing while closed."""
    task, f, _ = published(path)
    ref = latch_reference("D", "WE", "Q")
    pulses = [{"D": d, "WE": ON} for d in (0, 1, 7, 8, 14, 15)]
    lo, hi = task.spec.fsm.transitions[0].input_waveforms[0].pulse_widths_gt
    r = attack_pulsed(f.circuit, f.inputs, f.outputs, ref, pulses, task.settle, (1, 2, 4, lo, 13, hi, 30), (lo, hi),
                      soak_length=30)
    assert not r.failures


@pytest.mark.parametrize("path", designs("analog_updown_integrator"), ids=lambda p: p.stem)
def test_integrator_counts_periods(path):
    """Holding an input for k periods moves the level by k, up to the ends of the scale, and both inputs together
    leave it alone: every start level and every k, on the port of the game code."""
    task, f, _ = published(path)
    ref = integrator_reference("UP", "DN", "Q", task.step, task.reset)
    a = Attacker(f.circuit, f.inputs, f.outputs, ref, task.settle, [Engine("game", origin=(3, 0, 5)), Engine("simulator", 1)])
    rest = ({"UP": 0, "DN": 0}, task.settle)
    for level in range(16):
        walk = [({"DN": ON}, 16 * task.step), rest]           # inputs are held for whole periods, as the task says
        walk += [({"UP": ON}, level * task.step), rest] if level else []
        for k in (1, 2, 5, 16):
            walk += [({"UP": ON, "DN": ON}, k * task.step), rest, ({"UP": ON}, k * task.step), rest,
                     ({"DN": ON}, k * task.step), rest]
        assert (bad := a.run(walk, f"level {level}")) is None, bad
