"""Stacks as towers, as turned pairs that interlock, and the check that every port can still be wired up."""
from itertools import product
from pathlib import Path

import pytest
from test_place_and_route import INVERTERS

from src.core import Circuit, PortSpec, block
from src.core.spec import CircuitSpec
from src.lattice.quotient import isolation_check
from src.lattice.stacking import box_volume, copies_near, copy_at, interlocking, period
from src.lattice.symmetry import Transform
from src.meta_agent.dsl import network_of
from src.meta_agent.task import Task, copies, stack_volume
from src.physics.simulator import StaticRedstoneSimulator
from src.solver.anneal import Found, InPort, OutPort, Run, Segment
from src.solver.cpsat_layout import embed
from src.solver.cpsat_route import Stack
from src.solver.place_route import Netlist, PlaceJob, place
from src.verifier.access import backflow, port_access
from src.verifier.ends import end_effects

ROOT = Path(__file__).parents[1]
STACKS = [{"kind": k, "pitch": p, "dy": dy, "dz": dz} for k, p, dy, dz in
          [("shift", 2, 0, 0), ("shift", 3, 1, -2), ("mirror_x", 2, 0, 0), ("mirror_z", 2, 0, 3), ("turn", 3, 0, 0)]] + \
    [{"kind": k, "axis": "y", "pitch": p, "dx": dx, "dz": dz} for k, p, dx, dz in
     [("shift", 2, 0, 0), ("shift", 2, 1, -1), ("turn", 1, 0, 0), ("turn", 2, 1, 0), ("mirror_x", 1, 0, 0)]]
DIMS = (3, 2, 4)


def text(t):
    return "-".join(str(x) for x in t.values()) if isinstance(t, dict) else ""


# ------------------------------------------------------------------------------------------------
# geometry
# ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("t", STACKS, ids=text)
def test_every_other_copy_is_a_translation(t):
    """Copy ``k + 2`` (or ``k + 1`` of a plain stack) is copy ``k`` moved on by the period, and the stack looks the same
    from every copy: what copy 1 sees below itself is what copy 0 sees."""
    step, every = period(t), 1 if t["kind"] == "shift" else 2
    for k, c in product(range(-3, 4), [(0, 0, 0), (2, 1, 3), (1, 0, 2)]):
        assert copy_at(DIMS, t, k + every).coord(c) == tuple(a + b for a, b in zip(copy_at(DIMS, t, k).coord(c), step))
    assert copy_at(DIMS, t, 0) == Transform()


@pytest.mark.parametrize("t", STACKS, ids=text)
def test_the_solver_knows_every_copy_that_can_matter(t):
    """What ``Stack`` finds at each place in and around the module, against a list of all copies."""
    box = list(product(*map(range, DIMS)))
    want = {}
    for k in range(-12, 13):
        for c in box:
            want.setdefault(copy_at(DIMS, t, k).coord(c), set()).add((c, k))
    s = Stack(DIMS, t)
    for at in product(*(range(-2, n + 2) for n in DIMS)):
        assert {(c, k) for c, k, _ in s.all(at)} == want.get(at, set())
    clash = {(min(c, q), max(c, q)) for c in box for q, k in want[c] if k}
    assert s.clashes() == clash and bool(clash) == interlocking(DIMS, t)
    assert {k for k, _ in copies_near(DIMS, t, 0)} >= {k for c in box for _, k in want[c] if k}


def test_volume_of_a_tower_counts_the_outline_of_both_slices():
    turned = {"kind": "turn", "axis": "y", "pitch": 1}
    assert box_volume((4, 2, 8), turned) == 32
    f = Found(Circuit(name="test", blocks={(0, 0, 0): block("SOLID"), (3, 1, 2): block("SOLID")}), [], [])
    # the filled cells and their turned copies span 4 x 8 columns
    assert stack_volume(f, (4, 2, 8), turned) == 32
    assert stack_volume(f, (4, 2, 8), {"kind": "shift", "axis": "y", "pitch": 2}) == 2 * 4 * 3


# ------------------------------------------------------------------------------------------------
# both engines and the annealer
# ------------------------------------------------------------------------------------------------
def alone_and_stacked_alike(f, dims, t):
    """The module inverts twice, and no pin reads anything else once the neighbours are there."""
    cell = copies(f, dims, t)
    module, lattice = (cell, None) if hasattr(cell, "b") else (f.circuit, cell)
    sim = StaticRedstoneSimulator(f.circuit, f.inputs, f.outputs)
    for x in (0, 15, 0):
        assert sim.settle({"A": x}) is not None
        if (sim.outputs()["Y"] > 0) != (x > 0):
            return False
    return isolation_check(module, f.inputs, f.outputs, lattice).ok


TOWERS = [((2, 2, 4), {"kind": "shift", "axis": "y", "pitch": 2}), ((3, 2, 4), {"kind": "turn", "axis": "y", "pitch": 1}),
          ((2, 2, 3), {"kind": "shift", "axis": "y", "pitch": 2}), ((2, 2, 4), {"kind": "turn", "axis": "y", "pitch": 1}),
          ((3, 3, 4), {"kind": "turn", "axis": "y", "pitch": 2}), ((2, 2, 4), {"kind": "turn", "pitch": 2})]


@pytest.mark.parametrize("dims, t", TOWERS, ids=text)
def test_engines_agree_on_towers_and_turned_pairs(dims, t):
    got = {e: embed(INVERTERS, dims, [InPort("A")], [OutPort("Y")], t, engine=e, time_limit=60)
           for e in ("labels", "worlds")}
    assert len({r.status for r in got.values()} & {"FEASIBLE", "INFEASIBLE"}) == 1, got
    for r in got.values():
        assert r.found is None or alone_and_stacked_alike(r.found, dims, t)
    if f := got["labels"].found:
        assert not end_effects(f.circuit, f.inputs, f.outputs, dims, t)


@pytest.mark.parametrize("seed", range(3))
def test_a_slice_brings_its_own_redstone_block(seed):
    """Copies carry the same constant levels, so borrowing one next door is no crosstalk. The slice at the end of the
    stack has no neighbour to borrow from, though."""
    net = Netlist([["COMP_CMP", 1, [], 14, [[1, 0]], 0]], [[[0, 0]]], inputs=("A",), outputs=("Y",),
                  slack=[[0, 2, 2, 0, 8], [0, 4, 1, 0, 5]], orders=[[[[0, 2, 2]], [[0, 4, 1]], 1]])
    for dims, pitch in (((2, 3, 4), 2), ((3, 2, 4), 1), ((3, 3, 4), 2)):
        t = {"kind": "turn", "axis": "y", "pitch": pitch}
        f = embed(net, dims, [InPort("A")], [OutPort("Y")], t, exact=True, seed=seed, time_limit=60).found
        assert not end_effects(f.circuit, f.inputs, f.outputs, dims, t)
        sim = StaticRedstoneSimulator(f.circuit, f.inputs, f.outputs)
        for x in (0, 15, 0):
            assert sim.settle({"A": x}) is not None and (sim.outputs()["Y"] > 0) == (x == 0)


def test_annealer_fills_interlocking_slices():
    """The turned copy lies in the same box, so the annealer has to see its blocks as well."""
    dims, t = (3, 2, 5), {"kind": "turn", "axis": "y", "pitch": 1}
    run = Run({"A": 0}, [Segment({"A": 15}, 8, {"Y": 15}), Segment({"A": 0}, 8, {"Y": 0})])
    found = place(PlaceJob(dims, [INVERTERS], [InPort("A")], [OutPort("Y")], [run], t, seconds=20, threads=2, seed=1,
                           options={"stop_after": 1}), "tower", [])
    assert found and all(alone_and_stacked_alike(f, dims, t) for f in found)
    for f in found:
        own, other = set(f.circuit.blocks), {copy_at(dims, t, 1).coord(c) for c in f.circuit.blocks}
        assert not own & other


# ------------------------------------------------------------------------------------------------
# the ends of a stack
# ------------------------------------------------------------------------------------------------
LOOSE = Found.load(ROOT / "tests/data/loose_top_xor.json")


def test_a_stack_that_is_wrong_only_at_the_top():
    """This exclusive or works alone and in an endless stack. In a stack that ends, a wire of the last slice but one
    climbs to the last one, because the block that keeps them apart belongs to the slice after that. The game showed it;
    the checks had missed it."""
    m = LOOSE.circuit.metadata
    dims, t = tuple(m["dims"]), m["tiling"]
    assert isolation_check(copies(LOOSE, dims, t), LOOSE.inputs, LOOSE.outputs).ok
    assert end_effects(LOOSE.circuit, LOOSE.inputs, LOOSE.outputs, dims, t)
    assert not end_effects(LOOSE.circuit, LOOSE.inputs, LOOSE.outputs, dims, {**t, "pitch": 4})
    task = Task.of(CircuitSpec.from_yaml(ROOT / "configs/benchmarks/xor.yaml"))
    for p in task.spec.ports.inputs:
        p.behind_diode = True                       # so that only the end of the stack is wrong
    assert "end of the stack" in task.verify(LOOSE, dims, t).reason


@pytest.mark.parametrize("pitch, status", [(2, "INFEASIBLE"), (4, "FEASIBLE")])
def test_the_exact_solver_leaves_no_loose_ends(pitch, status):
    """With every block given, the solver only has to say whether this layout is one."""
    f, dims = LOOSE, tuple(LOOSE.circuit.metadata["dims"])
    net = network_of(f.circuit, f.inputs, f.outputs)
    ins = [InPort(p.name, [p.coord], mixed=True) for p in f.inputs]
    r = embed(net, dims, ins, [OutPort("S", cells=[f.outputs[0].coord])], {"kind": "turn", "axis": "y", "pitch": pitch},
              exact=True, domains={c: [b] for c, b in f.circuit.blocks.items()}, time_limit=60)
    assert r.status == status


# ------------------------------------------------------------------------------------------------
# wires to the ports
# ------------------------------------------------------------------------------------------------
def test_an_input_that_leaks_into_another_one():
    """Dust joins the wires of A and B, so whoever drives B would read A as well."""
    f = LOOSE
    assert backflow(f.circuit, f.inputs, f.outputs) == {"B": [("port", "A", 5)]}
    dims = tuple(f.circuit.metadata["dims"])
    v = Task.of(CircuitSpec.from_yaml(ROOT / "configs/benchmarks/xor.yaml")).verify(f, dims)
    assert not v.ok and v.reason == "other signals flow out through input B"


def test_the_exact_solver_keeps_inputs_apart():
    """In a single row, an OR of two inputs has to be one piece of dust. With more room it need not."""
    net = Netlist([["REPEATER", 1, [[1, 0], [2, 0]], 0, [], 0]], [[[0, 0]]], inputs=("A", "B"), outputs=("Y",))
    for dims, mixed, status in (((4, 2, 1), True, "FEASIBLE"), ((4, 2, 1), False, "INFEASIBLE"),
                                ((4, 2, 2), False, "FEASIBLE")):
        ports = [InPort(n, mixed=mixed) for n in "AB"]
        r = embed(net, dims, ports, [OutPort("Y")], time_limit=60)
        assert r.status == status
        assert r.found is None or bool(backflow(r.found.circuit, r.found.inputs, r.found.outputs)) == mixed


def test_an_input_that_the_next_slice_walls_in_is_found():
    """This exclusive or works, alone and in the stack, but in the stack nothing can be connected to A and S."""
    f = Found.load(ROOT / "tests/data/sealed_xor.json")
    m = f.circuit.metadata
    assert m["tiling"] == {"kind": "shift", "pitch": 2, "dy": 0, "dz": 0}
    assert isolation_check(f.circuit, f.inputs, f.outputs, copies(f, tuple(m["dims"]), m["tiling"])).ok
    assert port_access(f.circuit, f.inputs, f.outputs, tuple(m["dims"]), m["tiling"]).blocked == ["A", "S"]
    assert port_access(f.circuit, f.inputs, f.outputs, tuple(m["dims"]), {**m["tiling"], "pitch": 4}).ok


@pytest.mark.parametrize("name", ["phase2/half_adder/designs/half_adder_v50_t6_n7",
                                  "phase2/half_adder/designs/half_adder_v48_t6_n9"])
def test_a_stack_works_through_its_leads(name):
    """Drive and read four slices through the repeaters at the ends of their leads only, each with other inputs."""
    f = Found.load(ROOT / f"results/{name}.json")
    m, n = f.circuit.metadata, 4
    dims, tiling = tuple(m["dims"]), m["tiling"]
    got = port_access(f.circuit, f.inputs, f.outputs, dims, tiling)
    assert got.ok
    blocks, ins, outs = {}, [], []
    for k in range(n):
        g = copy_at(dims, tiling, k)
        for part in (f.circuit.blocks, *(x.blocks for x in got.leads.values())):
            for c, b in part.items():
                assert blocks.setdefault(g.coord(c), g.block(b)) == g.block(b)
        for ports, some in ((f.inputs, ins), (f.outputs, outs)):
            some += [PortSpec(name=f"{p.name}{k}", coord=g.coord(got.leads[p.name].tap)) for p in ports]
    sim = StaticRedstoneSimulator(Circuit(name="wired", blocks=blocks), ins, outs)
    for code in (0b11100100, 0b00011011, 0b01101100, 0b00000000, 0b11111111, 0b10010011):
        bits = [(code >> 2 * k & 1, code >> 2 * k + 1 & 1) for k in range(n)]
        assert sim.settle({f"{p}{k}": 15 * x for k, ab in enumerate(bits) for p, x in zip("AB", ab)}) is not None
        out = sim.outputs()
        assert [(out[f"S{k}"] > 0, out[f"C{k}"] > 0) for k in range(n)] == [(a != b, a and b) for a, b in bits]
