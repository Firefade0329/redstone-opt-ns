"""Exact placement (``cpsat_layout``) and the tools for abstract networks (``place_route``)."""
import copy
import json
import random
from dataclasses import replace
from itertools import count, islice, permutations, product
from math import prod
from pathlib import Path

import pytest
from test_simulator_fuzz import random_circuit

from src.core import BlockState, BlockType, Circuit, PortSpec, block
from src.core.spec import CircuitSpec
from src.core.types import DIODES, TIMED, Direction, left_dir, offset_coord, right_dir
from src.meta_agent.dsl import flat_netlist, netlist_simulator, network_of
from src.meta_agent.task import Task
from src.physics.rules import PlacementError
from src.physics.simulator import StaticRedstoneSimulator
from src.solver.anneal import Found, InPort, OutPort
from src.solver.cpsat_layout import LayoutCompressor, embed
from src.solver.cpsat_route import route
from src.solver.grow import LayoutGrower
from src.solver.place_route import (Netlist, loss_orders, loss_ranges, loss_rules, repeater_variants, search_netlists,
                                    tick_variants, wiring_effort)

ROOT = Path(__file__).parents[1]
INVERTERS = Netlist([["TORCH", 1, [[2, 0]], 0, [], 0], ["TORCH", 1, [[0, 0]], 0, [], 0]], [[[1, 0]]],
                    inputs=("A",), outputs=("Y",))


def shape(n: Netlist):
    """Equal for networks that differ only in the order of their parts or in losses that make no difference."""
    count = len(n.parts)
    forms = []
    for order in permutations(range(count)):
        new = {old: i for i, old in enumerate(order)}
        reads = lambda e, exact: sorted((new.get(s, s), x if exact else 0) for s, x in e)  # noqa: E731
        forms.append(repr(([(k, d if k == "REPEATER" else 1, reads(a, k.startswith("COMP")), ac,
                             reads(b, k.startswith("COMP")), bc) for k, d, a, ac, b, bc in (n.parts[i] for i in order)],
                           [reads(o, True) for o in n.outs])))
    return min(forms)


# ------------------------------------------------------------------------------------------------
# exact placement
# ------------------------------------------------------------------------------------------------
def test_two_inverters_are_placed_and_have_a_smallest_box():
    r = embed(INVERTERS, (2, 2, 4), [InPort("A")], [OutPort("Y")])
    assert r.status == "FEASIBLE"
    f = r.found
    got = network_of(f.circuit, f.inputs, f.outputs)
    assert sorted(p[0] for p in got.parts) == ["TORCH", "TORCH"]
    order = [next(i for i, c in enumerate(sorted(r.cells.values())) if c == r.cells[k]) for k in range(2)]
    assert {s for s, _ in got.outs[0]} == {order[1]}
    assert embed(INVERTERS, (1, 2, 3), [InPort("A")], [OutPort("Y")]).status == "INFEASIBLE"


@pytest.mark.parametrize("how", [{"step_time": 5}, {"step_time": 0.1, "seams": (1,), "repair_time": 8}])
def test_compressor_takes_planes_out(how):
    """Starting from a loose layout, every smaller one realises the same network, and the ports stay on their faces.
    The second time the exact step has no time to succeed, and broken connections are repaired instead."""
    faces = lambda box: ([InPort("A", [v for v in product(*map(range, box)) if v[2] == 0 and v[1]])],  # noqa: E731
                         [OutPort("Y", cells=[v for v in product(*map(range, box)) if v[2] == box[2] - 1])])
    start = (3, 3, 7)
    r = embed(INVERTERS, start, *faces(start), seed=3)
    seen = []

    def accept(f, box):
        seen.append(box)
        got = network_of(f.circuit, f.inputs, f.outputs)
        # an on/off output may be read one dust further away
        assert shape(replace(got, outs=[[[s, 0] for s, _ in o] for o in got.outs])) == shape(INVERTERS)
        assert f.inputs[0].coord[2] == 0 and f.outputs[0].coord[2] == box[2] - 1
        return prod(box) >= 12                            # refuse the last step or two: the search has to go on
    tool = LayoutCompressor(INVERTERS, lambda box: {"kind": "none"}, faces, accept, processes=2, **how)
    f, box = tool.run(r.found, start, 25)
    assert 12 <= prod(box) <= 24
    assert all(prod(b) < prod(a) for a, b in zip([start, *[b for b in seen if prod(b) >= 12]], seen))
    assert all(0 <= x < n for v in f.circuit.blocks for x, n in zip(v, box))


def cases(seeds):
    for seed in seeds:
        rng = random.Random(seed)
        c = random_circuit(rng)
        dust = [p for p, b in c.blocks.items() if b.block_type is BlockType.DUST]
        if len(dust) >= 3 and 1 <= sum(b.block_type in TIMED for b in c.blocks.values()) <= 5:
            a, b, y = rng.sample(dust, 3)
            port = lambda n, p: PortSpec(name=n, coord=p, domain="analog_15")  # noqa: E731
            ins, outs = [port("A", a), port("B", b)], [port("Y", y)]
            try:
                yield rng, c, ins, outs, network_of(c, ins, outs)
            except ValueError:                             # a redstone block at the output
                continue


@pytest.mark.parametrize("start", [0, pytest.param(10 ** 6, marks=pytest.mark.slow)])
def test_model_and_simulator_read_layouts_alike(start):
    """A random layout, given block by block, realises exactly the network that the simulator sees in it: that
    network is accepted, and one with a changed read or loss is not."""
    rejected = 0
    for rng, c, ins, outs, net in islice(cases(count(start)), 60):
        dims = tuple(max(p[i] for p in c.blocks) + 1 for i in range(3))
        fixed = {v: [c.get(v)] for v in product(*(range(m) for m in dims))}

        def fits(n: Netlist) -> bool:
            r = embed(n, dims, [InPort(p.name, [p.coord], True, mixed=True) for p in ins],
                      [OutPort(p.name, "level", [p.coord], analog=True) for p in outs], exact=True, domains=fixed,
                      prune=False)
            assert r.status in ("FEASIBLE", "INFEASIBLE")
            return r.found is not None

        assert fits(net), net.describe()
        other = replace(net, parts=copy.deepcopy(net.parts))
        kind, _, rear, const, _, _ = rng.choice(other.parts)
        new = rng.randrange(len(other.parts) + 2)
        if const:
            continue                                       # a constant can hide the change
        if rear and rng.random() < .4:
            rear.pop(rng.randrange(len(rear)))
        elif rear and kind.startswith("COMP") and rng.random() < .6:
            rear[0][1] = (rear[0][1] + 1) % 14
        elif all(s != new for s, _ in rear):
            rear.append([new, 0])
        if shape(other) != shape(net):
            rejected += 1
            assert not fits(other), f"{net.describe()}\n--\n{other.describe()}"
    assert rejected >= 30


# ------------------------------------------------------------------------------------------------
# networks
# ------------------------------------------------------------------------------------------------
def test_what_locks_a_repeater_is_read_by_nothing_else():
    """True for the parts of every layout, so the search may leave out all other networks, and does."""
    locked = 0
    for rng, c, ins, outs, _ in islice(cases(count(1)), 200):
        diodes = [(v, b.direction) for v, b in c.blocks.items() if b.block_type in DIODES]
        if diodes:                                         # turn what it points at into a repeater across its way
            v, d = rng.choice(diodes)
            front = offset_coord(v, d)
            c.blocks[front] = BlockState(block_type=BlockType.REPEATER, direction=rng.choice([left_dir(d), right_dir(d)]))
            c.blocks.setdefault(offset_coord(front, Direction.D), BlockState(block_type=BlockType.SOLID))
            try:
                n = replace(network_of(c, ins, outs), outs=[])
            except (ValueError, PlacementError):
                continue
            locked += any(p[0] == "REPEATER" and p[4] for p in n.parts)
            assert n.locks_are_direct(), n.describe()
    assert locked >= 20
    task = Task.of(CircuitSpec.from_yaml(ROOT / "configs/benchmarks/t_flip_flop.yaml"))
    locked = False
    for seed in range(1, 9):                               # about every second start ends among networks with locks
        found = search_netlists(5, ["CLK"], task.modes, task.runs(), kinds=task.kinds, max_loss=task.max_loss, slack=3,
                                seconds=15, threads=2, want=300, t_hi=6, t_lo=.5, sweep=200_000, w_yield=6, seed=seed)
        assert found and all(n.locks_are_direct() for n in found)
        if locked := any(p[0] == "REPEATER" and p[4] for n in found for p in n.parts):
            break
    assert locked
    shared = Netlist([["REPEATER", 1, [[2, 0]], 0, [[1, 0]], 0], ["REPEATER", 1, [[2, 0]], 0, [], 0]],
                     [[[0, 0], [1, 0]]], inputs=("A",), outputs=("Y",))
    assert not shared.locks_are_direct()


def test_joined_signals_make_a_network_harder_to_lay_out():
    part = lambda *reads: ["TORCH", 1, [[s, 0] for s in reads], 0, [], 0]  # noqa: E731
    nets = [Netlist([part(2), part(3)], outs, inputs=("A", "B"), outputs=("Y", "Z"))
            for outs in ([[[0, 0]], [[1, 0]]], [[[0, 0], [1, 0]], [[0, 0], [1, 0]]], [[[0, 0], [1, 0]], [[1, 0]]])]
    assert [wiring_effort(n) for n in nets] == [4, 6, 9]


def test_loss_ranges_keep_every_combination_working():
    """``Y`` is on while A, weakened on its way, still exceeds B: the losses must add up to less than 6."""
    net = Netlist([["COMP_SUB", 1, [[1, 1]], 0, [[2, 0]], 0]], [[[0, 0]]], inputs=("A", "B"), outputs=("Y",))
    works = lambda n: n.parts[0][2][0][1] - n.parts[0][4][0][1] <= 3  # noqa: E731
    r = loss_ranges(net, works, top=6)
    ranges = {(f, s): (lo, hi) for _, f, s, lo, hi in r.slack}
    assert ranges[2, 1] == (0, 3) and ranges[4, 2] == (0, 6)


def test_loss_orders_need_a_network_that_only_switches():
    """A AND NOT B: any losses do as long as B is not weaker than A. The difference of two levels has no such rule."""
    net = Netlist([["COMP_SUB", 1, [[1, 0]], 0, [[2, 0]], 0]], [[[0, 0]]], inputs=("A", "B"), outputs=("Y",))
    level = lambda m, a, b: max(max(a - m.parts[0][2][0][1], 0) - max(b - m.parts[0][4][0][1], 0), 0)  # noqa: E731
    switch = lambda m: all((level(m, a, b) > 0) == (a > b) for a in (0, 15) for b in (0, 15))  # noqa: E731
    m = loss_orders(net, switch)
    assert m.orders == [[[[0, 2, 1]], [[0, 4, 2]], 0]] and m.slack == [[0, 2, 1, 0, 5], [0, 4, 2, 0, 5]]
    assert loss_orders(net, lambda m: level(m, 9, 4) == 5) is None
    # the placer keeps to the rule even if the wire to the side has to be the longer one
    box = (3, 3, 4)
    for seed in range(3):
        f = embed(m, box, [InPort("A"), InPort("B")], [OutPort("Y")], exact=True, seed=seed).found
        got = network_of(f.circuit, f.inputs, f.outputs).parts[0]
        assert got[2][0][1] >= got[4][0][1]


def test_loss_rules_find_what_ties_two_paths_together():
    """A - (A - B): what has to match is the loss on the direct way against the sum of both losses on the other way.
    No fixed range for each pin and no pair of pins at one comparator can say that."""
    net = Netlist([["COMP_SUB", 1, [[2, 0]], 0, [[3, 0]], 0], ["COMP_SUB", 1, [[2, 0]], 0, [[0, 0]], 0]], [[[1, 0]]],
                  inputs=("A", "B"), outputs=("Y",))
    loss = lambda m: (m.parts[1][2][0][1], m.parts[1][4][0][1] + m.parts[0][2][0][1])  # noqa: E731
    works = lambda m: loss(m)[0] >= loss(m)[1]  # noqa: E731
    r = loss_rules(net, works)
    assert [[[1, 2, 2]], [[0, 2, 2], [1, 4, 0]], 0] in r.orders
    size = lambda m: prod(hi - lo + 1 for *_, lo, hi in m.slack)  # noqa: E731
    assert size(r) > size(loss_ranges(net, works))
    # every choice of losses that the rules allow works
    pins, seen = [tuple(q[:3]) for q in r.slack], 0
    for values in product(*(range(lo, hi + 1) for *_, lo, hi in r.slack)):
        x, m = dict(zip(pins, values)), replace(net, parts=copy.deepcopy(net.parts))
        if all(sum(x[tuple(q)] for q in a) >= sum(x[tuple(q)] for q in b) + k for a, b, k in r.orders):
            for (i, f, s), v in x.items():
                next(e for e in m.parts[i][f] if e[0] == s)[1] = v
            assert works(m)
            seen += 1
    assert seen > 100
    assert loss_rules(net, lambda m: False) is None
    # and the placer keeps to them
    f = embed(r, (3, 3, 5), [InPort("A"), InPort("B")], [OutPort("Y")], exact=True, time_limit=60).found
    assert works(network_of(f.circuit, f.inputs, f.outputs))


def test_ticks_of_a_lock_have_the_priority_they_have_in_the_game():
    """A comparator that locks a repeater points straight at it. Its tick then comes no later than that of a repeater
    that turns on, which is a race; without the higher priority the repeater would always win."""
    net = Netlist([["COMP_SUB", 1, [[2, 0]], 0, [], 0], ["REPEATER", 1, [[2, 0]], 0, [[0, 0]], 0]], [[[1, 0]]],
                  inputs=("A",), outputs=("Y",))
    f = embed(net, (4, 3, 4), [InPort("A")], [OutPort("Y")], exact=True, time_limit=60).found
    real = StaticRedstoneSimulator(f.circuit, f.inputs, f.outputs).net
    assert sorted((c.kind.name, c.faces_diode) for c in real.comps) == \
        sorted((c.kind.name, c.faces_diode) for c in flat_netlist(net).comps) == [("COMP_SUB", True), ("REPEATER", False)]

    def ends(make):
        seen = set()
        for seed in range(20):
            sim = make("random", seed)
            sim.reset({"A": 0})
            for _ in range(12):
                sim.step({"A": 15})
            seen.add(sim.outputs()["Y"] > 0)
        return seen

    assert ends(lambda o, s: StaticRedstoneSimulator(f.circuit, f.inputs, f.outputs, order=o, seed=s)) == {False, True}
    assert ends(lambda o, s: netlist_simulator(net, o, s)) == {False, True}


def test_parts_point_at_each_other_where_the_race_needs_it():
    """Two comparators in a row, with an output on the first: it may or may not point straight into the second."""
    net = Netlist([["COMP_SUB", 1, [[2, 0]], 0, [], 0], ["COMP_SUB", 1, [[0, 0]], 0, [], 0]], [[[1, 0]]],
                  inputs=("A",), outputs=("Y",))
    assert tick_variants(net, lambda m: True)[0].faces == []
    must, = tick_variants(net, lambda m: m.faces[0])
    never, = tick_variants(net, lambda m: not m.faces[0])
    assert must.faces == [True, False] and never.faces == [False, False]
    assert tick_variants(net, lambda m: False) == []
    for m in (must, never):
        f = embed(m, (3, 3, 5), [InPort("A")], [OutPort("Y")], exact=True, time_limit=60).found
        first, = [c for c in StaticRedstoneSimulator(f.circuit, f.inputs, f.outputs).net.comps if not c.rear.comps
                  and (c.rear.ports or c.rear.dusts)][:1]
        assert first.faces_diode == bool(m.faces[0])


def test_repeater_variants_stay_well_formed():
    net = Netlist([["COMP_SUB", 1, [[2, 1]], 0, [], 0], ["COMP_SUB", 1, [[0, 0], [2, 0]], 14, [[3, 0]], 0]],
                  [[[1, 0]]], inputs=("A", "B"), outputs=("Y",))
    seen = repeater_variants(net)
    assert any(len(v.parts) == 2 and v.parts[0][0] == "REPEATER" for v in seen)
    for v in seen:
        n = len(v.parts)
        assert all(0 <= s < n + 2 for p in v.parts for f in (2, 4) for s, _ in p[f])
        assert v.outs == [[[1, 0]]]
        if n == 3:
            assert v.parts[2][0] == "REPEATER" and v.parts[2][2][0][0] in (3, 4)


# ------------------------------------------------------------------------------------------------
# the compact engine on its own
# ------------------------------------------------------------------------------------------------
def published(name: str):
    path = next(ROOT.glob(f"results/*/*/designs/{name}.json"))
    task = Task.of(CircuitSpec.from_yaml(ROOT / f"configs/benchmarks/{path.parent.parent.name}.yaml"))
    f, m = Found.load(path), json.loads(path.read_text())["metadata"]
    return task, network_of(f.circuit, f.inputs, f.outputs), tuple(m["dims"]), m["tiling"]


@pytest.mark.parametrize("name", ["ripple_counter_slice_v36_t8_n5", "ab_t_flip_flop_v36_t10_n5",
                                  "analog_updown_integrator_v60_t4_n4"])
def test_networks_of_published_designs_are_placed_again(name):
    """From an empty box, with a linked stack, a mirrored one, and with constant levels; the result is checked in
    full. One column less is proven to be too small, by both engines alike."""
    task, net, dims, tiling = published(name)
    ports = lambda box, til: (task.in_ports(box, til), task.out_ports(box, til))  # noqa: E731
    exact = any(p[0].startswith("COMP") for p in net.parts)
    r = embed(net, dims, *ports(dims, tiling), tiling, link=task.link, exact=exact, time_limit=60, seed=1)
    assert r.status == "FEASIBLE"
    v = task.verify(r.found, dims, tiling)
    assert v.ok, v.reason
    small = (*dims[:2], 2)
    status = {embed(net, small, *ports(small, tiling), tiling, link=task.link, exact=exact, engine=e,
                    time_limit=60).status for e in ("labels", "worlds")}
    assert status == {"INFEASIBLE"}


def or_slice(blocks: dict, out: tuple, pitch: int, at: dict) -> tuple[Task, Found]:
    """A chain in which every slice passes the carry on, or starts one itself at its other inputs."""
    rows = [{"inputs": dict(zip(at, x)), "outputs": {"CO": max(x)}, "max_settle_gt": 8}
            for x in product((0, 15), repeat=len(at))]
    name = "or_slice"
    task = Task.of(CircuitSpec.model_validate({
        "name": name, "mode": "combinational", "truth_table": rows,
        "lattice": {"type": "lattice_1d", "basis": [[pitch, 0, 0]], "carry_links": [{"from": "CO", "to": "CI"}]},
        "ports": {"inputs": [{"name": k, "coord": v} for k, v in at.items()],
                  "outputs": [{"name": "CO", "coord": list(out)}]}}))
    return task, Found(Circuit(name=name, blocks=blocks), [PortSpec(name=k, coord=tuple(v)) for k, v in at.items()],
                       [PortSpec(name="CO", coord=out)])


def test_a_part_may_drive_an_inlet_that_carries_other_signals_too():
    """The compact engine used to call this impossible: nothing flows back from the inlet into a repeater."""
    solid, dust = block("SOLID"), block("DUST")
    task, f = or_slice({(0, 0, 0): solid, (1, 0, 0): solid, (0, 0, 1): solid, (0, 1, 0): dust, (0, 1, 1): dust,
                        (1, 1, 0): block("REPEATER", "E")}, (1, 1, 0), 2, {"CI": [0, 1, 0], "B": [0, 1, 1]})
    for p in task.spec.ports.inputs:
        p.behind_diode = True
    box, tiling = (2, 2, 2), {"kind": "shift", "pitch": 2, "dy": 0, "dz": 0}
    v = task.verify(f, box, tiling)
    assert v.ok, v.reason
    net = network_of(f.circuit, f.inputs, f.outputs)
    found = {e: embed(net, box, task.in_ports(box, tiling), task.out_ports(box, tiling), tiling, link=task.link,
                      engine=e, time_limit=30) for e in ("worlds", "labels")}
    assert {r.status for r in found.values()} == {"FEASIBLE"}
    v = task.verify(found["labels"].found, box, tiling)
    assert v.ok, v.reason


def test_a_carry_that_loses_strength_in_every_slice_is_refused():
    """Two or four slices look fine, the sixteenth would be dead."""
    solid, dust = block("SOLID"), block("DUST")
    task, f = or_slice({**{(x, 0, 0): solid for x in range(3)}, (0, 1, 0): dust, (1, 1, 0): block("COMP_CMP", "E"),
                        (2, 1, 0): dust}, (2, 1, 0), 3, {"CI": [0, 1, 0]})
    v = task.verify(f, (3, 2, 1), {"kind": "shift", "pitch": 3, "dy": 0, "dz": 0})
    assert not v.ok and "too weak" in v.reason


def test_missing_connections_are_counted_when_a_layout_is_partial():
    ports = [InPort("A")], [OutPort("Y")]
    status, found, stats = route(INVERTERS, (2, 2, 4), *ports, partial=True, time_limit=20)
    assert status in ("OPTIMAL", "FEASIBLE") and found and stats["missing"] == []
    status, found, stats = route(INVERTERS, (1, 2, 3), *ports, partial=True, time_limit=20)
    assert found and 0 < len(stats["missing"]) <= 3


def test_layouts_grow_connection_by_connection():
    """Nothing is known but the network; every step leaves a layout that lacks connections and has no wrong ones."""
    task, net, _, _ = published("ripple_counter_slice_v36_t8_n5")
    box, tiling, seen = (5, 4, 5), {"kind": "shift", "pitch": 5, "dy": 0, "dz": 0}, []
    grower = LayoutGrower(net, box, task.in_ports(box, tiling), task.out_ports(box, tiling), tiling, link=task.link,
                          seed=1, log=lambda line: seen.append(int(line.split()[-3])))
    f = grower.run(100)
    assert f and grower.missing == 0 and seen == sorted(seen, reverse=True) and seen[0] > 5 and seen[-1] == 0
    v = task.verify(f, box, tiling)
    assert v.ok, v.reason
