"""The CP-SAT encoding must agree with the simulators on arbitrary circuits, tick by tick."""
from __future__ import annotations

import random

import pytest
from ortools.sat.python import cp_model

from src.core import AIR, BlockType, Circuit, PortSpec, block, load_physics
from src.core.types import DIODES, TIMED
from src.physics.rules import compile_netlist, placement_problems
from src.physics.simulator import StaticRedstoneSimulator
from src.solver.cpsat_lattice import Placement, ab_pair, finite_stack, periodic, single
from src.solver.cpsat_physics import (Builder, Encoder, Problem, SteadyCase, Structure, palette_states, post_problem,
                                      steady_states_in_cpsat, verify_fixed_circuit_in_cpsat)

T = BlockType
PH = load_physics()


def random_circuit(rng: random.Random, dims, density=0.9) -> Circuit:
    c = Circuit()
    for y in range(dims[1]):
        for x in range(dims[0]):
            for z in range(dims[2]):
                if rng.random() > density:
                    continue
                p = (x, y, z)
                if rng.random() < 0.45:
                    kind = rng.choice(["SOLID"] * 4 + ["GLASS", "SLAB_TOP", "TARGET", "RS_BLOCK"])
                    if kind == "RS_BLOCK" and rng.random() < 0.6:
                        kind = "SOLID"
                    b = block(kind)
                else:
                    kind = rng.choice(["DUST"] * 4 + ["TORCH", "REPEATER"] + ["COMP_CMP", "COMP_SUB"] * 2)
                    b = (block("DUST", dot=rng.random() < 0.1) if kind == "DUST" else
                         block(kind, rng.choice("NSEWU" if kind == "TORCH" else "NSEW"),
                               rng.randint(1, 4) if kind == "REPEATER" else 1))
                    if kind != "TORCH" and c.get((x, y - 1, z)).block_type not in PH.dust_support:
                        continue
                c.set(p, b)
    while bad := placement_problems(c):
        for q, _ in bad:
            c.set(q, AIR)
    return c


def random_case(seed: int, dims=None, min_parts=3):
    """Circuit, three analog ports and a waveform in redstone ticks; None if the layout is too empty."""
    rng = random.Random(seed)
    c = random_circuit(rng, dims or (rng.randint(1, 3), rng.randint(2, 4), rng.randint(2, 5)), rng.choice([0.7, 0.9, 1.0]))
    spots = [p for p, b in c.blocks.items() if b.block_type in (T.DUST, T.SOLID, T.TARGET, *DIODES)]
    if len(spots) < 3 or sum(b.block_type in TIMED for b in c.blocks.values()) < min_parts:
        return None
    ports = [PortSpec(name=f"I{i}", coord=q, domain="analog_15",
                      drive_mode="strong" if c.get(q).block_type is T.SOLID and rng.random() < 0.3 else "auto")
             for i, q in enumerate(rng.sample(spots, 3))]
    return c, ports, rng


def random_wave(rng: random.Random, n: int) -> list[int]:
    w: list[int] = []
    while len(w) < n:
        w += [rng.choice([0, 0, 15, 15, rng.randint(0, 15)])] * rng.choice([1, 2, 3, 4, 8])
    return w[:n]


def simulate(c, ports, wave, n, order, seed):
    """Levels per redstone tick, or None if a torch burns out."""
    sim = StaticRedstoneSimulator(c, ports, order=order, seed=seed)
    at = lambda k: {p: w[k] for p, w in wave.items()}  # noqa: E731
    sim.reset(at(0))
    out = []
    for k in range(n):
        if k:
            sim.step()
            sim.step(at(k))
        out.append({**{d.coord: sim.state.dust[d.index] for d in sim.net.dusts},
                    **{x.coord: sim.state.out[x.index] for x in sim.net.comps}})
    return None if sim.state.burned else out


def test_timed_encoding_matches_simulator():
    """Whenever the detector reports no race, all update orders give exactly the CP-SAT trajectory, and
    every circuit seen to depend on the order is flagged."""
    checked = active = flagged = order_dependent = 0
    seed = 0
    while checked < 100:
        seed += 1
        case = random_case(seed)
        if case is None:
            continue
        c, ports, rng = case
        n = rng.randint(6, 12)
        wave = {p.name: random_wave(rng, n) for p in ports}
        runs = [simulate(c, ports, wave, n, "random" if s else "fifo", s) for s in range(7)]
        if None in runs:
            continue
        lively = len({tuple(sorted(d.items())) for d in runs[0]}) > 3
        if not lively and seed % 4:                      # most random layouts hardly react to their inputs
            continue
        checked += 1
        active += lively
        tr = verify_fixed_circuit_in_cpsat(c, ports, wave, n)
        assert tr.status == "OK", f"seed {seed}"
        moving = any(r != runs[0] for r in runs)
        order_dependent += moving
        flagged += not tr.race_free()
        if tr.race_free():
            assert not moving, f"seed {seed}: order dependent but not flagged"
            assert tr.levels == runs[0], f"seed {seed}"
    assert active > 30 and order_dependent > 20
    assert flagged < 2 * order_dependent, "the detector should not cry wolf all the time"


def test_strict_mode_rejects_a_race():
    """Two torches that inhibit each other, released together: the winner depends on the order."""
    ring = Circuit.from_layers(["## ## ##\n## .. ##\n## ## ##",
                                "## t> ++\n++ .. ++\n++ t< ##"])
    ports = [PortSpec(name="S", coord=(0, 1, 1)), PortSpec(name="R", coord=(2, 1, 1))]
    wave = {"S": [15] * 4 + [0] * 8, "R": [15] * 4 + [0] * 8}
    ends = {tuple(sorted(simulate(ring, ports, wave, 12, "random", s)[-1].items())) for s in range(20)}
    assert len(ends) > 1
    assert not verify_fixed_circuit_in_cpsat(ring, ports, wave, 12).race_free()
    assert verify_fixed_circuit_in_cpsat(ring, ports, wave, 12, race="strict").status == "INFEASIBLE"
    calm = {"S": [15] * 8 + [0] * 4, "R": [15] * 4 + [0] * 8}
    assert verify_fixed_circuit_in_cpsat(ring, ports, calm, 12, race="strict").status == "OK"
    assert verify_fixed_circuit_in_cpsat(ring, ports, calm, 12, race="basic").levels == simulate(ring, ports, calm, 12, "fifo", 0)


def test_steady_encoding_matches_simulator():
    """A settled simulation is a fixed point; without feedback it is the only one."""
    seen = unique = 0
    seed = 10_000
    while seen < 120:
        seed += 1
        case = random_case(seed)
        if case is None:
            continue
        c, ports, rng = case
        held = {p.name: rng.choice([0, 15, rng.randint(0, 15)]) for p in ports}
        sim = StaticRedstoneSimulator(c, ports)
        sim.reset(held)
        if sim.settle(held, 150) is None:
            continue
        seen += 1
        now = {**{d.coord: sim.state.dust[d.index] for d in sim.net.dusts},
               **{x.coord: sim.state.out[x.index] for x in sim.net.comps}}
        states = steady_states_in_cpsat(c, ports, held, limit=12)
        assert now in states or len(states) == 12, f"seed {seed}"
        unique += len(states) == 1
    assert unique > 80


def test_pruning_keeps_an_equivalent_layout():
    """Infeasibility proofs rely on this: for any layout, the pruned model still has a solution that behaves the
    same, made of the same parts with solid blocks and glass swapped or left out."""
    done = stacked = 0
    seed = 0
    while done < 30:
        seed += 1
        rng = random.Random(seed)
        box = (rng.randint(1, 3), rng.randint(2, 4), rng.randint(2, 4))
        case = random_case(seed, box, 1)
        dust = [p for p, b in case[0].blocks.items() if b.block_type is T.DUST] if case else []
        if len(dust) < 3:
            continue
        c, _, rng = case
        rng.shuffle(dust)
        ins = [PortSpec(name=n, coord=p) for n, p in zip("AB", dust)]
        outs = [PortSpec(name=f"Q{i}", coord=p, domain="analog_15") for i, p in enumerate(dust[2:5])]
        rows = []
        for held in ({"A": a, "B": b} for a in (0, 15) for b in (0, 15)):
            sim = StaticRedstoneSimulator(c, ins, outs)
            sim.reset(held)
            if sim.settle(held, 150) is not None:
                rows.append(SteadyCase(held, dict(sim.outputs())))
        if len(rows) < 4:
            continue
        til = single(box)
        if seed % 2:
            til = periodic(box, (box[0], 0, 0)) if seed % 4 == 1 else ab_pair(box, (2 * box[0], 0, 0), "mirror_z")
            if verify_fixed_circuit_in_cpsat(c, ins, {}, 1, tiling=til).status != "OK":
                continue
            stacked += 1
        done += 1
        fill = palette_states(["GLASS", "SOLID"])                                     # and air
        s = Structure(Builder(), til, domains={v: [c.get(v), *fill] for v in til.voxels()}, inputs=ins, outputs=outs)
        post_problem(Encoder(s), Problem(ins, outs, rows))
        solver = cp_model.CpSolver()
        solver.parameters.num_workers = 1
        assert solver.solve(s.b.model) == cp_model.OPTIMAL, f"seed {seed}"
    assert stacked > 5


def _cross_reads(world, ports, owner):
    """Pairs (reader copy, source copy) with reader != source in the compiled netlist."""
    net = compile_netlist(world, ports)
    port_owner = [int(p.split("@")[1]) for p in net.ports]
    out = set()
    for x in (*net.comps, *net.dusts):
        reads = (x.rear, x.side) if hasattr(x, "rear") else (x.direct,)
        src = {owner[net.comps[i].coord] for r in reads for i in r.comps} | {owner[net.dusts[i].coord] for r in reads for i in r.dusts}
        src |= {port_owner[i] for r in reads for i in r.ports}
        if hasattr(x, "feeds"):
            src |= {owner[net.dusts[i].coord] for i in x.feeds}
        out |= {(owner[x.coord], s) for s in src if s != owner[x.coord]}
    return out


TILINGS = {
    "pitch2": lambda box: periodic(box, (box[0], 0, 0)),
    "oblique": lambda box: periodic(box, (box[0], 1, 1)),
    "plane": lambda box: periodic(box, (box[0], 0, 0), (0, 0, box[2])),
    "mirror_x": lambda box: ab_pair(box, (2 * box[0], 0, 0), "mirror_x"),
    "mirror_z": lambda box: ab_pair(box, (2 * box[0], 0, 0), "mirror_z"),
    "staggered": lambda box: ab_pair(box, (2 * box[0], 0, 0), "shift_half", (0, 1, 0)),
}


@pytest.mark.parametrize("kind", TILINGS)
def test_periodic_isolation_and_levels(kind):
    """If the encoder accepts a layout in a periodic world, no copy reads another copy's signals and the
    middle copy behaves as computed while its neighbours receive unrelated inputs."""
    ok = rejected = 0
    seed = 50_000
    while ok < 8 or rejected < 8:
        seed += 1
        rng = random.Random(seed)
        box = (rng.randint(1, 2), rng.randint(2, 3), rng.randint(2, 4))
        case = random_case(seed, box, 2)
        if case is None:
            continue
        c, ports, rng = case
        til = TILINGS[kind](box)
        n = 10
        wave = {p.name: random_wave(rng, n) for p in ports}
        tr = verify_fixed_circuit_in_cpsat(c, ports, wave, n, tiling=til)
        copies = til.neighbour_copies()
        world = til.build(c, copies)
        owner = {g(v): k for k, g in enumerate(copies) for v in c.blocks}
        cross = {(a, b) for a, b in _cross_reads(world, til.ports(ports, copies), owner) if a == 0}
        if tr.status != "OK":
            rejected += 1
            foreign_block = any(owner.get(q, 0) != 0 and world.get(q).block_type in PH.conductors for q in owner)
            assert cross or foreign_block, f"seed {seed}"
            continue
        ok += 1
        assert not cross, f"seed {seed}"
        if not tr.race_free():
            continue
        many = {f"{p}@{k}": (w if k == 0 else random_wave(rng, n)) for k in range(len(copies)) for p, w in wave.items()}
        run = simulate(world, til.ports(ports, copies), many, n, "random", seed)
        if run is None:
            continue
        for k in range(n):
            assert {p: x for p, x in run[k].items() if p in c.blocks} == {
                p: x for p, x in tr.levels[k].items() if p in c.blocks}, f"seed {seed} tick {k}"


def test_finite_stack_with_coupling():
    """Copies in a finite stack may influence each other; the encoder then tracks all of them."""
    done = coupled = 0
    seed = 90_000
    while done < 16:
        seed += 1
        case = random_case(seed, (random.Random(seed).randint(1, 2), 3, 3), 2)
        if case is None:
            continue
        c, ports, rng = case
        til = finite_stack((2, 3, 3), (2, 0, 0), 3)
        n = 9
        wave = {f"{p.name}@{k}": random_wave(rng, n) for p in ports for k in range(3)}
        tr = verify_fixed_circuit_in_cpsat(c, ports, wave, n, tiling=til)
        assert tr.status == "OK"
        done += 1
        if not tr.race_free():
            continue
        world = til.build(c)
        run = simulate(world, til.ports(ports), wave, n, "random", 1)
        if run is None:
            continue
        assert run == tr.levels, f"seed {seed}"
        coupled += bool(_cross_reads(world, til.ports(ports), {g(v): k for k, g in enumerate(til.reps) for v in c.blocks}))
    assert coupled > 3


def test_placements_and_volumes():
    g = Placement(-1, 1, (3, 0, 2))
    for p in ((0, 0, 0), (1, 2, 3)):
        assert g.inverse()(g(p)) == p
    assert periodic((2, 4, 5), (2, 0, 0)).cell_volume() == 40
    assert ab_pair((1, 4, 6), (2, 0, 0), "mirror_z").cell_volume() == 24
    assert periodic((3, 3, 3), (2, 1, 0), (0, 3, 0), (0, 0, 3)).cell_volume() == 18
    # A and B of a glide-mirrored pair see mirror images; in an up/down staggered pair they do not
    assert len(ab_pair((1, 4, 6), (2, 0, 0), "mirror_z").reps) == 1
    assert len(ab_pair((1, 4, 6), (2, 0, 0), "shift_half", (0, 1, 0)).reps) == 2


def test_overlapping_boxes_share_voxels():
    """Box wider than the pitch: colliding voxels may not both be filled, interlocking shapes are fine."""
    til = periodic((2, 2, 2), (1, 0, 1))
    s = Structure(Builder(), til, domains={v: palette_states(["SOLID"]) for v in til.voxels()}, prune=False)
    m = s.b.model
    m.maximize(sum(s.has(v, lambda t: t is T.SOLID) for v in til.voxels()))
    solver = cp_model.CpSolver()
    solver.parameters.num_workers = 1
    assert solver.solve(m) == cp_model.OPTIMAL
    # (0,y,0) and (1,y,1) fall on the same position; the rest is free
    assert solver.objective_value == 6
    til.build(s.circuit(solver))


def test_single_box_has_no_copies():
    assert single((2, 2, 2)).neighbour_copies() == [Placement()]
