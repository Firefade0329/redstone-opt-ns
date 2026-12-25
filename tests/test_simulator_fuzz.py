"""Random layouts under random input schedules: event simulator against the game-code port.

A run is *order independent* when shuffling ties, notification order and input timing never changes
the trajectory. Those runs must match the block-by-block port at every gt and at every world
position. Runs that do depend on order have no single right answer and are only counted.
"""
from __future__ import annotations

import random

import pytest

from src.core import AIR, BlockType, Circuit, PortSpec, block, load_physics
from src.physics.rules import placement_problems
from src.physics.simulator import StaticRedstoneSimulator
from src.physics.vanilla import VanillaWorld

T = BlockType
PH = load_physics()
SHUFFLES = 6
WORLDS = [((0, 0, 0), False), ((3, 7, 5), True), ((-9, 1, 12), False)]


class BurnedOut(Exception):
    """Recovery of a burnt torch hangs on unrelated block updates, which only the port models."""


def random_circuit(rng: random.Random) -> Circuit:
    c = Circuit()
    for y in range(rng.randint(2, 4)):
        for x in range(rng.randint(1, 4)):
            for z in range(rng.randint(2, 5)):
                if rng.random() > 0.7:
                    continue
                p = (x, y, z)
                if rng.random() < 0.45:
                    kind = rng.choice(["SOLID"] * 6 + ["GLASS", "SLAB_TOP", "TARGET", "TARGET", "RS_BLOCK"])
                    c.set(p, block(kind))
                    continue
                kind = rng.choice(["DUST"] * 4 + ["TORCH", "REPEATER", "COMP_CMP", "COMP_SUB"] * 2)
                if kind == "TORCH":
                    c.set(p, block(kind, rng.choice("NSEWU")))
                elif c.get((x, y - 1, z)).block_type not in PH.dust_support:
                    continue
                elif kind == "DUST":
                    c.set(p, block(kind, dot=rng.random() < 0.1))
                else:
                    c.set(p, block(kind, rng.choice("NSEW"), rng.randint(1, 4) if kind == "REPEATER" else 1))
    while bad := placement_problems(c):
        for p, _ in bad:
            c.set(p, AIR)
    return c


def random_case(seed: int):
    rng = random.Random(seed)
    c = random_circuit(rng)
    spots = [p for p, b in c.blocks.items() if b.block_type in (T.DUST, T.SOLID, T.TARGET, T.REPEATER, T.COMP_SUB)]
    if len(spots) < 3 or sum(b.block_type in (T.TORCH, T.REPEATER, T.COMP_CMP, T.COMP_SUB) for b in c.blocks.values()) < 2:
        return None
    ports = [PortSpec(name=f"I{i}", coord=p, domain="analog_15") for i, p in enumerate(rng.sample(spots, 3))]
    schedule, t = {}, 0
    for _ in range(8):
        schedule[t] = {p.name: rng.choice([0, 0, 15, 15, rng.randint(0, 15)]) for p in ports if rng.random() < 0.6}
        t += rng.choice([1, 2, 3, 4, 6, 10, 20, 20])
    return c, ports, schedule, max(schedule) + 25


def run_events(c, ports, schedule, n, order, seed=0):
    sim = StaticRedstoneSimulator(c, ports, order=order, seed=seed)
    out = []
    for t in range(n):
        s = sim.step(schedule.get(t))
        if s.burned_out:
            raise BurnedOut
        out.append({**s.dust, **s.comps})
    return out


def run_game_code(c, ports, schedule, n, origin, inputs_last):
    world = VanillaWorld(c, ports, origin=origin)
    world.place_all({})
    out = []
    for t in range(n):
        world.step(schedule.get(t), inputs_last)
        out.append(world.levels())
    return out


def compare(seed: int) -> str:
    case = random_case(seed)
    if case is None:
        return "skipped"
    try:
        ref = run_events(*case, "fifo")
        if any(run_events(*case, "random", s) != ref for s in range(SHUFFLES)):
            return "order dependent"
        for origin, last in WORLDS:
            got = run_game_code(*case, origin, last)
            if got != ref:
                # a few shuffles can miss a rare tie: look harder before calling it a mismatch
                if any(run_events(*case, "random", s) != ref for s in range(100, 160)):
                    return "order dependent"
                t = next(i for i in range(len(ref)) if got[i] != ref[i])
                diff = {p: (ref[t][p], got[t][p]) for p in ref[t] if ref[t][p] != got[t][p]}
                pytest.fail(f"seed {seed}, gt {t}, origin {origin}: (events, game code) = {diff}\n"
                            + "\n--\n".join(case[0].to_layers()) + f"\n{case[1]}\n{case[2]}")
    except BurnedOut:
        return "burnt torch"
    return "active" if any(f != ref[0] for f in ref) else "idle"


@pytest.mark.parametrize("block_of_seeds", range(4))
def test_event_simulator_matches_game_code(block_of_seeds):
    results = [compare(seed) for seed in range(block_of_seeds * 10_000, block_of_seeds * 10_000 + 1800)]
    assert results.count("active") >= 200, "the generator stopped producing interesting circuits"
