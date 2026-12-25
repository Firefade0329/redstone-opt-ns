"""Small layouts with hand-derived, gt-by-gt expectations from the Java 1.20-1.21 game code.

Every case runs on the event simulator (fixed and shuffled tie-breaking) and on the block-by-block
port of the game code at two world positions. ``trace[t]`` is the world at the end of gt ``t``;
inputs scheduled at ``t`` change in that same gt, so a 2 gt part answers at ``t + 2``.

Layout text: one string per layer from the ground up, rows north to south, columns west to east
(see ``Circuit.from_layers``).
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.core import BlockType, Circuit, Direction, PortSpec, block
from src.physics.rules import PlacementError, validate_placement
from src.physics.simulator import StaticRedstoneSimulator
from src.physics.vanilla import VanillaWorld

ENGINES = ["event", "event-shuffled", "game-code", "game-code-elsewhere"]
FLOOR = "## ## ## ## ##"


@pytest.fixture(params=ENGINES)
def engine(request):
    return request.param


def port(name, coord, mode="auto"):
    return PortSpec(name=name, coord=coord, domain="analog_15", drive_mode=mode)


class Trace(list):
    """List of ``{coord: level}`` with helpers to read one position over time."""

    def at(self, coord):
        return [frame[coord] for frame in self]

    def edges(self, coord):
        """``[(t, new level), ...]`` starting with the level at t = 0."""
        w = self.at(coord)
        return [(0, w[0])] + [(t, w[t]) for t in range(1, len(w)) if w[t] != w[t - 1]]


def play(engine, layers, ports=(), schedule=None, ticks=1, init=None, probes=(), settle=120, seed=1):
    circuit = layers if isinstance(layers, Circuit) else Circuit.from_layers(layers)
    schedule = schedule or {}
    outs = [PortSpec(name=str(p), coord=p) for p in probes]
    trace = Trace()
    if engine.startswith("event"):
        order = "random" if engine.endswith("shuffled") else "fifo"
        sim = StaticRedstoneSimulator(circuit, ports, outs, order=order, seed=seed)
        sim.reset(init)
        for t in range(-settle, ticks):
            snap = sim.step(schedule.get(t))
            if t >= 0:
                trace.append({**snap.dust, **snap.comps, **{p: snap.outputs[str(p)] for p in probes}})
    else:
        world = VanillaWorld(circuit, ports, outs, origin=(5, 9, -13) if engine.endswith("elsewhere") else (0, 0, 0))
        world.place_all(init)
        for t in range(-settle, ticks):
            world.step(schedule.get(t))
            if t >= 0:
                out = world.outputs()
                trace.append({**world.levels(), **{p: out[str(p)] for p in probes}})
    return trace


def still(engine, layers, ports=(), init=None, probes=()):
    """Settled levels under constant inputs."""
    return play(engine, layers, ports, init=init, probes=probes)[0]


# ------------------------------------------------------------------------------------------------
# dust: decay, shape, climbing
# ------------------------------------------------------------------------------------------------
def test_dust_loses_one_level_per_block(engine):
    w = still(engine, [" ".join(["##"] * 17), " ".join(["++"] * 17)], [port("A", (0, 1, 0))], {"A": 15})
    assert [w[(x, 1, 0)] for x in range(17)] == [15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 0]


def test_dust_takes_the_strongest_path(engine):
    w = still(engine, ["## ## ## ## ##", "++ ++ ++ ++ ++"], [port("A", (0, 1, 0)), port("B", (4, 1, 0))],
              {"A": 9, "B": 15})
    assert [w[(x, 1, 0)] for x in range(5)] == [11, 12, 13, 14, 15]


def test_dust_switches_off_instantly_without_ghost_loop(engine):
    ring = ["## ##\n## ##", "++ ++\n++ ++"]
    tr = play(engine, ring, [port("A", (0, 1, 0))], {2: {"A": 0}}, 4, {"A": 15})
    assert tr[1] == {(0, 1, 0): 15, (1, 1, 0): 14, (0, 1, 1): 14, (1, 1, 1): 13}
    assert set(tr[2].values()) == {0}


# (support of the upper dust, passes upwards, passes downwards)
@pytest.mark.parametrize("support,up,down", [("##", 14, 14), ("XX", 14, 14), ("GG", 14, 0), ("__", 14, 0)])
def test_diagonal_dust_through_solid_and_transparent_steps(engine, support, up, down):
    layers = ["## ..", f"++ {support}", ".. ++"]
    lo, hi = (0, 1, 0), (1, 2, 0)
    ports = [port("LO", lo), port("HI", hi)]
    assert still(engine, layers, ports, {"LO": 15})[hi] == up
    assert still(engine, layers, ports, {"HI": 15})[lo] == down


@pytest.mark.parametrize("lid,passes", [("..", True), ("GG", True), ("__", True), ("##", False), ("XX", False)])
def test_conductor_above_lower_dust_cuts_the_diagonal(engine, lid, passes):
    layers = ["## ..", "++ ##", f"{lid} ++"]
    lo, hi = (0, 1, 0), (1, 2, 0)
    ports = [port("LO", lo), port("HI", hi)]
    assert still(engine, layers, ports, {"LO": 15})[hi] == (14 if passes else 0)
    assert still(engine, layers, ports, {"HI": 15})[lo] == (14 if passes else 0)


@pytest.mark.parametrize("lid,north_power", [("RR", 0), ("GG", 0), ("##", 15)])
def test_redstone_block_does_not_cut_the_diagonal(engine, lid, north_power):
    """With the diagonal intact the lower dust is an east-west line and leaves the block north of
    it alone; once cut it is an isolated cross and powers that block."""
    layers = [".. ..\n## ..", "## ..\n++ ##", f".. ..\n{lid} ++"]
    lo, north = (0, 1, 1), (0, 1, 0)
    assert still(engine, layers, [port("LO", lo)], {"LO": 15}, [north])[north] == north_power


MASKS = {"": "NSEW", "N": "NS", "S": "NS", "E": "EW", "W": "EW", "NS": "NS", "EW": "EW", "NE": "NE", "NW": "NW",
         "SE": "SE", "SW": "SW", "NSE": "NSE", "NSW": "NSW", "NEW": "NEW", "SEW": "SEW", "NSEW": "NSEW"}


@pytest.mark.parametrize("connected", MASKS, ids=lambda m: m or "none")
def test_all_sixteen_pointing_masks(engine, connected):
    """Each side holds a solid block; a dust on top of it creates the connection on that side."""
    mid = (1, 1, 1)
    side = {"N": (1, 1, 0), "S": (1, 1, 2), "E": (2, 1, 1), "W": (0, 1, 1)}
    c = Circuit()
    c.set((1, 0, 1), block("SOLID"))
    c.set(mid, block("DUST"))
    for d, p in side.items():
        c.set(p, block("SOLID"))
        if d in connected:
            c.set((p[0], 2, p[2]), block("DUST"))
    w = still(engine, c, [port("A", mid)], {"A": 15}, list(side.values()))
    # a connected block also gets 14 from the dust on top, so 15 means "pointed at by the middle"
    assert {d for d, p in side.items() if w[p] == 15} == set(MASKS[connected])


def test_dot_powers_only_the_block_below(engine):
    layers = [".. ..\n## ..", "## ..\n+. ##"]
    w = still(engine, layers, [port("A", (0, 1, 1))], {"A": 15}, [(0, 0, 1), (0, 1, 0), (1, 1, 1)])
    assert (w[(0, 0, 1)], w[(0, 1, 0)], w[(1, 1, 1)]) == (15, 0, 0)


def test_dot_with_a_neighbour_becomes_a_line(engine):
    layers = ["## ## ..", "++ +. ##"]
    w = still(engine, layers, [port("A", (0, 1, 0))], {"A": 15}, [(2, 1, 0)])
    assert w[(2, 1, 0)] == 14


@pytest.mark.parametrize("north,east_power,north_power", [("##", 14, 0), ("XX", 0, 14)])
def test_target_block_pulls_the_dust_around(engine, north, east_power, north_power):
    layers = [".. .. ..\n## ## ..", f".. {north} ..\n++ ++ ##"]
    w = still(engine, layers, [port("A", (0, 1, 1))], {"A": 15}, [(2, 1, 1), (1, 1, 0)])
    assert (w[(2, 1, 1)], w[(1, 1, 0)]) == (east_power, north_power)


@pytest.mark.parametrize("rep,connects", [("1>", True), ("1<", True), ("1^", False), ("1v", False)])
def test_dust_connects_to_a_repeater_only_along_its_axis(engine, rep, connects):
    """The dust has the repeater to its east; it keeps powering the block north of it only if the
    repeater does not turn it into an east-west line."""
    layers = [".. ..\n## ##", f"## ..\n++ {rep}"]
    w = still(engine, layers, [port("A", (0, 1, 1))], {"A": 15}, [(0, 1, 0)])
    assert w[(0, 1, 0)] == (0 if connects else 15)


# ------------------------------------------------------------------------------------------------
# block power
# ------------------------------------------------------------------------------------------------
def test_dust_powers_blocks_weakly(engine):
    """Weak power reaches repeaters, comparators and torches but not another dust."""
    w = still(engine, ["## .. ##", "++ ## ++"], [port("A", (0, 1, 0))], {"A": 9}, [(1, 1, 0)])
    assert w[(1, 1, 0)] == 9 and w[(2, 1, 0)] == 0
    assert still(engine, ["## .. ##", "++ ## 1>"], [port("A", (0, 1, 0))], {"A": 9})[(2, 1, 0)] == 15
    assert still(engine, ["## .. ##", "++ ## c>"], [port("A", (0, 1, 0))], {"A": 9})[(2, 1, 0)] == 9
    assert still(engine, ["## .. ..", "++ ## t>"], [port("A", (0, 1, 0))], {"A": 9})[(2, 1, 0)] == 0


def test_repeater_powers_a_block_strongly(engine):
    """Dust beside and on top of the block lights up."""
    layers = ["## ## .. ##", "++ 1> ## ++", ".. .. ++ .."]
    w = still(engine, layers, [port("A", (0, 1, 0))], {"A": 1}, [(2, 1, 0)])
    assert (w[(1, 1, 0)], w[(2, 1, 0)], w[(3, 1, 0)], w[(2, 2, 0)]) == (15, 15, 15, 15)


def test_comparator_powers_a_block_with_its_own_level(engine):
    w = still(engine, ["## ## .. ##", "++ c> ## ++"], [port("A", (0, 1, 0))], {"A": 6}, [(2, 1, 0)])
    assert (w[(2, 1, 0)], w[(3, 1, 0)]) == (6, 6)


@pytest.mark.parametrize("wall", ["GG", "__", "RR"])
def test_non_conductors_do_not_pass_power(engine, wall):
    if wall == "RR":                       # a redstone block is a source, yet carries nothing into a block behind it
        w = still(engine, [".. .. ..", "RR ## t>"], probes=[(1, 1, 0)])
        assert w[(1, 1, 0)] == 0 and w[(2, 1, 0)] == 15
    else:
        w = still(engine, ["## ## .. ##", f"++ 1> {wall} ++"], [port("A", (0, 1, 0))], {"A": 15})
        assert w[(1, 1, 0)] == 15 and w[(3, 1, 0)] == 0


def test_dust_on_top_powers_the_block_but_dust_underneath_does_not(engine):
    on_top = still(engine, ["## ..", "## t>", "++ .."], [port("A", (0, 2, 0))], {"A": 3})
    assert on_top[(1, 1, 0)] == 0
    below = still(engine, ["## ..", "++ ..", "## t>"], [port("A", (0, 1, 0))], {"A": 15}, [(0, 2, 0)])
    assert below[(0, 2, 0)] == 0 and below[(1, 2, 0)] == 15


def test_torch_powers_the_block_above_strongly_and_no_block_beside_it(engine):
    layers = ["## ..", "tu ##", "## ++"]
    w = still(engine, layers, probes=[(0, 2, 0)])
    assert w[(0, 2, 0)] == 15 and w[(1, 2, 0)] == 15
    beside = still(engine, ["## .. ##", "tu ## 1>"], probes=[(1, 1, 0)])
    assert beside[(1, 1, 0)] == 0 and beside[(2, 1, 0)] == 0


def test_wall_torch_powers_the_block_above_and_dust_below(engine):
    # dust (1,1,0) lies under the torch (1,2,0) hanging on the block (0,2,0)
    layers = [".. ##", ".. ++", "## t>", ".. ##", ".. ++"]
    w = still(engine, layers, probes=[(1, 3, 0), (0, 2, 0)])
    assert (w[(1, 1, 0)], w[(1, 3, 0)], w[(1, 4, 0)], w[(0, 2, 0)]) == (15, 15, 15, 0)


def test_torch_inverts_after_2_gt(engine):
    tr = play(engine, ["## .. ..", "++ ## t>"], [port("A", (0, 1, 0))], {0: {"A": 1}, 10: {"A": 0}}, 16)
    assert tr.edges((2, 1, 0)) == [(0, 15), (2, 0), (12, 15)]


# ------------------------------------------------------------------------------------------------
# comparators
# ------------------------------------------------------------------------------------------------
COMP = "## ## ##\n## ## ##"          # floor under both rows


@pytest.mark.parametrize("mode,rear,side,out", [
    ("c", 15, 15, 15), ("c", 8, 7, 8), ("c", 7, 8, 0), ("c", 1, 1, 1), ("c", 0, 0, 0), ("c", 5, 0, 5),
    ("s", 15, 4, 11), ("s", 7, 7, 0), ("s", 4, 15, 0), ("s", 9, 0, 9), ("s", 15, 14, 1)])
def test_comparator_arithmetic(engine, mode, rear, side, out):
    layers = [COMP, f".. ++ ..\n++ {mode}> ++"]
    ports = [port("R", (0, 1, 1)), port("S", (1, 1, 0))]
    tr = play(engine, layers, ports, {0: {"R": rear, "S": side}}, 6)
    assert tr.at((1, 1, 1)) == [0, 0] + [out] * 4
    assert tr[-1][(2, 1, 1)] == out


def test_comparator_uses_the_stronger_side(engine):
    layers = ["\n".join(["## ##"] * 3), ".. ++\n++ s>\n.. ++"]
    ports = [port("R", (0, 1, 1)), port("N", (1, 1, 0)), port("S", (1, 1, 2))]
    assert still(engine, layers, ports, {"R": 15, "N": 3, "S": 9})[(1, 1, 1)] == 6


def test_comparator_side_ignores_powered_blocks_and_torches(engine):
    powered = [COMP, ".. ## ..\n++ s> .."]
    ports = [port("R", (0, 1, 1)), port("B", (1, 1, 0), "strong")]
    assert still(engine, powered, ports, {"R": 12, "B": 15}, [(1, 1, 0)]) == {(0, 1, 1): 12, (1, 1, 1): 12, (1, 1, 0): 15}
    torch = [COMP, ".. tu ..\n++ s> .."]
    assert still(engine, torch, ports[:1], {"R": 12})[(1, 1, 1)] == 12


def test_comparator_side_reads_redstone_block(engine):
    assert still(engine, [COMP, ".. RR ..\n++ s> .."], [port("R", (0, 1, 1))], {"R": 15})[(1, 1, 1)] == 0
    assert still(engine, [COMP, ".. RR ..\n++ c> .."], [port("R", (0, 1, 1))], {"R": 15})[(1, 1, 1)] == 15


@pytest.mark.parametrize("side,out", [("1v", 0), ("cv", 10), ("1>", 15), ("1^", 15), ("c<", 15)])
def test_comparator_side_reads_only_diodes_pointing_at_it(engine, side, out):
    layers = ["## ## ##\n## ## ##\n## ## ##", f".. ++ ..\n.. {side} ..\n++ s> .."]
    ports = [port("R", (0, 1, 2)), port("S", (1, 1, 0))]
    assert still(engine, layers, ports, {"R": 15, "S": 5})[(1, 1, 2)] == out


@pytest.mark.parametrize("rear", ["RR", "tu"])
def test_comparator_rear_reads_redstone_block_and_torch(engine, rear):
    assert still(engine, ["## ##", f"{rear} c>"])[(1, 1, 0)] == 15


def test_comparator_reads_strong_and_weak_power_through_one_block(engine):
    # dust 11 -> block -> comparator -> block -> comparator
    w = still(engine, ["## .. ## .. ##", "++ ## c> ## c>"], [port("A", (0, 1, 0))], {"A": 11})
    assert (w[(2, 1, 0)], w[(4, 1, 0)]) == (11, 11)


def test_comparator_loop_keeps_its_level(engine):
    layers = ["## ## ##\n## ## ##", "++ c> ##\n## c< ++"]
    a = (0, 1, 0)
    tr = play(engine, layers, [port("A", a)], {0: {"A": 9}, 8: {"A": 0}, 40: {"A": 12}, 48: {"A": 0}}, 90)
    assert tr.edges(a) == [(0, 9), (40, 12)]
    assert tr.edges((1, 1, 1)) == [(0, 0), (4, 9), (44, 12)]


def test_comparator_dust_loop_decays_by_two_per_turn(engine):
    layers = ["## ## ##\n## ## ##", "++ c> ++\n++ c< ++"]
    a = (0, 1, 0)
    tr = play(engine, layers, [port("A", a)], {0: {"A": 15}, 6: {"A": 0}}, 45)
    assert tr.edges(a) == [(0, 15), (6, 13), (10, 11), (14, 9), (18, 7), (22, 5), (26, 3), (30, 1), (34, 0)]


def test_comparator_outputs_the_level_present_when_its_tick_fires(engine):
    tr = play(engine, ["## ##", "++ c>"], [port("A", (0, 1, 0))], {0: {"A": 5}, 1: {"A": 12}}, 6)
    assert tr.at((1, 1, 0)) == [0, 0, 12, 12, 12, 12]


# ------------------------------------------------------------------------------------------------
# repeaters
# ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_repeater_delay_and_full_strength_output(engine, n):
    tr = play(engine, ["## ## ##", f"++ {n}> ++"], [port("A", (0, 1, 0))], {0: {"A": 1}, 20: {"A": 0}}, 40)
    assert tr.edges((1, 1, 0)) == [(0, 0), (2 * n, 15), (20 + 2 * n, 0)]
    assert tr.edges((2, 1, 0)) == tr.edges((1, 1, 0))


@pytest.mark.parametrize("n,width", [(1, 1), (2, 1), (2, 3), (3, 5), (4, 1), (4, 2), (4, 5), (4, 7)])
def test_short_on_pulse_is_stretched_to_the_delay(engine, n, width):
    tr = play(engine, ["## ##", f"++ {n}>"], [port("A", (0, 1, 0))], {0: {"A": 15}, width: {"A": 0}}, 40)
    assert tr.edges((1, 1, 0)) == [(0, 0), (2 * n, 15), (4 * n, 0)]


@pytest.mark.parametrize("n,width", [(1, 1), (2, 3), (4, 1), (4, 4), (4, 7)])
def test_short_off_pulse_is_swallowed(engine, n, width):
    tr = play(engine, ["## ##", f"++ {n}>"], [port("A", (0, 1, 0))], {0: {"A": 0}, width: {"A": 15}}, 40, {"A": 15})
    assert tr.edges((1, 1, 0)) == [(0, 15)]


def test_longer_off_pulse_passes(engine):
    tr = play(engine, ["## ##", "++ 1>"], [port("A", (0, 1, 0))], {0: {"A": 0}, 3: {"A": 15}}, 12, {"A": 15})
    assert tr.edges((1, 1, 0)) == [(0, 15), (2, 0), (5, 15)]


def test_one_gt_pulse_is_ignored_by_torch_and_comparator(engine):
    pulse = {0: {"A": 15}, 1: {"A": 0}}
    assert play(engine, ["## .. ..", "++ ## t>"], [port("A", (0, 1, 0))], pulse, 10).edges((2, 1, 0)) == [(0, 15)]
    assert play(engine, ["## ##", "++ c>"], [port("A", (0, 1, 0))], pulse, 10).edges((1, 1, 0)) == [(0, 0)]


def test_two_gt_pulse_from_a_repeater_is_seen_by_repeaters_only(engine):
    """The first repeater turns off (very high priority) before the torch or comparator behind it
    runs, so those never react. A second repeater turns on regardless and repeats the pulse."""
    pulse = {0: {"A": 15}, 1: {"A": 0}}
    a = [port("A", (0, 1, 0))]
    first = [(0, 0), (2, 15), (4, 0)]
    comp = play(engine, ["## ## ##", "++ 1> c>"], a, pulse, 12)
    assert comp.edges((1, 1, 0)) == first and comp.edges((2, 1, 0)) == [(0, 0)]
    torch = play(engine, ["## ## .. ..", "++ 1> ## t>"], a, pulse, 12)
    assert torch.edges((1, 1, 0)) == first and torch.edges((3, 1, 0)) == [(0, 15)]
    rep = play(engine, ["## ## ## ##", "++ 1> 1> 1>"], a, pulse, 14)
    assert rep.edges((2, 1, 0)) == [(0, 0), (4, 15), (6, 0)]
    assert rep.edges((3, 1, 0)) == [(0, 0), (6, 15), (8, 0)]


def lock_layout(main, locker="1v"):
    """Data dust west of the main repeater, lock dust two north of it."""
    return ["## ##\n## ##\n## ##", f".. ++\n.. {locker}\n++ {main}"]


LOCK_PORTS = [port("D", (0, 1, 2)), port("L", (1, 1, 0))]
MAIN = (1, 1, 2)


@pytest.mark.parametrize("locker", ["1v", "cv", "sv"])
def test_locked_repeater_ignores_its_input(engine, locker):
    off = play(engine, lock_layout("1>", locker), LOCK_PORTS, {0: {"D": 15}, 20: {"L": 0}}, 30, {"L": 1})
    assert off.edges(MAIN) == [(0, 0), (24, 15)]              # locker off at 22, then 2 gt delay
    on = play(engine, lock_layout("1>", locker), LOCK_PORTS, {0: {"L": 1}, 10: {"D": 0}, 20: {"L": 0}}, 30, {"D": 15})
    assert on.edges(MAIN) == [(0, 15), (24, 0)]


def test_dust_and_powered_block_do_not_lock(engine):
    for neighbour, mode in (("++", "auto"), ("##", "strong")):
        layers = ["## ##\n## ##", f".. {neighbour}\n++ 1>"]
        ports = [port("D", (0, 1, 1)), port("L", (1, 1, 0), mode)]
        tr = play(engine, layers, ports, {0: {"D": 15}}, 6, {"L": 15})
        assert tr.edges((1, 1, 1)) == [(0, 0), (2, 15)]


def test_unlock_before_the_booked_tick_keeps_the_original_time(engine):
    # locked during gt 3..5, the tick booked at 0 still fires at 8
    tr = play(engine, lock_layout("4>"), LOCK_PORTS, {0: {"D": 15}, 1: {"L": 15}, 4: {"L": 0}}, 30)
    assert tr.edges((1, 1, 1)) == [(0, 0), (3, 15), (6, 0)]
    assert tr.edges(MAIN) == [(0, 0), (8, 15)]


def test_tick_that_fires_while_locked_is_lost(engine):
    tr = play(engine, lock_layout("4>"), LOCK_PORTS, {0: {"D": 15}, 1: {"L": 15}, 10: {"L": 0}}, 40)
    assert tr.edges(MAIN) == [(0, 0), (20, 15)]               # unlocked at 12, full delay from there


def test_booked_turn_on_fires_even_if_the_input_vanished_during_the_lock(engine):
    sched = {0: {"D": 15}, 1: {"L": 15}, 4: {"L": 0}, 5: {"D": 0}}
    tr = play(engine, lock_layout("4>"), LOCK_PORTS, sched, 40)
    assert tr.edges(MAIN) == [(0, 0), (8, 15), (16, 0)]


# ------------------------------------------------------------------------------------------------
# order inside one gt
# ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("seed", range(4))
def test_repeaters_run_before_comparators_due_in_the_same_gt(engine, seed):
    layers = ["## ## ## ##\n## ## ## ##", ".. .. .. ++\n++ 1> ++ s>"]
    ports = [port("SIDE", (3, 1, 0)), port("MID", (2, 1, 1)), port("A", (0, 1, 1))]
    comp = (3, 1, 1)
    # turning off: when the comparator fires at 2 its rear is already 0, the 10 is never seen
    off = play(engine, layers, ports, {0: {"SIDE": 5, "A": 0}}, 12, {"SIDE": 15, "A": 15}, seed=seed)
    assert off.edges((1, 1, 1)) == [(0, 15), (2, 0)] and off.edges(comp) == [(0, 0)]
    # turning on: the comparator jumps to 15 without showing the 5 it was booked for
    on = play(engine, layers, ports, {0: {"MID": 5, "A": 15}}, 12, seed=seed)
    assert on.edges(comp) == [(0, 0), (2, 15)]


@pytest.mark.parametrize("seed", range(4))
def test_lock_released_in_the_gt_the_locked_tick_is_due(engine, seed):
    # locker on during 1..3, off at 4 before the main repeater's tick booked at 0 for 4
    sched = {-1: {"L": 15}, 0: {"D": 15}, 2: {"L": 0}}
    tr = play(engine, lock_layout("2>"), LOCK_PORTS, sched, 20, seed=seed)
    assert tr.edges((1, 1, 1)) == [(0, 0), (1, 15), (4, 0)]
    assert tr.edges(MAIN) == [(0, 0), (4, 15)]


# ------------------------------------------------------------------------------------------------
# latches and torch burn-out
# ------------------------------------------------------------------------------------------------
LATCH = ["## ## ##\n## ## ##", "XX t> ++\n++ t< XX"]
T1, T2 = (1, 1, 0), (1, 1, 1)
R1, R2 = port("R1", (0, 1, 0)), port("R2", (2, 1, 1))


def test_rs_nor_latch_holds_both_states(engine):
    sched = {0: {"R1": 15}, 10: {"R1": 0}, 40: {"R2": 15}, 50: {"R2": 0}, 80: {"R1": 15}, 90: {"R1": 0}}
    tr = play(engine, LATCH, [R1, R2], {-60: {"R2": 0}, **sched}, 120, {"R2": 15})
    assert tr.edges(T1) == [(0, 15), (2, 0), (44, 15), (82, 0)]
    assert tr.edges(T2) == [(0, 0), (4, 15), (42, 0), (84, 15)]


def test_rs_nor_simultaneous_release_settles_and_depends_on_update_order():
    def winner(tr):
        assert len(tr) == 60 and {tr[1][T1], tr[1][T2]} == {0}
        assert len(tr.edges(T1)) + len(tr.edges(T2)) == 3      # one torch lights at gt 2, nothing else ever happens
        assert sorted((tr[-1][T1], tr[-1][T2])) == [0, 15] and tr[2] == tr[-1]
        return "T1" if tr[-1][T1] else "T2"

    both = {"R1": 15, "R2": 15}
    release_12, release_21 = {0: {"R1": 0, "R2": 0}}, {0: {"R2": 0, "R1": 0}}
    # the host that loses power first books the earlier tick and wins
    assert winner(play("game-code", LATCH, [R1, R2], release_12, 60, both)) == "T1"
    assert winner(play("game-code", LATCH, [R1, R2], release_21, 60, both)) == "T2"
    assert winner(play("event", LATCH, [R1, R2], release_12, 60, both)) == "T1"
    assert winner(play("event", LATCH, [R2, R1], release_12, 60, both)) == "T2"
    seen = {winner(play("event-shuffled", LATCH, [R1, R2], release_12, 60, both, seed=s)) for s in range(12)}
    assert seen == {"T1", "T2"}


TORCH = ["## .. ..", "++ ## t>"]


def clock(high, low, cycles):
    p = high + low
    return {t: {"A": v} for k in range(cycles) for t, v in ((k * p, 15), (k * p + high, 0))}


def test_torch_burns_out_on_the_eighth_turn_off_within_60_gt(engine):
    # period 6: turn-offs at 2, 8, ... 44 (the 8th). The input goes low for good at 45.
    tr = play(engine, TORCH, [port("A", (0, 1, 0))], clock(3, 3, 8), 230)
    w = tr.at((2, 1, 0))
    assert [t for t in range(1, 44 + 1) if w[t - 1] and not w[t]] == [2, 8, 14, 20, 26, 32, 38, 44]
    assert set(w[44:204]) == {0} and set(w[204:]) == {15}     # retried 160 gt after burning out


@pytest.mark.parametrize("high,low,burns", [(4, 4, True), (5, 4, False), (5, 5, False)])
def test_burn_out_threshold(engine, high, low, burns):
    """7 periods of 8 gt fit into the 60 gt window, 7 periods of 9 gt do not."""
    p = high + low
    w = play(engine, TORCH, [port("A", (0, 1, 0))], clock(high, low, 25), 25 * p).at((2, 1, 0))
    offs = [t for t in range(1, len(w)) if w[t - 1] and not w[t]]
    assert offs == [2 + k * p for k in range(8 if burns else 25)]


def test_torch_clock_that_unpowers_itself_burns_out_and_stays_off(engine):
    # host target, torch east of it, dust loop back into the host: toggles every 2 gt
    layers = ["## ##\n## ##", "XX t>\n++ ++"]
    w = play(engine, layers, ticks=300, settle=0).at((1, 1, 0))
    offs = [t for t in range(len(w)) if not w[t] and (t == 0 or w[t - 1])]
    assert offs == [1 + 4 * k for k in range(8)]              # first tick is booked one gt before t = 0
    assert set(w[offs[-1]:]) == {0}                           # the 2 gt retry came too early, no other is booked


# ------------------------------------------------------------------------------------------------
# placement
# ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("layers,ok", [
    (["##", "++"], True), (["GG", "++"], True), (["__", "++"], True), (["RR", "++"], True), (["..", "++"], False),
    (["##", "1>"], True), (["GG", "1>"], True), (["GG", "s>"], True), (["__", "c>"], True), (["++", "1>"], False),
    (["##", "tu"], True), (["XX", "tu"], True), (["## t>"], True), (["__ t>"], False), ([".. t>"], False)])
def test_placement(layers, ok):
    c = Circuit.from_layers(layers)
    if ok:
        validate_placement(c)
    else:
        with pytest.raises(PlacementError):
            validate_placement(c)


def test_directions_are_output_directions():
    """Pins the convention used by every layout above: ``1>`` reads from the west, drives the east."""
    c = Circuit.from_layers(["## ##", "++ 1>"])
    assert c.get((1, 1, 0)).direction is Direction.E


# ------------------------------------------------------------------------------------------------
# independently written case file
# ------------------------------------------------------------------------------------------------
CASES = json.loads((Path(__file__).parent / "data" / "redstone_cases.json").read_text(encoding="utf-8"))["cases"]


def _case_circuit(case):
    c = Circuit()
    for b in case["layout"]:
        if b["type"] != "LEVER":            # the lever is replaced by driving `equivalent_dust`
            c.set(tuple(b["pos"]), block(b["type"], b.get("dir", "U"), b.get("delay", 1), b.get("dust_dot", False)))
    return c


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["id"])
def test_independent_case_file(engine, case):
    """91 cases derived separately from the same sources (``tests/data/redstone_cases.json``).

    They start from given outputs with nothing scheduled, and inputs change after the scheduled
    ticks of the same gt.
    """
    circuit = _case_circuit(case)
    ports = [port(i["name"], tuple(i["equivalent_dust"]), "direct") for i in case["inputs"]]
    start = {tuple(map(int, k.split(","))): v for k, v in case["initial_state"].items()}
    frames = []
    if engine.startswith("event"):
        sim = StaticRedstoneSimulator(circuit, ports, order="random" if engine.endswith("shuffled") else "fifo")
        st = sim.initial_state()
        st.out = [start[c.coord] for c in sim.net.comps]
        st.dust = [start[d.coord] for d in sim.net.dusts]
        st.due = [None] * len(st.due)
        st.t = -1                            # the first tick is t = 0
        for t in range(case["ticks"]):
            sim.advance(st)
            for i, inp in enumerate(case["inputs"]):
                sim._apply_input(st, i, inp["wave"][t], ())
            snap = sim.snapshot(st)
            frames.append({**snap.dust, **snap.comps})
    else:
        world = VanillaWorld(circuit, ports, origin=(5, 9, -13) if engine.endswith("elsewhere") else (0, 0, 0))
        o = world.origin
        for (x, y, z), v in start.items():
            p, t = (x + o[0], y + o[1], z + o[2]), circuit.get((x, y, z)).block_type
            if p in world.dust:
                world.dust[p] = v
            elif p in world.lit:
                world.lit[p] = v > 0
            else:
                world.powered[p] = v > 0
                if t is not BlockType.REPEATER:
                    world.comp_out[p] = v
        world.time = -1
        for t in range(case["ticks"]):
            world.step({i["name"]: i["wave"][t] for i in case["inputs"]}, inputs_last=True)
            frames.append(world.levels())
    traces = {",".join(map(str, p)): [f[p] for f in frames] for p in frames[0]}
    assert traces in (case["allowed"] or [case["expected"]])
