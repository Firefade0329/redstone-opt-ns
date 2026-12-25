"""The attack programme must pass good circuits and break fragile ones, on both engines."""
import pytest
from test_z3_verifier import comparator_xor, d_latch, hex_cell, integrator, port, t_flip_flop

from src.core import Circuit, block
from src.physics.adversarial import (Attacker, Engine, attack_function, attack_pulsed, default_engines,
                                     integrator_reference, latch_reference, toggle_reference)

FEW = [Engine("simulator", -1), Engine("simulator", 1), Engine("game", 0, (3, 64, 5), 1),
       Engine("game", 0, (-9, 70, -6), 2, True)]
XOR = [{"A": a, "B": b} for a in (0, 15) for b in (0, 15)]


def xor(x):
    return {"Y": 15 * ((x["A"] > 0) != (x["B"] > 0))}


def test_flip_flop_survives_and_limits_are_measured():
    c, i, o = t_flip_flop()
    rep = attack_pulsed(c, i, o, toggle_reference("CLK", "Q"), [{"CLK": 15}], 8, engines=FEW,
                        tiles={"a": (0, 0, 0), "b": (5, 0, 0), "c": (0, 0, 7)})
    assert rep.survived, rep.failures[0]
    assert rep.pulse_widths_failed == [1, 2] and rep.pulse_widths_ok[0] == 3
    assert all(g is not None and g <= 8 for g in rep.min_safe_gap_gt.values())


def test_crosstalk_between_touching_copies_is_found():
    c, i, o = t_flip_flop()
    a = Attacker(c, i, o, toggle_reference("CLK", "Q"), 8, FEW)
    f = a.neighbours({"a": (0, 0, 0), "b": (4, 0, 0)}, [{"CLK": 15}])
    assert f is not None and "neighbours" in f.attack


def test_fragile_flip_flop_is_broken():
    c, i, o = t_flip_flop(slow_lock=True)
    rep = attack_pulsed(c, i, o, toggle_reference("CLK", "Q"), [{"CLK": 15}], 12, engines=FEW)
    assert not rep.survived
    f = rep.failures[0]
    assert f.expected != f.got and f.segments


def test_memories():
    c, i, o = hex_cell()
    ref = latch_reference("D", "W", "Q")
    pulses = [{"D": d, "W": 15} for d in (0, 5, 15)]
    rep = attack_pulsed(c, i, o, ref, pulses, 10, widths=range(4, 21, 4), required=(6, 20), engines=FEW)
    assert rep.survived, rep.failures[0]
    c, i, o = hex_cell(lossy=True)
    assert not attack_pulsed(c, i, o, ref, pulses, 10, widths=[8], required=(6, 20), engines=FEW).survived
    c, i, o = d_latch()
    ref = latch_reference("D", "EN", "Q", write_level=0, idle_level=15, analog=False)
    rep = attack_pulsed(c, i, o, ref, [{"D": 0, "EN": 0}, {"D": 15, "EN": 0}], 4, widths=range(1, 13), engines=FEW)
    assert rep.survived and 1 in rep.pulse_widths_failed


def test_integrator_walk():
    c, i, o = integrator()
    a = Attacker(c, i, o, integrator_reference("UP", "DN", "Q", 42, [({"UP": 15}, 16 * 42)]), 60, FEW)
    walk = [({"DN": 15}, 42 * 7), ({}, 60), ({"UP": 15}, 42 * 3), ({}, 75), ({"DN": 15}, 42 * 20), ({}, 60),
            ({"UP": 15}, 42 * 5), ({}, 60)]
    assert a.run(walk, "walk") is None
    assert a.run([({"DN": 15}, 42 * 20), ({}, 60), ({"UP": 15}, 30), ({}, 60)], "short") is not None


def test_combinational_attack():
    c, i, o = comparator_xor()
    rep = attack_function(c, i, o, xor, XOR, 4, tiles={"a": (0, 0, 0), "b": (5, 0, 0)}, engines=FEW)
    assert rep.survived, rep.failures[0]
    c, i, o = comparator_xor("COMP_CMP")
    assert not attack_function(c, i, o, xor, XOR, 4, engines=FEW).survived


def test_update_order_dependence_shows_up():
    """Two torches that switch each other off: which one wins depends on the update order."""
    c = Circuit(name="rs")
    for p, b in {(0, 1, 0): block("SOLID"), (1, 1, 0): block("TORCH", "E"), (2, 1, 0): block("DUST"),
                 (3, 1, 0): block("SOLID"), (3, 1, 1): block("TORCH", "S"), (3, 1, 2): block("DUST"),
                 (2, 1, 2): block("DUST"), (1, 1, 2): block("DUST"), (0, 1, 2): block("DUST"),
                 (0, 1, 1): block("DUST")}.items():
        c.set(p, b)
        c.set((p[0], 0, p[2]), block("SOLID"))
    ports = [port("S", 0, 0), port("R", 3, 0)], [port("Q", 3, 1)]
    from src.physics.adversarial import _Runner
    ends = set()
    for e in default_engines(12, 8):
        r = _Runner(c, *ports, e, None)
        r.begin({"S": 0, "R": 0})
        r.play({"S": 15, "R": 15}, 20)
        ends.add(r.play({"S": 0, "R": 0}, 20)["Q"])
    assert ends == {0, 15}


@pytest.mark.parametrize("turns", range(4))
def test_rotation_keeps_behaviour(turns):
    c, i, o = t_flip_flop()
    a = Attacker(c, i, o, toggle_reference("CLK", "Q"), 8, [Engine("game", 0, (2, 60, 9), turns)])
    assert a.run([({"CLK": 15}, 4), ({}, 8)] * 5, "pulses") is None
