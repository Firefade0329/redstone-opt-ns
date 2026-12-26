"""Proof tools on hand-made circuits: each one is proven by Z3 and by exhaustive search, and a broken
variant of each must be refuted with a counterexample that also fails in the simulator."""
import copy
import gzip
import random

import pytest

from src.core import AIR, BlockType, Circuit, PortSpec, block
from src.core.spec import CircuitSpec, TruthTableRow
from src.meta_agent.dsl import flat_netlist, netlist_simulator
from src.physics.rules import placement_problems
from src.physics.simulator import StaticRedstoneSimulator
from src.solver.place_route import Netlist
from src.verifier import explicit as ex
from src.verifier import z3_closure as zc
from src.verifier import z3_equiv as ze
from src.verifier.__main__ import main as recheck_main
from src.verifier.certificate import Certificate, recheck_certificate, write_certificate


def flat(parts: dict, name: str) -> Circuit:
    """Parts at (x, z) on a stone floor: every circuit here is a single layer."""
    c = Circuit(name=name)
    for (x, z), b in parts.items():
        c.set((x, 1, z), b if not isinstance(b, str) else block(b))
        c.set((x, 0, z), block("SOLID"))
    return c


def port(name, x, z, domain="binary_15"):
    return PortSpec(name=name, coord=(x, 1, z), domain=domain)


def torch_nor():
    c = flat({(0, 0): "SOLID", (-1, 0): block("REPEATER", "E"), (0, -1): block("REPEATER", "S"),
              (1, 0): block("TORCH", "E")}, "torch_nor")
    return c, [port("A", -1, 0), port("B", 0, -1)], [port("Y", 1, 0)]


def comparator_xor(mode="COMP_SUB"):
    parts = {(1, 0): "DUST", (0, 1): "DUST", (0, 0): block("COMP_SUB", "N"), (1, 1): block(mode, "S")}
    for p in [(0, -1), (-1, -1), (-2, -1), (-2, 0), (-2, 1), (-2, 2), (-2, 3), (-1, 3), (0, 3), (1, 3), (1, 2)]:
        parts[p] = "DUST"
    return flat(parts, "comparator_xor"), [port("A", 1, 0), port("B", 0, 1)], [port("Y", -2, 1)]


def rs_nor(cut=False):
    parts = {(0, 0): "SOLID", (1, 0): block("TORCH", "E"), (2, 0): "DUST", (3, 0): "SOLID",
             (3, 1): block("TORCH", "S"), (3, 2): "DUST", (2, 2): "DUST", (1, 2): "DUST", (0, 2): "DUST",
             (0, 1): "DUST"}
    if cut:
        del parts[(1, 2)]
    return flat(parts, "rs_nor"), [port("S", 0, 0), port("R", 3, 0)], [port("Q", 3, 1)]


def d_latch(lock="REPEATER"):
    side = block(lock, "E") if lock == "REPEATER" else block("TORCH", "E")
    parts = {(1, 1): block("REPEATER", "S"), (0, 1): side}
    if lock != "REPEATER":
        parts[(-1, 1)] = "SOLID"
    return flat(parts, "d_latch"), [port("D", 1, 1), port("EN", 0 if lock == "REPEATER" else -1, 1)], [port("Q", 1, 1)]


def hex_cell(lossy=False, racy=False):
    parts = {(1, 0): block("COMP_SUB", "E"), (1, 1): block("COMP_CMP", "W"), (2, 0): "DUST" if lossy else "SOLID",
             (2, 1): "DUST", (0, 1): "SOLID", (0, 0): "DUST", (1, -1): block("REPEATER", "S"),
             (3, 1): block("COMP_SUB", "W"), (3, 2): "DUST", (4, 2): block("TORCH", "W"), (5, 2): "SOLID"}
    for p in [(1, -2), (2, -2), (3, -2), (4, -2), (5, -2), (5, -1), (5, 0), (5, 1)]:
        parts[p] = "DUST"
    if racy:                                                # clears two gt earlier, while D is still closed
        parts[(1, -1)] = "DUST"
    return (flat(parts, "hex_cell"), [port("D", 3, 1, "analog_15"), port("W", 1, -1 if racy else -2)],
            [port("Q", 1, 1, "analog_15")])


def t_flip_flop(slow_lock=False):
    parts = {(1, 1): block("REPEATER", "E"), (2, 1): block("REPEATER", "E"),
             (1, 0): block("REPEATER", "S", 4 if slow_lock else 1), (2, 0): block("REPEATER", "S"),
             (1, -2): "DUST", (1, -1): "SOLID", (2, -2): "SOLID", (2, -1): block("TORCH", "S"),
             (3, 1): "SOLID", (3, 2): block("TORCH", "S")}
    for p in [(3, 3), (2, 3), (1, 3), (0, 3), (0, 2), (0, 1)]:
        parts[p] = "DUST"
    return flat(parts, "t_flip_flop"), [port("CLK", 1, -2)], [port("Q", 3, 1)]


def integrator():
    """Loop of two inverters. ``UP`` weakens the inverted half by one, ``DN`` the straight half."""
    parts = {}
    for dx, dz in ((0, 0), (2, 3)):
        for (x, z), b in {(-2, 0): "RS_BLOCK", (-1, 0): block("COMP_SUB", "E"), (0, 0): "DUST", (1, 0): "DUST",
                          (0, 1): block("COMP_SUB", "S"), (1, 1): block("COMP_CMP", "S"), (0, 2): "SOLID",
                          (1, 2): "DUST", (-1, 1): block("REPEATER", "E")}.items():
            parts[(x + dx, z + dz)] = b
    parts[(3, 6)] = block("COMP_CMP", "S")
    parts[(3, 7)] = parts[(-4, 7)] = parts[(-4, -2)] = parts[(-1, -2)] = "SOLID"
    for x in range(-3, 3):
        parts[(x, 7)] = block("COMP_CMP", "W")
    for z in range(-1, 7):
        parts[(-4, z)] = block("COMP_CMP", "N")
    parts[(-3, -2)] = parts[(-2, -2)] = block("COMP_CMP", "E")
    parts[(-1, -1)] = "DUST"
    return (flat(parts, "integrator"), [port("UP", -1, 1), port("DN", 1, 4)], [port("Q", -1, -1, "analog_15")])


NOR = [TruthTableRow(inputs={"A": a, "B": b}, outputs={"Y": 0 if a or b else 15}) for a in (0, 15) for b in (0, 15)]
XOR = [TruthTableRow(inputs={"A": a, "B": b}, outputs={"Y": 15 if a != b else 0}) for a in (0, 15) for b in (0, 15)]
on, off = ex.is_on, ex.is_off


# ------------------------------------------------------------------------------------------------
# the symbolic step and the explicit successor function against the simulator
# ------------------------------------------------------------------------------------------------
def random_layout(rng):
    c = Circuit()
    for y in range(rng.randint(2, 4)):
        for x in range(rng.randint(1, 4)):
            for z in range(rng.randint(2, 5)):
                if rng.random() < 0.3:
                    continue
                k = rng.choice(["SOLID"] * 3 + ["GLASS", "SLAB_TOP", "TARGET", "RS_BLOCK"] if rng.random() < 0.45
                               else ["DUST"] * 4 + ["TORCH"] + ["REPEATER", "COMP_CMP", "COMP_SUB"] * 2)
                c.set((x, y, z), block(k, rng.choice("NSEWU")) if k == "TORCH" else
                      block(k, rng.choice("NSEW"), rng.randint(1, 4) if k == "REPEATER" else 1)
                      if k in ("REPEATER", "COMP_CMP", "COMP_SUB") else block(k))
    while bad := placement_problems(c):
        for p, _ in bad:
            c.set(p, AIR)
    return c


def test_steps_agree_with_simulator():
    tested = raced = 0
    for seed in range(5000):
        rng = random.Random(seed)
        c = random_layout(rng)
        spots = [p for p, b in c.blocks.items() if b.block_type in
                 (BlockType.DUST, BlockType.SOLID, BlockType.TARGET, BlockType.REPEATER, BlockType.COMP_SUB)]
        timed = sum(b.block_type in (BlockType.TORCH, BlockType.REPEATER, BlockType.COMP_CMP, BlockType.COMP_SUB)
                    for b in c.blocks.values())
        if len(spots) < 2 or timed < 2:
            continue
        ports = [PortSpec(name=f"I{i}", coord=p, domain="analog_15") for i, p in enumerate(rng.sample(spots, 2))]
        sim = StaticRedstoneSimulator(c, ports)
        sim.settle({}, 60)
        if sim.state.burned:
            continue
        net = ex.flatten(sim.net)
        stepper, sym = ex.Stepper(net), ze.SymCircuit(net)
        start = ex.state_of(sim)
        wave, cur = [], (0, 0)
        while len(wave) < 30:
            cur = tuple(rng.choice([0, 15, rng.randint(0, 15)]) if rng.random() < 0.6 else v for v in cur)
            wave += [cur] * rng.choice([1, 2, 2, 3, 4, 8])
        sims = [StaticRedstoneSimulator(c, ports, order="random", seed=s) for s in range(3)]
        for s in sims:
            ex.load_state(s, start, (0, 0))
        states, st, old, race = {start}, sym.concrete(start, (0, 0)), (0, 0), False
        for v in wave:
            states = {n for s in states for n in stepper.successors(s, old, v)}
            old = v
            for s in sims:
                s.step(dict(zip(net.ports, v)))
                assert ex.state_of(s) in states, f"seed {seed}: simulator state missing from the explicit model"
            if not race:
                st, races = sym.step(st, v)
                race = bool(races)
                raced += race
                if not race:
                    outs = tuple((15 if o else 0) if b else o for o, b in zip(st.out, sym.binary))
                    assert {s[0] for s in states} == {outs}, f"seed {seed}: race-free step has several outcomes"
            if len(states) > 200 or any(s.state.burned for s in sims):
                break
        tested += 1
        if tested == 250:
            break
    assert tested == 250 and raced > 20


# ------------------------------------------------------------------------------------------------
# combinational circuits
# ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("make,table,settle", [(torch_nor, NOR, 4), (comparator_xor, XOR, 2)])
def test_combinational_proof(make, table, settle):
    c, i, o = make()
    for steady in ("fixpoint", "reachable"):
        r = ze.prove_combinational(c, i, o, table, settle, steady=steady)
        assert r.ok, r
    late = ze.prove_combinational(c, i, o, table, settle - 1)
    assert late.status == "refuted" and late.counterexample.replayed
    assert ze.prove_latency(c, i, o, table)[0] == settle
    want = {(r.inputs["A"], r.inputs["B"]): r.outputs["Y"] for r in table}
    env = ex.function_env(["A", "B"], [(0, 15)] * 2, lambda a, b: {"Y": on if want[a, b] else off},
                          settle, hold=6)                   # faster switching burns a torch out
    b = ex.check(c, i, o, env)
    assert b.ok, b
    assert ze.interval_collapse(c, i, o).collapsed


def test_combinational_analog_levels():
    """|A - B| computed by a comparator pair, checked on all 256 level pairs symbolically."""
    c, i, _ = comparator_xor()
    i = [p.model_copy(update={"domain": "analog_15"}) for p in i]
    o = [port("AB", 1, 1, "analog_15"), port("BA", 0, 0, "analog_15")]
    r = ze.prove_combinational(c, i, o, lambda x: {"AB": ze.l_sub(x["A"], x["B"]), "BA": ze.l_sub(x["B"], x["A"])}, 2)
    assert r.ok, r
    wrong = ze.prove_combinational(c, i, o, lambda x: {"AB": ze.l_sub(x["A"], x["B"]), "BA": x["B"]}, 2)
    assert wrong.status == "refuted" and wrong.counterexample.replayed


def test_broken_xor_is_refuted():
    c, i, o = comparator_xor("COMP_CMP")
    r = ze.prove_combinational(c, i, o, XOR, 6)
    assert r.status == "refuted" and r.counterexample.replayed
    env = ex.function_env(["A", "B"], [(0, 15)] * 2, lambda a, b: {"Y": on if a != b else off}, 6)
    b = ex.check(c, i, o, env)
    assert b.status == "refuted" and ex.replay(c, i, o, b)


# ------------------------------------------------------------------------------------------------
# RS-NOR latch
# ------------------------------------------------------------------------------------------------
RS_OUT = {0: {"Q": off}, 1: {"Q": on}}


def test_rs_nor_closed_under_legal_pulses():
    c, i, o = rs_nor()
    edges = [zc.PulseEdge(q, d, p, (4, 20)) for q in (0, 1) for d, p in ((1, "S"), (0, "R"))]
    r = zc.prove_pulse_machine(c, i, o, [{"Q": 0}, {"Q": 15}], edges, 6)
    assert r.ok, r
    assert len(r.stats["notes"]) == 2                       # also for arbitrarily long pulses
    b = ex.check(c, i, o, ex.set_reset_env("S", "R", RS_OUT, (4, 12), 6, 6))
    assert b.ok, b
    assert not ze.interval_collapse(c, i, o).collapsed      # it does have a memory


def test_rs_nor_simultaneous_release_is_order_dependent():
    c, i, o = rs_nor()
    legal = ex.set_reset_env("S", "R", RS_OUT, (4, 6), 6, 6)
    both = ex.set_reset_env("S", "R", RS_OUT, (4, 6), 6, 6, both=True)
    assert ex.order_dependence(c, i, o, legal) is None
    hit = ex.order_dependence(c, i, o, both)
    assert hit is not None
    assert {out for out in hit[3]} == {(15, 0), (0, 15)}     # one torch wins, which one is up to luck
    # Z3 refuses to call "both high, then both low" settled in one particular state
    pr = zc.ClosureProver(c, i, o, lambda k: {"Q": 15 * k[0]})
    seen = set()
    for seed in range(20):
        sim = StaticRedstoneSimulator(c, i, o, order="random", seed=seed)
        sim.settle({"S": 15, "R": 15})
        sim.settle({"S": 0, "R": 0})
        seen.add(sim.outputs()["Q"])
    assert seen == {0, 15}
    st = pr.sym.concrete(pr.power_up((15, 15)), (15, 15))
    flagged = False
    for _ in range(4):
        st, races = pr.sym.step(st, (0, 0))
        flagged |= bool(races)
    assert flagged


def test_broken_rs_latch_is_refuted():
    c, i, o = rs_nor(cut=True)
    edges = [zc.PulseEdge(q, d, p, (4, 20)) for q in (0, 1) for d, p in ((1, "S"), (0, "R"))]
    r = zc.prove_pulse_machine(c, i, o, [{"Q": 0}, {"Q": 15}], edges, 6)
    assert r.status == "refuted"
    b = ex.check(c, i, o, ex.set_reset_env("S", "R", RS_OUT, (4, 6), 6, 6))
    assert b.status == "refuted" and ex.replay(c, i, o, b)


# ------------------------------------------------------------------------------------------------
# memories
# ------------------------------------------------------------------------------------------------
def test_d_latch():
    c, i, o = d_latch()                                     # writes while EN is low
    kw = dict(write_level=0, idle_level=15, levels=(0, 15), settle_gt=4)
    r = zc.prove_latch(c, i, o, "D", "EN", "Q", (4, 20), **kw)
    assert r.ok, r
    env = ex.latch_env("D", "EN", "Q", (0, 15), (4, 10), 4, 4, 4, write_level=0, idle_level=15, q0=0)
    b = ex.check(c, i, o, env)
    assert b.ok, b
    short = zc.prove_latch(c, i, o, "D", "EN", "Q", (1, 20), **kw)
    assert short.status == "refuted" and short.counterexample.replayed


def test_broken_d_latch_is_refuted():
    c, i, o = d_latch(lock="TORCH")                         # a torch cannot lock a repeater
    r = zc.prove_latch(c, i, o, "D", "EN", "Q", (4, 20), write_level=0, idle_level=15, levels=(0, 15), settle_gt=6)
    assert r.status == "refuted"
    env = ex.latch_env("D", "EN", "Q", (0, 15), (4, 6), 6, 6, 6, write_level=0, idle_level=15, q0=0)
    b = ex.check(c, i, o, env)
    assert b.status == "refuted" and ex.replay(c, i, o, b)


def test_hex_cell_all_level_pairs():
    c, i, o = hex_cell()
    r = zc.prove_latch(c, i, o, "D", "W", "Q", (6, 20), 10)
    assert r.ok, r
    assert r.stats["states"] == 256 and r.stats["notes"]
    env = ex.latch_env("D", "W", "Q", (0, 1, 7, 15), (6, 8), 10, 10, 10)
    b = ex.check(c, i, o, env)
    assert b.ok, b


def test_harmless_race_needs_every_order():
    """A race that changes nothing in the end: found by the race conditions, settled by following all orders."""
    c, i, o = hex_cell(racy=True)
    r = zc.prove_latch(c, i, o, "D", "W", "Q", (8, 20), 12)
    assert r.ok, r
    assert any("order0" in text for _, text in r.queries)
    b = ex.check(c, i, o, ex.latch_env("D", "W", "Q", (0, 1, 7, 15), (8, 10), 12, 12, 12))
    assert b.ok and b.order_dependent, b


def test_leaking_hex_cell_is_refuted():
    c, i, o = hex_cell(lossy=True)
    r = zc.prove_latch(c, i, o, "D", "W", "Q", (6, 20), 10)
    assert r.status == "refuted"
    env = ex.latch_env("D", "W", "Q", (0, 7), (6, 8), 10, 10, 10)
    b = ex.check(c, i, o, env)
    assert b.status == "refuted" and ex.replay(c, i, o, b)


# ------------------------------------------------------------------------------------------------
# T flip-flop
# ------------------------------------------------------------------------------------------------
TFF_OUT = {0: {"Q": off}, 1: {"Q": on}}


def test_t_flip_flop():
    c, i, o = t_flip_flop()
    r = zc.prove_toggle(c, i, o, "CLK", "Q", (4, 20), 8)
    assert r.ok, r
    assert r.stats["notes"]
    b = ex.check(c, i, o, ex.toggle_env("CLK", TFF_OUT, (4, 20), 8, 8))
    assert b.ok, b
    assert max(b.burnout.values()) <= 7


def test_t_flip_flop_from_task_file():
    c, i, o = t_flip_flop()
    wave = [{"port": "CLK", "pulse_widths_gt": [4, 6, 10, 20], "max_settle_gt": 10}]
    spec = CircuitSpec(name="tff", mode="sequential_fsm", ports={"inputs": i, "outputs": o},
                       fsm={"states": ["S0", "S1"], "hold_inputs": {"CLK": 0},
                            "outputs": {"S0": {"Q": 0}, "S1": {"Q": 15}},
                            "transitions": [{"from": "S0", "to": "S1", "input_waveforms": wave},
                                            {"from": "S1", "to": "S0", "input_waveforms": wave}]})
    assert zc.prove_fsm(c, spec).ok


def test_t_flip_flop_failures():
    c, i, o = t_flip_flop()
    r = zc.prove_toggle(c, i, o, "CLK", "Q", (1, 20), 8)
    assert r.status == "refuted" and r.counterexample.replayed
    c, i, o = t_flip_flop(slow_lock=True)                   # lets the new state race through
    r = zc.prove_toggle(c, i, o, "CLK", "Q", (4, 20), 12)
    assert not r.ok
    b = ex.check(c, i, o, ex.toggle_env("CLK", TFF_OUT, (4, 20), 12, 12))
    assert b.status == "refuted" and ex.replay(c, i, o, b)


# ------------------------------------------------------------------------------------------------
# integrator
# ------------------------------------------------------------------------------------------------
def test_integrator():
    c, i, o = integrator()
    r = zc.prove_integrator(c, i, o, "UP", "DN", "Q", 42, 60, both=False)
    assert not r.ok and "prepare" in r.reason               # stray signals circulate after placing it
    reset = [({"UP": 15}, 16 * 42)]
    r = zc.prove_integrator(c, i, o, "UP", "DN", "Q", 42, 60, both=False, prepare=reset)
    assert r.ok, r
    start = zc.ClosureProver(c, i, o, lambda k: {"Q": k[0]}, prepare=reset).power_up((0, 0))
    b = ex.check(c, i, o, ex.integrator_env("UP", "DN", "Q", 42, 60, both=False), starts=[start])
    assert b.ok, b
    wrong = zc.prove_integrator(c, i, o, "UP", "DN", "Q", 60, 60, both=False, prepare=reset)
    assert wrong.status == "refuted"
    b = ex.check(c, i, o, ex.integrator_env("UP", "DN", "Q", 60, 60, both=False), starts=[start])
    assert b.status == "refuted" and ex.replay(c, i, o, b)


def test_certificate_roundtrip(tmp_path):
    c, i, o = t_flip_flop()
    path = write_certificate(zc.prove_toggle(c, i, o, "CLK", "Q", (4, 20), 8), c, i, o, tmp_path)
    rep = recheck_certificate(path, c)
    assert rep.ok and rep.checked == 1, rep
    assert recheck_main([str(path)]) == 0
    assert not recheck_certificate(path, hex_cell()[0]).ok
    # a tampered formula or claim is noticed
    dump = next(tmp_path.glob("*.smt2.gz"))
    text = gzip.decompress(dump.read_bytes()).decode()
    dump.write_bytes(gzip.compress(text.replace("(check-sat)", "(assert false)(check-sat)").encode()))
    assert "modified" in recheck_certificate(path).problems[0]
    c2, i2, o2 = comparator_xor("COMP_CMP")
    bad = write_certificate(ze.prove_combinational(c2, i2, o2, XOR, 6), c2, i2, o2, tmp_path, "bad")
    assert not recheck_certificate(bad).ok and recheck_main([str(bad)]) == 1
    b = ex.check(c, i, o, ex.toggle_env("CLK", TFF_OUT, (4, 20), 8, 8))
    bfs = Certificate.model_validate_json(write_certificate(b, c, i, o, tmp_path, "bfs", "toggles").read_text())
    assert bfs.result == "proved" and bfs.stats["states"] == b.states


def test_unknown_is_never_proven():
    c, i, o = hex_cell()
    r = zc.prove_latch(c, i, o, "D", "W", "Q", (6, 20), 10, timeout_s=0.001)
    assert r.status == "unknown" and "gave up" in r.reason
    b = ex.check(c, i, o, ex.latch_env("D", "W", "Q", range(16), (6, 8), 10, 10, 10), max_states=1000)
    assert b.status == "unknown"


# ------------------------------------------------------------------------------------------------
# Z3 against the exhaustive search on random networks
# ------------------------------------------------------------------------------------------------
TOGGLING = [
    [["REPEATER", 2, [[1, 0], [2, 2]], 0, [], 0], ["REPEATER", 1, [[3, 0]], 0, [[2, 0]], 0],
     ["COMP_SUB", 1, [[0, 0], [3, 0]], 0, [[1, 0], [3, 1]], 0]],
    [["COMP_SUB", 1, [[1, 0]], 0, [[3, 0]], 0], ["REPEATER", 1, [[4, 0]], 0, [[2, 0], [3, 0]], 0],
     ["COMP_SUB", 1, [[1, 1]], 0, [[4, 0]], 0], ["REPEATER", 2, [[4, 0]], 0, [[0, 0]], 0]],
    [["REPEATER", 1, [[2, 0], [3, 0]], 0, [[1, 0]], 0], ["COMP_SUB", 1, [[2, 0]], 0, [], 0],
     ["COMP_CMP", 1, [[0, 1], [4, 0]], 0, [[1, 0]], 0], ["REPEATER", 2, [[4, 0]], 0, [[1, 0]], 0]],
]


def random_network(rng: random.Random) -> Netlist:
    """A T flip-flop with up to two random changes; many have races, some of them harmful."""
    parts = copy.deepcopy(rng.choice(TOGGLING))
    n = len(parts)
    for _ in range(rng.choice((0, 1, 1, 2))):
        p, k = rng.choice(parts), rng.randrange(3)
        if k == 0 and p[0] == "REPEATER":
            p[1] = rng.randint(1, 4)
        elif k == 1 and p[2]:
            rng.choice(p[2])[0] = rng.randrange(n + 1)
        elif k == 2:
            p[2].append([rng.randrange(n + 1), 0])
    for p in parts:
        p[2] = [list(e) for e in dict(map(tuple, p[2])).items()]
    return Netlist(parts, [[[rng.randrange(n), 0]]], inputs=("CLK",), outputs=("Q",))


@pytest.mark.parametrize("seed", [1, pytest.param(2, marks=pytest.mark.slow), pytest.param(3, marks=pytest.mark.slow)])
def test_proofs_agree_with_the_search(seed):
    """What Z3 calls proven, the exhaustive search must confirm with the same pulses and gaps."""
    rng, proven, orders, refuted = random.Random(seed), 0, 0, 0
    for _ in range(280):   # about one network in eleven toggles with every one of these pulses
        n = random_network(rng)
        widths, gap = rng.choice([(4, 20), (3, 9), (4, 7), (2, 12)]), rng.choice((8, 12, 16))
        r = zc.prove_toggle(flat_netlist(n), [], [port("Q", 0, 0)], "CLK", "Q", widths, gap, unbounded=False)
        b = ex.check(netlist_simulator(n), (), (), ex.toggle_env("CLK", TFF_OUT, widths, gap, gap), max_states=50_000)
        refuted += b.status == "refuted"
        if r.ok:
            assert b.ok, f"{n.describe()}\n{widths}, {gap}: {b}"
            proven += 1
            orders += any("order0" in text for _, text in r.queries)
    assert proven >= 20 and orders >= 5 and refuted >= 40   # the comparison was not empty
