"""The event simulator against the model that was compared with official servers (see ``measured_model``)."""
import random
from collections.abc import Mapping
from itertools import product
from pathlib import Path

import pytest
from measured_model import Cell, World

from src.core import AIR, BlockType, Circuit, PortSpec, block
from src.core.spec import CircuitSpec
from src.core.types import TIMED, Coord, Direction, offset_coord
from src.meta_agent.task import Task, TruthTask
from src.physics.rules import placement_problems
from src.physics.simulator import StaticRedstoneSimulator
from src.solver.anneal import Found
from src.verifier.access import port_access

T = BlockType
SHUFFLES = 5
ROOT = Path(__file__).parent.parent
DESIGNS = sorted((ROOT / "results").glob("**/designs/*_v*[0-9].json"))


def world_at_rest(sim: StaticRedstoneSimulator, seed: int | None, levels: Mapping[Coord, int] | None = None) -> World:
    """The same blocks with the levels of the simulator, inputs at ``levels``."""
    cells = {}
    part = {c.coord: sim.state.out[c.index] for c in sim.net.comps}
    dust = {d.coord: sim.state.dust[d.index] for d in sim.net.dusts}
    for p, b in sim.circuit.blocks.items():
        c = cells[p] = Cell(b.block_type.name, b.direction.value, b.delay, on=False, dot=b.dust_dot)
        if b.block_type in (T.TORCH, T.REPEATER):
            c.on = part[p] > 0
        elif b.block_type in (T.COMP_CMP, T.COMP_SUB):
            c.power, c.on = part[p], part[p] > 0
        elif b.block_type is T.DUST:
            c.power = dust[p]
    for p, x in (levels or {}).items():
        cells[p].ext = x
    w = World(cells, None if seed is None else random.Random(seed))
    w.poke_all()
    return w


def parts_of(sim: StaticRedstoneSimulator) -> tuple[int, ...]:
    return tuple(sim.state.out)


def compare(circuit, ports, outputs, waves: list[dict[str, int]]) -> str:
    """``waves[t]`` are the levels at the ports, all on dust. Compared are all timed parts after every gt."""
    zero = {p.name: 0 for p in ports}

    def events(order: str, seed: int = 0):
        sim = StaticRedstoneSimulator(circuit, ports, outputs, order=order, seed=seed)
        if sim.settle(zero, 200) is None or sim.state.burned:
            return None, []
        rest = sim.state.copy()
        out = []
        for x in waves:
            sim.step(x)
            out.append(parts_of(sim))
        burned = bool(sim.state.burned)
        sim.state = rest
        return sim, None if burned else out

    sim, ref = events("fifo")
    if sim is None or ref is None:
        return "never rests" if sim is None else "burnt torch"
    for seed in range(SHUFFLES):
        if events("random", seed)[1] != ref:
            return "order dependent"
    for seed in (None, 1, 2):
        w = world_at_rest(sim, seed)
        assert not w.pending, "the two models disagree about what rests"
        for t, x in enumerate(waves):
            w.block_ticks()                                # inputs change after the ticks here, before them in
            for p in ports:                                # "fifo" runs; "random" runs have shown it to be the same
                w.set_ext(p.coord, x[p.name])
            got = tuple(w.get(c.coord).value() for c in sim.net.comps)
            if got != ref[t] and any(events("random", k)[1] != ref for k in range(100, 160)):
                return "order dependent"                   # a rare tie that the first shuffles missed
            assert got == ref[t], f"gt {t}: model {got}, simulator {ref[t]}\n" + "\n--\n".join(circuit.to_layers())
    return "active" if any(f != ref[0] for f in ref) else "idle"


def dense_circuit(rng: random.Random) -> tuple[Circuit, list[PortSpec]]:
    """Three layers with much more dust and many more parts than ``test_simulator_fuzz`` uses; inputs on dust."""
    c = Circuit()
    ground = ("SOLID", "GLASS", "SLAB_TOP", "TARGET", "RS_BLOCK")
    size = rng.randint(3, 6), 3, rng.randint(2, 4)
    dust = []
    for y, x, z in product(range(size[1]), range(size[0]), range(size[2])):
        p, u = (x, y, z), rng.random()
        below = c.get((x, y - 1, z)).block_type.name
        if y == 0 or (u > .79 and u < .9):
            if u < .93:
                c.set(p, block(rng.choice(["SOLID"] * 7 + list(ground[1:]))))
        elif u < .38 and below in ground:
            c.set(p, block("DUST"))
            dust.append(p)
        elif u < .52 and below in ground[:4]:
            c.set(p, block("REPEATER", rng.choice("NSEW"), rng.choice([1, 1, 1, 2, 2, 3, 4])))
        elif u < .64 and below in ground[:4]:
            c.set(p, block(rng.choice(["COMP_CMP", "COMP_SUB"]), rng.choice("NSEW")))
        elif u < .72:
            c.set(p, block("TORCH", rng.choice("NSEWU")))
    while bad := placement_problems(c):
        for p, _ in bad:
            c.set(p, AIR)
    dust = [p for p in dust if c.get(p).block_type is T.DUST]
    chosen = rng.sample(dust, min(2, len(dust)))
    return c, [PortSpec(name=f"I{i}", coord=p, domain="analog_15") for i, p in enumerate(chosen)]


@pytest.mark.parametrize("start", [0, *(pytest.param(k * 10_000, marks=pytest.mark.slow) for k in range(1, 5))])
def test_random_circuits(start):
    seen: dict[str, int] = {}
    for seed in range(start, start + 1000):
        rng = random.Random(seed)
        c, ports = dense_circuit(rng)
        if ports and any(b.block_type in TIMED for b in c.blocks.values()):
            r = compare(c, ports, [], random_waves(rng, {p.name: (0, 15, rng.randint(1, 14)) for p in ports}, 60))
            seen[r] = seen.get(r, 0) + 1
    assert seen["active"] >= 150, seen


def random_waves(rng: random.Random, levels: dict[str, tuple[int, ...]], n: int) -> list[dict[str, int]]:
    waves: list[dict[str, int]] = []
    while len(waves) < n:
        waves += [{p: rng.choice(v) for p, v in levels.items()}] * rng.choice((1, 2, 3, 4, 5, 6, 8, 12))
    return waves[:n]


# ------------------------------------------------------------------------------------------------
# the results
# ------------------------------------------------------------------------------------------------
def drive(circuit, ins, outs, start, waves, tie):
    """Output levels after every gt of ``waves``, starting at rest under ``start``."""
    sim = StaticRedstoneSimulator(circuit, ins, outs)
    assert sim.settle(start, 400) is not None
    w = world_at_rest(sim, tie, {p.coord: start[p.name] for p in ins})
    assert not w.pending
    for x in waves:
        w.block_ticks()
        for p in ins:
            w.set_ext(p.coord, x[p.name])
        yield {p.name: w.get(p.coord).value() for p in outs}


def driven_on_dust(f):
    """The measured model can only drive dust. An input that sits on a solid block gets the dust that points at it."""
    m = f.circuit.metadata
    blocks, ins = dict(f.circuit.blocks), []
    for p in f.inputs:
        if blocks[p.coord].block_type is not BlockType.DUST:
            lead = port_access(f.circuit, f.inputs, f.outputs, tuple(m["dims"]), m["tiling"]).leads[p.name]
            floor = offset_coord(lead.bridge, Direction.D)
            blocks |= {c: b for c, b in lead.blocks.items() if c in (lead.bridge, floor)}
            p = p.model_copy(update={"coord": lead.bridge, "drive_mode": "auto"})
        ins.append(p)
    return Found(Circuit(name=f.circuit.name, blocks=blocks, metadata=m), ins, f.outputs)


@pytest.mark.parametrize("tie", [None, 1, 2])
@pytest.mark.parametrize("path", DESIGNS, ids=lambda p: p.stem)
def test_published_designs(path, tie):
    """Every design in ``results`` does its task in the measured model as well: four copies of its stack, each with
    its own inputs, or for linked slices a three-bit counter or adder."""
    f = driven_on_dust(Found.load(path))
    task = Task.of(CircuitSpec.from_yaml(ROOT / "configs/benchmarks" / f"{f.circuit.name}.yaml"))
    tiling = f.circuit.metadata["tiling"]
    if task.link:
        step = tuple(f.circuit.metadata["next_slice"])
        assert not linked_mismatches(task, f, step, tie)
        return
    if tiling["kind"] == "none":
        n = 1
        world, ins, outs = f.circuit, *([p.model_copy(update={"name": f"{p.name}0"}) for p in ports]
                                        for ports in (f.inputs, f.outputs))
    else:
        n = 4
        world, ins, outs = task.row(f, tuple(f.circuit.metadata["dims"]), tiling, n=n)
    runs = [task.runs(seed=k)[0] for k in range(n)]
    start = {f"{p}{k}": v for k, r in enumerate(runs) for p, v in r.init.items()}
    lines, checks = [], {}
    for k, r in enumerate(runs):
        line = [r.init] * (r.settle_gt + 7 * k)
        for s in r.segments:
            line += [s.levels] * s.gt
            checks[len(line) - 1, k] = s.expect
        lines.append(line)
    length = max(map(len, lines))
    waves = [{f"{p}{k}": v for k, line in enumerate(lines) for p, v in line[min(t, len(line) - 1)].items()}
             for t in range(length)]
    first: dict = {}
    seen = 0
    for t, got in enumerate(drive(world, ins, outs, start, waves, tie)):
        for k, r in enumerate(runs):
            first.setdefault(k, {p.name: got[f"{p.name}{k}"] for p in f.outputs})
            for q, want in checks.get((t, k), {}).items():
                level = got[f"{q}{k}"]
                if task.modes[q] == "toggle":              # flips count, the state after power-up is free
                    assert ((level > 0) != (first[k][q] > 0)) == (want > 0), (t, k, q)
                elif task.modes[q] == "level":
                    assert level == want, (t, k, q)
                else:
                    assert (level > 0) == (want > 0), (t, k, q)
                seen += 1
    assert seen >= 5 * n


def linked_mismatches(task, f, step, tie, n=3):
    """A ripple counter or adder of ``n`` slices against arithmetic."""
    world, ins, outs = task.stack(f, step, n)
    rng = random.Random(3)
    if isinstance(task, TruthTask):
        cout, cin = task.link
        table, waves, want = task.table, [], []
        for _ in range(40):
            x = {p.name: rng.choice((0, 15)) for p in ins}
            carry, row = x[f"{cin}0"], {}
            for k in range(n):
                y = table[tuple(carry if p == cin else x[f"{p}{k}"] for p in task.ins)]
                row |= {f"{q}{k}": v for q, v in y.items()}
                carry = y[cout]
            waves += [x] * (n * task.settle + 4)
            want.append((len(waves) - 1, row))
        got = list(drive(world, ins, outs, waves[0], waves, tie))
        return [(t, q) for t, row in want for q, v in row.items() if (got[t][q] > 0) != (v > 0)]
    clk, q = task.link[1], task.link[0]
    waves, at = [{f"{clk}0": 0}] * 5, []
    for _ in range(20):
        waves += [{f"{clk}0": 15}] * rng.choice(task.widths) + [{f"{clk}0": 0}] * (n * task.settle + 4)
        at.append(len(waves) - 1)
    got = list(drive(world, ins, outs, waves[0], waves, tie))
    number = lambda t: sum((got[t][f"{q}{k}"] > 0) << k for k in range(n))  # noqa: E731
    steps = {(number(b) - number(a)) % 2 ** n for a, b in zip([4, *at], at)}
    return [] if steps in ({1}, {2 ** n - 1}) else [steps]
